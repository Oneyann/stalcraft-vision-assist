// Shared state between the UI, capture, inference and aiming threads.
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

/// Must match the eframe window title: the aim loop uses it to ignore input
/// while the user is interacting with our own interface.
pub const WINDOW_TITLE: &str = "Stalzone Vision Assist";

/// A captured screen frame in RGBA8, top-left origin.
#[derive(Clone)]
pub struct RawFrame {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub captured: Instant,
}

/// One detected object, coordinates in the captured frame's pixel space.
#[derive(Clone, Copy, Debug)]
pub struct Detection {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub class: usize,
    pub confidence: f32,
}

impl Detection {
    pub fn center(&self) -> (f32, f32) {
        (self.x + self.w * 0.5, self.y + self.h * 0.5)
    }

    pub fn area(&self) -> f32 {
        self.w.max(0.0) * self.h.max(0.0)
    }

    pub fn iou(&self, other: &Detection) -> f32 {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = (self.x + self.w).min(other.x + other.w);
        let y2 = (self.y + self.h).min(other.y + other.h);
        let inter = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
        let union = self.area() + other.area() - inter;
        if union <= 0.0 {
            0.0
        } else {
            inter / union
        }
    }
}

/// The latest detection result plus the publish timestamp for freshness checks.
#[derive(Clone)]
pub struct DetectionSet {
    pub items: Vec<Detection>,
    pub published: Instant,
}

/// Recoil compensation for one weapon.
#[derive(Clone)]
pub struct RecoilProfile {
    pub name: String,
    pub pull: f32,     // counts per second
    pub strength: f32, // multiplier
    pub ramp_ms: f32,  // time to reach full pull
}

impl Default for RecoilProfile {
    fn default() -> Self {
        Self {
            name: "Оружие 1".to_string(),
            pull: 60.0,
            strength: 1.0,
            ramp_ms: 150.0,
        }
    }
}

/// Everything the user configures in the interface.
#[derive(Clone)]
pub struct Settings {
    // Model / capture
    pub model_path: String,
    pub use_gpu: bool, // DirectML execution provider
    pub monitor_index: usize,
    pub detection_size: u32, // used only when the model input is dynamic
    pub capture_fps: u32,
    pub lead_ms: f32, // shoot where the target will be after this latency
    pub overlay_enabled: bool, // debug overlay drawn on top of the screen
    pub collect_enabled: bool, // auto-save borderline frames for retraining
    pub collect_dir: String,

    // Detector
    pub confidence: f32,
    pub nms: f32,
    pub max_detections: usize,
    pub class_count: usize, // 0 = infer from the output tensor
    pub letterbox: bool,
    // Reject false positives before they reach the aim loop or the overlay.
    pub min_box_height_percent: f32, // of the captured frame height
    pub max_box_height_percent: f32,
    pub min_box_aspect: f32, // width / height
    pub max_box_aspect: f32,
    // Online adaptation: reject one-frame flashes and learn which classes
    // produce them, raising their effective threshold while playing.
    pub temporal_enabled: bool,
    pub temporal_new_conf_boost: f32,

    // Target selection
    pub head_class: usize,
    pub body_class: usize,
    pub prefer_head: bool,
    pub body_y_offset: f32, // fraction of the box height
    pub fov_percent: f32,    // circle radius as % of the smaller screen half-size
    pub aim_in_active_window: bool, // test mode: aim while our own window is focused
    pub game_window: String, // window title substring; empty = monitor centre

    // Movement
    pub aim_speed: f32,         // fraction of the pixel error corrected per frame
    pub sens_px_per_count: f32, // measured: screen px per mouse count (0 = unknown)
    pub deadzone_px: f32,       // stop correcting inside this radius
    pub max_step: f32,          // total counts allowed per detection frame
    pub step_per_tick: f32,     // counts per 1 ms tick: spreads the budget

    // Anti-recoil: pull down while firing without a visible target.
    // Every weapon has its own profile; F9 cycles them in game.
    pub anti_recoil_enabled: bool,
    pub recoil_profiles: Vec<RecoilProfile>,
    pub wind_enabled: bool,
    pub wind_g: f64,
    pub wind_w: f64,
    pub wind_m: f64,
    pub wind_d: f64,

    // Macros
    pub macro_dir: String,
    pub macro_loop: bool,
    pub macro_speed: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            use_gpu: true,
            monitor_index: 0,
            detection_size: 480,
            capture_fps: 60,
            lead_ms: 0.0,
            overlay_enabled: true,
            collect_enabled: false,
            collect_dir: std::env::var("USERPROFILE")
                .map(|p| format!("{p}\\Desktop\\sva_dataset"))
                .unwrap_or_else(|_| "sva_dataset".to_string()),
            confidence: 0.35,
            nms: 0.45,
            max_detections: 50,
            class_count: 0,
            letterbox: true,
            min_box_height_percent: 2.0,
            max_box_height_percent: 80.0,
            min_box_aspect: 0.15,
            max_box_aspect: 1.5,
            temporal_enabled: true,
            temporal_new_conf_boost: 0.2,
            // test_v16i_b dataset: class 0 = head, class 1 = body/armor.
            head_class: 0,
            body_class: 1,
            prefer_head: true,
            body_y_offset: 0.0,
            fov_percent: 35.0,
            aim_in_active_window: false,
            game_window: String::new(),
            aim_speed: 0.2,
            sens_px_per_count: 0.0,
            deadzone_px: 16.0,
            max_step: 30.0,
            step_per_tick: 1.0,
            anti_recoil_enabled: false,
            recoil_profiles: vec![RecoilProfile::default()],
            wind_enabled: false,
            wind_g: 9.0,
            wind_w: 0.0,
            wind_m: 4.0,
            wind_d: 12.0,
            macro_dir: std::env::var("USERPROFILE")
                .map(|p| format!("{p}\\Desktop\\sva_macros"))
                .unwrap_or_else(|_| "sva_macros".to_string()),
            macro_loop: false,
            macro_speed: 1.0,
        }
    }
}

#[derive(Clone, Default)]
pub struct Stats {
    pub capture_fps: f32,
    pub infer_fps: f32,
    pub infer_ms: f32,
    pub detections: usize,
    pub latency_ms: f32,
    pub aim_active: bool,
    pub aim_status: String,
    pub target: Option<(f32, f32)>,
    pub frame_size: (u32, u32),
    pub frame_origin: (i32, i32), // monitor top-left in screen coordinates
    pub capture_error: String,
    // Diagnostic values for the live interface and the CSV trace.
    pub aim_error: (f32, f32),
    pub aim_sent: (f32, f32),
    pub aim_age_ms: f32,
    pub firing: bool,
    pub calibrated_sens: Option<f32>, // one-shot handoff from the aim thread
    pub recoil_measured_px: Option<f32>, // view kick, px/s, from the detector
}

#[derive(Clone)]
pub struct ModelInfo {
    pub path: String,
    pub input: Vec<usize>,
    pub outputs: Vec<(String, Vec<usize>)>,
    pub device: String, // where the session actually runs
}

#[derive(Clone)]
pub enum ModelStatus {
    Empty,
    Loading(String),
    Loaded(ModelInfo),
    Error(String),
}

/// Latest-value slot: producers overwrite, the consumer always gets the newest.
pub struct Latest<T> {
    slot: Mutex<Option<T>>,
    cv: Condvar,
}

impl<T> Latest<T> {
    pub fn new() -> Self {
        Self {
            slot: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    pub fn publish(&self, value: T) {
        *self.slot.lock().unwrap() = Some(value);
        self.cv.notify_one();
    }

    pub fn wait(&self, timeout: Duration) -> Option<T> {
        let slot = self.slot.lock().unwrap();
        let (mut slot, _) = self
            .cv
            .wait_timeout_while(slot, timeout, |s| s.is_none())
            .unwrap();
        slot.take()
    }
}

impl<T> Default for Latest<T> {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Shared {
    pub settings: RwLock<Settings>,
    pub detections: Mutex<Option<DetectionSet>>,
    pub preview: Mutex<Option<RawFrame>>,
    pub stats: Mutex<Stats>,
    pub model: Mutex<ModelStatus>,
    pub model_reload: AtomicU64,
    pub running: AtomicBool,
    pub paused: AtomicBool,
    pub exit: AtomicBool,
    pub collect_snapshot: AtomicBool, // F4: save the current frame manually
    pub collect_negative: AtomicBool, // F5: save the frame with empty labels
    pub calibrating: AtomicBool, // UI asks, aim thread measures and clears
    pub measure_recoil: AtomicBool, // UI asks, detector measures frame shift
    pub active_profile: AtomicUsize, // index into Settings::recoil_profiles
}

impl Shared {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            settings: RwLock::new(Settings::default()),
            detections: Mutex::new(None),
            preview: Mutex::new(None),
            stats: Mutex::new(Stats::default()),
            model: Mutex::new(ModelStatus::Empty),
            model_reload: AtomicU64::new(0),
            running: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            exit: AtomicBool::new(false),
            collect_snapshot: AtomicBool::new(false),
            collect_negative: AtomicBool::new(false),
            calibrating: AtomicBool::new(false),
            measure_recoil: AtomicBool::new(false),
            active_profile: AtomicUsize::new(0),
        })
    }

    pub fn is_exiting(&self) -> bool {
        self.exit.load(Ordering::Relaxed)
    }

    pub fn settings_snapshot(&self) -> Settings {
        self.settings.read().unwrap().clone()
    }

    pub fn set_stats(&self, f: impl FnOnce(&mut Stats)) {
        f(&mut self.stats.lock().unwrap());
    }
}
