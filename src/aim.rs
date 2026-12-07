// Aiming worker: picks a target from the latest detections, smooths the
// movement (wind mouse or linear) and sends relative mouse input via Win32.
use crate::shared::{Settings, Shared, WINDOW_TITLE};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

const INPUT_MOUSE: u32 = 0;
const MOUSEEVENTF_MOVE: u32 = 0x0001;
const VK_RBUTTON: i32 = 0x02;
const VK_F2: i32 = 0x71;
const VK_F3: i32 = 0x72;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct MouseInput {
    dx: i32,
    dy: i32,
    mouse_data: u32,
    flags: u32,
    time: u32,
    extra_info: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Input {
    input_type: u32,
    mi: MouseInput,
}

#[link(name = "user32")]
unsafe extern "system" {
    fn SendInput(count: u32, inputs: *const Input, size: i32) -> u32;
    fn GetAsyncKeyState(vk: i32) -> i16;
    fn GetForegroundWindow() -> isize;
    fn GetWindowTextW(hwnd: isize, text: *mut u16, max: i32) -> i32;
}

#[link(name = "winmm")]
unsafe extern "system" {
    fn timeBeginPeriod(period: u32) -> u32;
}

pub fn spawn(shared: Arc<Shared>) {
    std::thread::spawn(move || run(shared));
}

fn run(shared: Arc<Shared>) {
    // 1 ms timer resolution makes the 1 ms aim tick actually tick.
    unsafe {
        timeBeginPeriod(1);
    }

    let mut wind = WindMouse::new();
    let mut prev_f2 = false;
    let mut prev_f3 = false;
    let mut last_published: Option<Instant> = None;
    let mut sent = (0.0f64, 0.0f64);

    while !shared.is_exiting() {
        let f2 = key_down(VK_F2);
        if f2 && !prev_f2 {
            shared.exit.store(true, Ordering::Relaxed);
        }
        prev_f2 = f2;

        let f3 = key_down(VK_F3);
        if f3 && !prev_f3 {
            let paused = shared.paused.load(Ordering::Relaxed);
            shared.paused.store(!paused, Ordering::Relaxed);
        }
        prev_f3 = f3;

        let settings = shared.settings_snapshot();
        let running = shared.running.load(Ordering::Relaxed);
        let paused = shared.paused.load(Ordering::Relaxed);
        let rmb = key_down(VK_RBUTTON);
        let ours = foreground_is_ours() && !settings.aim_in_active_window;

        let target = if running && !paused && rmb && !ours {
            pick_target(&shared, &settings)
        } else {
            None
        };

        let status = if !running {
            "выключено"
        } else if paused {
            "пауза"
        } else if !rmb {
            "ПКМ не нажата"
        } else if ours {
            "окно программы активно"
        } else if target.is_some() {
            "наведение"
        } else {
            target_miss_reason(&shared)
        };
        set_aim_status(&shared, status);

        match target {
            Some((tx, ty, published)) => {
                if last_published != Some(published) {
                    last_published = Some(published);
                    sent = (0.0, 0.0);
                }
                let (frame_w, frame_h) = {
                    let stats = shared.stats.lock().unwrap();
                    stats.frame_size
                };
                if frame_w > 0 && frame_h > 0 {
                    // Detections arrive only ~30-60 times per second. Cap the
                    // total movement per detection at the last known distance
                    // to the target, otherwise the aim keeps pushing in the
                    // same direction between frames and oscillates.
                    let dx = tx as f64 - frame_w as f64 / 2.0 - sent.0;
                    let dy = ty as f64 - frame_h as f64 / 2.0 - sent.1;
                    if dx * dx + dy * dy >= 4.0 {
                        let (mx, my) = if settings.wind_enabled {
                            wind.step(
                                dx,
                                dy,
                                &WindParams {
                                    g: settings.wind_g,
                                    w: settings.wind_w,
                                    m: settings.wind_m,
                                    d: settings.wind_d,
                                },
                            )
                        } else {
                            linear_step(dx, dy, settings.aim_speed as f64, settings.max_step as f64)
                        };
                        if mx != 0 || my != 0 {
                            if send_move(mx, my) {
                                sent.0 += mx as f64;
                                sent.1 += my as f64;
                            } else {
                                set_aim_status(&shared, "SendInput отклонён");
                            }
                        }
                    }
                }
                shared.set_stats(|s| {
                    s.aim_active = true;
                    s.target = Some((tx, ty));
                });
            }
            None => {
                last_published = None;
                sent = (0.0, 0.0);
                wind.reset();
                shared.set_stats(|s| {
                    s.aim_active = false;
                    s.target = None;
                });
            }
        }

        std::thread::sleep(Duration::from_millis(1));
    }
}

fn pick_target(shared: &Shared, settings: &Settings) -> Option<(f32, f32, Instant)> {
    let detections = shared.detections.lock().unwrap();
    let set = detections.as_ref()?;
    if set.published.elapsed() > Duration::from_millis(250) {
        return None;
    }
    let (frame_w, frame_h) = {
        let stats = shared.stats.lock().unwrap();
        stats.frame_size
    };
    if frame_w == 0 || frame_h == 0 {
        return None;
    }

    let cx = frame_w as f32 / 2.0;
    let cy = frame_h as f32 / 2.0;
    let fov = (settings.fov_percent / 100.0).max(0.01);
    let rx = cx * fov;
    let ry = cy * fov;

    let mut best: Option<(u8, f32, f32, f32)> = None; // (priority, dist2, x, y)
    for det in &set.items {
        if det.class != settings.head_class && det.class != settings.body_class {
            continue;
        }
        let (x, mut y) = det.center();
        if det.class == settings.body_class && det.class != settings.head_class {
            y += det.h * settings.body_y_offset;
        }
        let nx = (x - cx) / rx;
        let ny = (y - cy) / ry;
        if nx * nx + ny * ny > 1.0 {
            continue;
        }
        let priority = if settings.prefer_head && det.class == settings.head_class {
            0u8
        } else {
            1u8
        };
        let dist2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
        if best.map_or(true, |(bp, bd, _, _)| (priority, dist2) < (bp, bd)) {
            best = Some((priority, dist2, x, y));
        }
    }
    best.map(|(_, _, x, y)| (x, y, set.published))
}

fn linear_step(dx: f64, dy: f64, gain: f64, max_step: f64) -> (i32, i32) {
    let dist = (dx * dx + dy * dy).sqrt();
    if dist < 0.5 {
        return (0, 0);
    }
    let speed = (dist * gain).clamp(1.0, max_step.max(1.0));
    let mut mx = (dx / dist * speed).round() as i32;
    let mut my = (dy / dist * speed).round() as i32;
    if mx == 0 && my == 0 {
        if dx.abs() >= dy.abs() {
            mx = dx.signum() as i32;
        } else {
            my = dy.signum() as i32;
        }
    }
    (mx, my)
}

fn key_down(vk: i32) -> bool {
    unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
}

fn send_move(dx: i32, dy: i32) -> bool {
    let input = Input {
        input_type: INPUT_MOUSE,
        mi: MouseInput {
            dx,
            dy,
            flags: MOUSEEVENTF_MOVE,
            ..Default::default()
        },
    };
    unsafe { SendInput(1, &input, std::mem::size_of::<Input>() as i32) == 1 }
}

fn set_aim_status(shared: &Shared, status: &str) {
    let mut stats = shared.stats.lock().unwrap();
    if stats.aim_status != status {
        stats.aim_status.clear();
        stats.aim_status.push_str(status);
    }
}

fn target_miss_reason(shared: &Shared) -> &'static str {
    let detections = shared.detections.lock().unwrap();
    match detections.as_ref() {
        None => "нет детекций",
        Some(set) if set.published.elapsed() > Duration::from_millis(250) => "детекции устарели",
        Some(_) => "нет цели в FOV",
    }
}

fn foreground_is_ours() -> bool {
    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd == 0 {
            return false;
        }
        let mut buf = [0u16; 256];
        let len = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
        if len <= 0 {
            return false;
        }
        String::from_utf16_lossy(&buf[..len as usize]) == WINDOW_TITLE
    }
}

pub struct WindParams {
    pub g: f64,
    pub w: f64,
    pub m: f64,
    pub d: f64,
}

/// Incremental wind-mouse: one iteration per tick with persistent velocity.
pub struct WindMouse {
    vx: f64,
    vy: f64,
    wx: f64,
    wy: f64,
    frac_x: f64,
    frac_y: f64,
    seed: u64,
}

impl WindMouse {
    pub fn new() -> Self {
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15)
            | 1;
        Self {
            vx: 0.0,
            vy: 0.0,
            wx: 0.0,
            wy: 0.0,
            frac_x: 0.0,
            frac_y: 0.0,
            seed,
        }
    }

    fn random(&mut self) -> f64 {
        let mut x = self.seed;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.seed = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (v >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn reset(&mut self) {
        self.vx = 0.0;
        self.vy = 0.0;
        self.wx = 0.0;
        self.wy = 0.0;
        self.frac_x = 0.0;
        self.frac_y = 0.0;
    }

    pub fn step(&mut self, dx: f64, dy: f64, p: &WindParams) -> (i32, i32) {
        let dist = (dx * dx + dy * dy).sqrt();
        if dist < 1.0 {
            self.reset();
            return (0, 0);
        }
        let wind = p.w.min(dist);
        if dist >= p.d {
            self.wx = self.wx / 3.0f64.sqrt() + (self.random() * 2.0 - 1.0) * wind / 5.0f64.sqrt();
            self.wy = self.wy / 3.0f64.sqrt() + (self.random() * 2.0 - 1.0) * wind / 5.0f64.sqrt();
        } else {
            self.wx /= 3.0f64.sqrt();
            self.wy /= 3.0f64.sqrt();
        }
        self.vx += self.wx + p.g * dx / dist;
        self.vy += self.wy + p.g * dy / dist;
        let speed = (self.vx * self.vx + self.vy * self.vy).sqrt();
        if speed > p.m {
            self.vx = self.vx / speed * p.m;
            self.vy = self.vy / speed * p.m;
        }
        // Damp the persistent velocity so consecutive ticks stay stable.
        self.vx *= 0.85;
        self.vy *= 0.85;
        self.frac_x += self.vx;
        self.frac_y += self.vy;
        let sx = self.frac_x.trunc();
        let sy = self.frac_y.trunc();
        self.frac_x -= sx;
        self.frac_y -= sy;
        (sx as i32, sy as i32)
    }
}
