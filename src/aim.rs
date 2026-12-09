// Aiming worker: picks a target from the latest detections, smooths the
// movement (wind mouse or linear) and sends relative mouse input via Win32.
use crate::shared::{Settings, Shared, WINDOW_TITLE};
use crate::win_input::send_mouse as send_move;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

const VK_LBUTTON: i32 = 0x01;
const VK_RBUTTON: i32 = 0x02;
const VK_XBUTTON1: i32 = 0x05;
const VK_MENU: i32 = 0x12;
const VK_F2: i32 = 0x71;
const VK_F3: i32 = 0x72;
const VK_F4: i32 = 0x73;
const VK_F5: i32 = 0x74;
const VK_F9: i32 = 0x78;

#[link(name = "user32")]
unsafe extern "system" {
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
    let mut prev_f4 = false;
    let mut prev_f5 = false;
    let mut prev_f9 = false;
    let mut state = AimState::new();

    // Diagnostic trace: one row per published detection. Located next to the
    // other temporary files so it is easy to find and send.
    let trace_path = std::env::temp_dir().join("sva_aim_trace.csv");
    let mut trace: Option<File> = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&trace_path)
        .ok();
    if let Some(file) = trace.as_mut() {
        let _ = writeln!(
            file,
            "t_ms,age_ms,lmb,det,tx,ty,aim_x,aim_y,err_x,err_y,sent_prev_x,sent_prev_y,infer_ms,cap_fps"
        );
    }
    let mut last_logged: Option<Instant> = None;
    let trace_start = Instant::now();
    let mut calib: Option<Calib> = None;
    // Anti-recoil bookkeeping: when firing started, fractional counts left
    // over, and the time of the previous tick for dt.
    let mut recoil_started: Option<Instant> = None;
    let mut recoil_accum = 0.0f64;
    let mut recoil_profile_seen: usize = usize::MAX;
    let mut last_tick = Instant::now();
    let mut measure_wait: Option<Instant> = None;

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

        let f4 = key_down(VK_F4);
        if f4 && !prev_f4 {
            shared.collect_snapshot.store(true, Ordering::Relaxed);
        }
        prev_f4 = f4;

        let f5 = key_down(VK_F5);
        if f5 && !prev_f5 {
            shared.collect_negative.store(true, Ordering::Relaxed);
        }
        prev_f5 = f5;

        // The detector only accumulates recoil while the player is actually
        // firing, so expose the shot state first.
        let firing = key_down(VK_LBUTTON);
        shared.firing.store(firing, Ordering::Relaxed);

        // While the detector measures recoil the mouse must stay untouched,
        // otherwise the measured frame shift includes our own movement.
        if shared.measure_recoil.load(Ordering::Relaxed) {
            let started = *measure_wait.get_or_insert_with(Instant::now);
            if started.elapsed() > Duration::from_secs(15) {
                // The detector never got frames (model not loaded): give up.
                shared.measure_recoil.store(false, Ordering::Relaxed);
                measure_wait = None;
                set_aim_status(&shared, "замер отдачи не удался");
            } else {
                set_aim_status(&shared, "замер отдачи… (держи огонь в стену)");
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
        } else {
            measure_wait = None;
        }

        let settings = shared.settings_snapshot();
        // F9 cycles the weapon profile during play.
        let f9 = key_down(VK_F9);
        if f9 && !prev_f9 {
            let len = settings.recoil_profiles.len().max(1);
            let index = shared.active_profile.load(Ordering::Relaxed);
            shared
                .active_profile
                .store((index + 1) % len, Ordering::Relaxed);
        }
        prev_f9 = f9;
        let running = shared.running.load(Ordering::Relaxed);
        let paused = shared.paused.load(Ordering::Relaxed);
        // The shot is always LMB; the aim trigger is configurable.
        let trigger = trigger_down(settings.trigger_button);
        let ours = foreground_is_ours() && !settings.aim_in_active_window;
        // Never inject input while another application has focus: the game
        // window must be the one in front (when it is configured).
        let in_game = crate::game_window::foreground_matches(&settings.game_window);

        let now = Instant::now();
        let lead_seconds = settings.lead_ms.max(0.0) as f64 / 1000.0;
        let active = running && !paused && trigger && !ours && in_game;
        let active_firing = running && !paused && firing && !ours && in_game;
        let (frame_w, frame_h, frame_origin) = {
            let stats = shared.stats.lock().unwrap();
            (stats.frame_size.0, stats.frame_size.1, stats.frame_origin)
        };
        let (cx, cy) = aim_center(&settings, frame_w, frame_h, frame_origin);
        let calibrating_now = shared.calibrating.load(Ordering::Relaxed);
        // Calibration must not require the aim trigger: with LMB as trigger it
        // would run while shooting, and recoil would pollute the measurement.
        let candidate = if active || calibrating_now {
            pick_target(
                &shared,
                &settings,
                state.predicted(now, lead_seconds),
                (cx, cy),
                (frame_w, frame_h),
            )
        } else {
            None
        };
        // Sensitivity calibration: send a known burst of counts, measure how
        // far the target box moved, and store px per count in the settings.
        // This is the one number the aim loop can never guess reliably.
        if calibrating_now {
            let c = calib.get_or_insert_with(Calib::new);
            if running && !paused && !ours && in_game {
                if let Some((x, y, class, published)) = candidate {
                    c.on_detection(x, y, class, published);
                }
            }
            if c.is_done() {
                let sens = c.finish();
                shared.set_stats(|s| s.calibrated_sens = sens.map(|(x, y)| (x as f32, y as f32)));
                set_aim_status(
                    &shared,
                    match sens {
                        Some((x, y)) => {
                            if x >= 0.05 && y >= 0.05 {
                                "калибровка: чувствительность измерена"
                            } else {
                                "калибровка: подозрительно мало"
                            }
                        }
                        None => "калибровка не удалась (нет цели)",
                    },
                );
                shared.calibrating.store(false, Ordering::Relaxed);
                calib = None;
                state.lose_target();
            } else {
                set_aim_status(&shared, "калибровка… (наведи на игрока, не стреляй)");
            }
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }

        // Counts accumulated for the previous detection before the fresh
        // detection resets the budget: this is what the game actually saw.
        let sent_before = state.sent;
        let trace_pub = candidate.as_ref().map(|(_, _, _, published)| *published);
        let trace_det = candidate
            .as_ref()
            .map(|(x, y, _, _)| (*x, *y))
            .unwrap_or((0.0, 0.0));

        if !active {
            state.lose_target();
        }
        if let Some((x, y, class, published)) = candidate {
            state.on_candidate(x, y, class, published);
        }

        let point = if frame_w > 0 && frame_h > 0 {
            state.predicted(now, lead_seconds)
        } else {
            None
        };

        // One trace row per published detection.
        if let Some(published) = trace_pub.filter(|p| last_logged != Some(*p)) {
            last_logged = Some(published);
            let (aim_x, aim_y, err_x, err_y) = match point {
                Some((px, py)) => (px, py, px - cx, py - cy),
                None => (cx, cy, 0.0, 0.0),
            };
            let age_ms = published.elapsed().as_secs_f64() * 1000.0;
            let (infer_ms, cap_fps) = {
                let s = shared.stats.lock().unwrap();
                (s.infer_ms, s.capture_fps)
            };
            if let Some(file) = trace.as_mut() {
                let _ = writeln!(
                    file,
                    "{:.0},{:.1},{},{},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.0},{:.1},{:.0}",
                    trace_start.elapsed().as_secs_f64() * 1000.0,
                    age_ms,
                    firing as u8,
                    active as u8,
                    trace_det.0,
                    trace_det.1,
                    aim_x,
                    aim_y,
                    err_x,
                    err_y,
                    sent_before.0,
                    sent_before.1,
                    infer_ms,
                    cap_fps,
                );
            }
            shared.set_stats(|s| {
                s.aim_error = (err_x as f32, err_y as f32);
                s.aim_sent = (sent_before.0 as f32, sent_before.1 as f32);
                s.aim_age_ms = age_ms as f32;
                s.firing = firing;
                s.error_history.push_back((err_x as f32, err_y as f32));
                if s.error_history.len() > 240 {
                    s.error_history.remove(0);
                }
            });
        }

        let status = if !running {
            "выключено"
        } else if paused {
            "пауза"
        } else if !trigger {
            "кнопка наведения не нажата"
        } else if ours {
            "окно программы активно"
        } else if !in_game {
            "окно игры не активно"
        } else if point.is_some() {
            "наведение"
        } else {
            target_miss_reason(&shared)
        };
        set_aim_status(&shared, status);

        match point {
            Some((px, py)) => {
                let ex = px - cx;
                let ey = py - cy;
                // Deadzone: detector jitter around the target must not
                // wiggle the mouse.
                let deadzone = settings.deadzone_px.max(2.0) as f64;
                if ex * ex + ey * ey >= deadzone * deadzone {
                    // The aim tick is 1 kHz, but a detection only arrives
                    // every 30-50 ms. Spending the whole pixel error inside
                    // one detection is what makes a delayed loop orbit: by
                    // the time a fresh frame arrives the view has already
                    // flown past the target. The limit is therefore PER
                    // DETECTION, and the controller holds until the next
                    // fresh frame instead of chasing a stale one.
                    let budget = (settings.max_step as f64).clamp(1.0, 60.0);
                    let used = state.sent.0.abs() + state.sent.1.abs();
                    if used < budget {
                        let allowed = budget - used;
                        // Spread that budget across the 1 ms ticks instead
                        // of sending it as one big jump per detection.
                        let tick_cap = allowed.min(settings.step_per_tick.max(0.5) as f64);
                        if tick_cap >= 1.0 {
                            // Correct only a fraction of the error per frame.
                            // Trying to cancel the whole error against a
                            // ~70 ms old measurement overshoots every frame,
                            // and that is exactly what circles the crosshair
                            // around the target.
                            let gain = settings.aim_speed.clamp(0.05, 1.0) as f64;
                            // With a measured sensitivity the pixel error
                            // becomes real mouse counts, per axis; without it
                            // the old pixel heuristic is used.
                            let sens_x = settings.sens_x_px_per_count as f64;
                            let sens_y = settings.sens_y_px_per_count as f64;
                            let fx = if sens_x > 0.005 { ex / sens_x } else { ex };
                            let fy = if sens_y > 0.005 { ey / sens_y } else { ey };
                            let rx = fx * gain - state.sent.0;
                            let ry = fy * gain - state.sent.1;
                            if rx * rx + ry * ry >= 1.0 {
                                let (mut mx, mut my) = if settings.wind_enabled {
                                    wind.step(
                                        rx,
                                        ry,
                                        &WindParams {
                                            g: settings.wind_g,
                                            w: settings.wind_w,
                                            m: settings.wind_m,
                                            d: settings.wind_d,
                                        },
                                    )
                                } else {
                                    linear_step(rx, ry, 1.0, tick_cap)
                                };
                                // Same per-tick limit for wind mouse.
                                let len = (mx as f64).hypot(my as f64);
                                if len > tick_cap {
                                    let k = tick_cap / len;
                                    mx = ((mx as f64) * k).round() as i32;
                                    my = ((my as f64) * k).round() as i32;
                                }
                                if mx != 0 || my != 0 {
                                    if send_move(mx, my) {
                                        state.sent.0 += mx as f64;
                                        state.sent.1 += my as f64;
                                    } else {
                                        set_aim_status(&shared, "SendInput отклонён");
                                    }
                                }
                            }
                        }
                    }
                }
                shared.set_stats(|s| {
                    s.aim_active = true;
                    s.target = Some((px as f32, py as f32));
                });
            }
            None => {
                wind.reset();
                shared.set_stats(|s| {
                    s.aim_active = false;
                    s.target = None;
                });
            }
        }

        // Anti-recoil: only while firing and with no visible target, because
        // a visible target is already handled by the aim loop and the two
        // would fight each other. A smooth ramped pull, at most one count
        // per tick, so it can never become a jump.
        let dt = now.duration_since(last_tick).as_secs_f64().min(0.05);
        last_tick = now;
        // Runs whenever the shot is held, also with a visible target: the
        // pull is counted into `sent`, so the aim loop subtracts it instead
        // of fighting it. At most one count per tick, ramped.
        let profile_index = shared.active_profile.load(Ordering::Relaxed);
        if profile_index != recoil_profile_seen {
            // A new weapon: restart the ramp.
            recoil_profile_seen = profile_index;
            recoil_started = None;
            recoil_accum = 0.0;
        }
        let recoil_profile = if active_firing && settings.anti_recoil_enabled {
            settings
                .recoil_profiles
                .get(profile_index)
                .or_else(|| settings.recoil_profiles.first())
        } else {
            None
        };
        if let Some(profile) = recoil_profile {
            let started = *recoil_started.get_or_insert(now);
            let ramp_s = profile.ramp_ms as f64 / 1000.0;
            let ramp = if ramp_s <= 0.0 {
                1.0
            } else {
                (now.duration_since(started).as_secs_f64() / ramp_s).min(1.0)
            };
            let pull = (profile.pull as f64 * profile.strength as f64).clamp(0.0, 600.0);
            recoil_accum += pull * ramp * dt;
            let step = recoil_accum.trunc().clamp(-1.0, 1.0);
            if step != 0.0 {
                if send_move(0, step as i32) {
                    recoil_accum -= step;
                    state.sent.1 += step;
                } else {
                    recoil_accum = 0.0;
                }
            }
        } else {
            recoil_started = None;
            recoil_accum = 0.0;
        }

        std::thread::sleep(Duration::from_millis(1));
    }
}

fn pick_target(
    shared: &Shared,
    settings: &Settings,
    reference: Option<(f64, f64)>,
    center: (f64, f64),
    frame: (u32, u32),
) -> Option<(f32, f32, usize, Instant)> {
    let detections = shared.detections.lock().unwrap();
    let set = detections.as_ref()?;
    if set.published.elapsed() > TRACK_HOLD {
        return None;
    }

    if frame.0 == 0 || frame.1 == 0 {
        return None;
    }
    let cx = center.0 as f32;
    let cy = center.1 as f32;
    // A circle, not an ellipse: pixels are square, so an equal pixel
    // distance is an equal angular distance. The radius comes from the frame,
    // exactly like the overlay draws it, not from the (possibly off-centre)
    // aim point.
    let fov = (settings.fov_percent / 100.0).max(0.01);
    let radius = frame.0.min(frame.1) as f32 / 2.0 * fov;
    if radius <= 0.0 {
        return None;
    }
    let rx = radius;
    let ry = radius;

    // With a live track only accept candidates near its prediction: this is
    // what stops the target from flipping between boxes.
    let reference = reference.map(|(x, y)| (x as f32, y as f32));
    let (bx, by) = reference.unwrap_or((cx, cy));
    const ASSOCIATION_GATE_PX: f32 = 140.0;

    let mut best: Option<(u8, f32, f32, f32, usize)> = None; // (priority, ref_d2, x, y, class)
    for det in &set.items {
        if det.class != settings.head_class && det.class != settings.body_class {
            continue;
        }
        let (x, mut y) = det.center();
        if det.class == settings.body_class && det.class != settings.head_class {
            // Upper chest by default: the centre of a full-body box is the
            // belly, which is where shots were landing.
            y = det.y + det.h * (0.3 + settings.body_y_offset);
        }
        let nx = (x - cx) / rx;
        let ny = (y - cy) / ry;
        if nx * nx + ny * ny > 1.0 {
            continue;
        }
        let ref_d2 = (x - bx) * (x - bx) + (y - by) * (y - by);
        if reference.is_some() && ref_d2 > ASSOCIATION_GATE_PX * ASSOCIATION_GATE_PX {
            continue;
        }
        let priority = if settings.prefer_head && det.class == settings.head_class {
            0u8
        } else {
            1u8
        };
        if best.map_or(true, |(bp, bd, _, _, _)| (priority, ref_d2) < (bp, bd)) {
            best = Some((priority, ref_d2, x, y, det.class));
        }
    }
    best.map(|(_, _, x, y, class)| (x, y, class, set.published))
}

/// Constant-velocity Kalman filter (one per axis). Predicts position from
/// velocity, then corrects with each detection. Gives a smoother position
/// estimate and a usable velocity for lead without the EMA's lag/jitter
/// trade-off.
struct Kalman1d {
    pos: f64,
    vel: f64,
    p11: f64, // var(position)
    p12: f64, // cov(position, velocity)
    p22: f64, // var(velocity)
    q: f64,   // process noise (acceleration uncertainty)
    r: f64,   // measurement noise
}

/// Never lead by more than this many pixels: a noisy jump must not fling the
/// crosshair away from the target.
const MAX_LEAD: f64 = 40.0;

/// Process noise per second squared. Larger = trust the motion model less,
/// follow detections more aggressively.
const KALMAN_Q: f64 = 0.8;
/// Measurement noise variance in px^2. Larger = smooth detections more.
const KALMAN_R: f64 = 16.0;

impl Kalman1d {
    fn new(pos: f64) -> Self {
        Self {
            pos,
            vel: 0.0,
            p11: 10.0,
            p12: 0.0,
            p22: 1.0,
            q: KALMAN_Q,
            r: KALMAN_R,
        }
    }

    /// Advance the state by `dt` seconds (motion model: position += velocity).
    fn predict(&mut self, dt: f64) {
        self.pos += self.vel * dt;
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let p11 = self.p11 + 2.0 * dt * self.p12 + dt2 * self.p22 + dt3 / 3.0 * self.q;
        let p12 = self.p12 + dt * self.p22 + dt2 / 2.0 * self.q;
        let p22 = self.p22 + dt * self.q;
        self.p11 = p11;
        self.p12 = p12;
        self.p22 = p22;
    }

    /// Fuse a measurement, returning the filtered position.
    fn update(&mut self, measurement: f64) {
        let innovation = measurement - self.pos;
        let s = self.p11 + self.r;
        let k0 = self.p11 / s;
        let k1 = self.p12 / s;
        self.pos += k0 * innovation;
        self.vel += k1 * innovation;
        // Joseph-form-ish covariance update (simplified, stable enough here).
        self.p11 -= k0 * self.p11;
        self.p12 -= k0 * self.p12;
        self.p22 -= k1 * self.p12;
        self.p11 = self.p11.max(0.01);
        self.p22 = self.p22.max(0.001);
    }
}

/// A short-lived track of one target box: Kalman-filtered position plus
/// velocity, so the aim can lead a moving target instead of always chasing
/// the frame that is already 60-80 ms old.
struct Track {
    x: Kalman1d,
    y: Kalman1d,
    class: usize,
    last_seen: Instant,
}

impl Track {
    fn new(x: f32, y: f32, class: usize, now: Instant) -> Self {
        Self {
            x: Kalman1d::new(x as f64),
            y: Kalman1d::new(y as f64),
            class,
            last_seen: now,
        }
    }

    fn predict(&self, lead_seconds: f64) -> (f64, f64) {
        let mut lx = self.x.vel * lead_seconds;
        let mut ly = self.y.vel * lead_seconds;
        let len = lx.hypot(ly);
        if len > MAX_LEAD {
            lx *= MAX_LEAD / len;
            ly *= MAX_LEAD / len;
        }
        (self.x.pos + lx, self.y.pos + ly)
    }

    fn update(&mut self, x: f32, y: f32, now: Instant) {
        let dt = now
            .duration_since(self.last_seen)
            .as_secs_f64()
            .clamp(0.001, 0.5);
        self.x.predict(dt);
        self.y.predict(dt);
        self.x.update(x as f64);
        self.y.update(y as f64);
        self.last_seen = now;
    }
}

/// How long a track survives without a matching detection. Longer hold means
/// the aim coasts through detector dropouts instead of snapping away.
const TRACK_HOLD: Duration = Duration::from_millis(350);

/// Aiming state: the current track and the counts already sent towards it.
struct AimState {
    sent: (f64, f64),
    track: Option<Track>,
    last_published: Option<Instant>,
}

impl AimState {
    fn new() -> Self {
        Self {
            sent: (0.0, 0.0),
            track: None,
            last_published: None,
        }
    }

    fn predicted(&self, now: Instant, lead_seconds: f64) -> Option<(f64, f64)> {
        self.track
            .as_ref()
            .filter(|track| now.duration_since(track.last_seen) < TRACK_HOLD)
            .map(|track| track.predict(lead_seconds))
    }

    fn on_candidate(&mut self, x: f32, y: f32, class: usize, published: Instant) {
        // The aim loop runs at 1 kHz but a detection arrives every 30-50 ms:
        // integrate each detection exactly once. Updating the track on every
        // tick inflated the velocity estimate (dt of 1 ms) and kept the
        // track alive forever because last_seen was refreshed each tick.
        if self.last_published == Some(published) {
            return;
        }
        self.last_published = Some(published);
        // A fresh detection starts a new movement budget.
        self.sent = (0.0, 0.0);
        match &mut self.track {
            Some(track) if track.class == class => track.update(x, y, published),
            _ => self.track = Some(Track::new(x, y, class, published)),
        }
    }

    fn lose_target(&mut self) {
        self.sent = (0.0, 0.0);
        self.track = None;
        self.last_published = None;
    }
}

/// Centre used by aiming and drawing: the game window's client centre when a
/// window is selected, otherwise the centre of the captured monitor.
pub(crate) fn aim_center(
    settings: &Settings,
    frame_w: u32,
    frame_h: u32,
    origin: (i32, i32),
) -> (f64, f64) {
    if frame_w > 0 && frame_h > 0 && !settings.game_window.is_empty() {
        if let Some((x, y)) = crate::game_window::client_center(&settings.game_window) {
            let lx = (x - origin.0).clamp(0, frame_w as i32) as f64;
            let ly = (y - origin.1).clamp(0, frame_h as i32) as f64;
            return (lx, ly);
        }
    }
    (frame_w as f64 / 2.0, frame_h as f64 / 2.0)
}

/// Measures the game's mouse sensitivity: each detection sends a fixed burst
/// of counts, and the next detection's raw box shift gives px per count.
/// Bursts alternate direction so the target stays inside the FOV.
struct Calib {
    started: Instant,
    last: Option<(Instant, f32, f32, usize)>, // published, raw x, raw y, class
    sent: (f64, f64),
    axis_y: bool, // which axis the next burst uses
    direction: f64,
    samples_x: Vec<f64>,
    samples_y: Vec<f64>,
}

impl Calib {
    const BURST: f64 = 20.0;

    fn new() -> Self {
        Self {
            started: Instant::now(),
            last: None,
            sent: (0.0, 0.0),
            axis_y: false,
            direction: 1.0,
            samples_x: Vec::new(),
            samples_y: Vec::new(),
        }
    }

    fn record(samples: &mut Vec<f64>, sent: f64, moved: f64) {
        if sent.abs() < Self::BURST * 0.5 {
            return;
        }
        // The camera moved with the sent counts, so the target moved the
        // opposite way on screen.
        let measured = -moved / sent;
        if measured.is_finite() && measured > 0.01 && measured < 20.0 {
            samples.push(measured);
        }
    }

    fn on_detection(&mut self, x: f32, y: f32, class: usize, published: Instant) {
        if self.last.map(|l| l.0) == Some(published) {
            return;
        }
        if let Some((at, px, py, pclass)) = self.last {
            // Only adjacent detections of the same class: a gap or a switch
            // from head to body would look like camera movement.
            let adjacent = published.duration_since(at) < Duration::from_millis(150);
            if adjacent && pclass == class {
                Self::record(&mut self.samples_x, self.sent.0, x as f64 - px as f64);
                Self::record(&mut self.samples_y, self.sent.1, y as f64 - py as f64);
            }
        }
        self.last = Some((published, x, y, class));
        self.sent = (0.0, 0.0);
        self.direction = -self.direction;
        self.axis_y = !self.axis_y;
        let counts = Self::BURST * self.direction;
        // Alternate the axis so both sensitivities are measured in one run.
        if self.axis_y {
            if send_move(0, counts as i32) {
                self.sent.1 = counts;
            }
        } else if send_move(counts as i32, 0) {
            self.sent.0 = counts;
        }
    }

    fn is_done(&self) -> bool {
        (self.samples_x.len() >= 3 && self.samples_y.len() >= 3)
            || self.started.elapsed() > Duration::from_secs(20)
    }

    fn finish(&self) -> Option<(f64, f64)> {
        let median = |samples: &[f64]| -> Option<f64> {
            if samples.len() < 3 {
                return None;
            }
            let mut sorted = samples.to_vec();
            sorted.sort_by(f64::total_cmp);
            Some(sorted[sorted.len() / 2])
        };
        Some((median(&self.samples_x)?, median(&self.samples_y)?))
    }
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

/// Which button (or key) holds the aim on.
fn trigger_down(button: u8) -> bool {
    match button {
        1 => key_down(VK_RBUTTON),
        2 => key_down(VK_XBUTTON1),
        3 => key_down(VK_MENU),
        4 => true, // always on
        _ => key_down(VK_LBUTTON),
    }
}

fn key_down(vk: i32) -> bool {
    unsafe { (GetAsyncKeyState(vk) as u16 & 0x8000) != 0 }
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
        Some(set) if set.published.elapsed() > TRACK_HOLD => "детекции устарели",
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
        // Drop momentum pointing away from the target: carrying it across a
        // target flip is what makes the aim swing past and back.
        if self.vx * dx + self.vy * dy < 0.0 {
            self.vx = 0.0;
            self.vy = 0.0;
        }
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
