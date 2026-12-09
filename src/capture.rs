// Screen capture worker: grabs the selected monitor with xcap and publishes
// the newest frame for inference plus a downscaled copy for the UI preview.
use crate::shared::{Latest, RawFrame, Shared};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use xcap::Monitor;

const PREVIEW_MAX_WIDTH: u32 = 720;

pub fn spawn(shared: Arc<Shared>, latest: Arc<Latest<RawFrame>>) {
    std::thread::spawn(move || run(shared, latest));
}

fn run(shared: Arc<Shared>, latest: Arc<Latest<RawFrame>>) {
    let mut monitors: Vec<Monitor> = Vec::new();
    let mut last_capture = Instant::now();
    let mut fps_window = Instant::now();
    let mut frames = 0u32;

    while !shared.is_exiting() {
        if !shared.running.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(50));
            continue;
        }

        if monitors.is_empty() {
            match Monitor::all() {
                Ok(list) => monitors = list,
                Err(err) => {
                    shared.set_stats(|s| s.capture_error = format!("Мониторы: {err}"));
                    std::thread::sleep(Duration::from_millis(500));
                    continue;
                }
            }
        }
        if monitors.is_empty() {
            shared.set_stats(|s| s.capture_error = "Мониторы не найдены".to_string());
            std::thread::sleep(Duration::from_millis(500));
            continue;
        }

        let settings = shared.settings_snapshot();
        let index = settings.monitor_index.min(monitors.len() - 1);

        let interval = Duration::from_secs_f64(1.0 / settings.capture_fps.max(1) as f64);
        let now = Instant::now();
        if now < last_capture + interval {
            std::thread::sleep(last_capture + interval - now);
        }
        last_capture = Instant::now();

        let (mx, my) = (
            monitors[index].x().unwrap_or(0),
            monitors[index].y().unwrap_or(0),
        );
        let (mw, mh) = (
            monitors[index].width().unwrap_or(0),
            monitors[index].height().unwrap_or(0),
        );
        // Capturing only the game window is much cheaper than the whole
        // monitor and keeps the pipeline fresh.
        let (rx, ry, rw, rh) = capture_region(&settings, mx, my, mw, mh);
        let captured = if (rx, ry, rw, rh) == (0, 0, mw, mh) {
            monitors[index].capture_image()
        } else {
            monitors[index].capture_region(rx, ry, rw, rh)
        };
        match captured {
            Ok(image) => {
                let (width, height) = image.dimensions();
                let rgba = image.into_raw();

                frames += 1;
                // Geometry changes with the game window, so it is published
                // with every frame; the fps figure only once per second.
                let fps_update = fps_window.elapsed() >= Duration::from_secs(1);
                let fps = if fps_update {
                    frames as f32 / fps_window.elapsed().as_secs_f32()
                } else {
                    0.0
                };
                shared.set_stats(|s| {
                    if fps_update {
                        s.capture_fps = fps;
                    }
                    s.frame_size = (width, height);
                    s.frame_origin = (mx + rx as i32, my + ry as i32);
                    s.capture_error.clear();
                });
                if fps_update {
                    frames = 0;
                    fps_window = Instant::now();
                }

                *shared.preview.lock().unwrap() =
                    Some(downscale_rgba(&rgba, width, height, PREVIEW_MAX_WIDTH));

                latest.publish(RawFrame {
                    rgba,
                    width,
                    height,
                    captured: Instant::now(),
                });
            }
            Err(err) => {
                shared.set_stats(|s| s.capture_error = format!("Захват: {err}"));
                monitors.clear(); // re-enumerate on the next iteration
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

/// Monitor-relative capture region: the game window's client area when one
/// is selected, otherwise the whole monitor.
fn capture_region(
    settings: &crate::shared::Settings,
    monitor_x: i32,
    monitor_y: i32,
    monitor_w: u32,
    monitor_h: u32,
) -> (u32, u32, u32, u32) {
    let full = (0, 0, monitor_w, monitor_h);
    if settings.game_window.is_empty() || monitor_w == 0 || monitor_h == 0 {
        return full;
    }
    let Some((wx, wy, ww, wh)) = crate::game_window::client_rect(&settings.game_window) else {
        return full;
    };
    let left = (wx - monitor_x).max(0) as u32;
    let top = (wy - monitor_y).max(0) as u32;
    let right = ((wx + ww as i32) - monitor_x).clamp(0, monitor_w as i32) as u32;
    let bottom = ((wy + wh as i32) - monitor_y).clamp(0, monitor_h as i32) as u32;
    if right <= left + 16 || bottom <= top + 16 {
        return full;
    }
    (left, top, right - left, bottom - top)
}

/// Nearest-neighbour downscale, only for the interface preview.
fn downscale_rgba(src: &[u8], sw: u32, sh: u32, max_w: u32) -> RawFrame {
    let captured = Instant::now();
    if sw <= max_w || sw == 0 || sh == 0 {
        return RawFrame {
            rgba: src.to_vec(),
            width: sw,
            height: sh,
            captured,
        };
    }
    let dw = max_w;
    let dh = ((sh as u64 * max_w as u64) / sw as u64).max(1) as u32;
    let mut out = vec![0u8; (dw * dh * 4) as usize];
    for dy in 0..dh {
        let sy = (dy as u64 * sh as u64) / dh as u64;
        for dx in 0..dw {
            let sx = (dx as u64 * sw as u64) / dw as u64;
            let s = ((sy * sw as u64 + sx) * 4) as usize;
            let d = ((dy * dw + dx) * 4) as usize;
            out[d..d + 4].copy_from_slice(&src[s..s + 4]);
        }
    }
    RawFrame {
        rgba: out,
        width: dw,
        height: dh,
        captured,
    }
}
