// Debug overlay: a layered, click-through, always-on-top Win32 window drawn
// directly into a 32-bit ARGB DIB. It does not go through the egui/wgpu
// renderer, so per-pixel transparency is guaranteed (no swapchain alpha).
use crate::shared::{Detection, Settings, Shared};
use std::ffi::c_void;
use std::sync::Arc;
use std::time::{Duration, Instant};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, SIZE, WPARAM};
use windows::Win32::Graphics::Gdi::{
    CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, ReleaseDC, SelectObject,
    BITMAPINFO, BI_RGB, BLENDFUNCTION, DIB_RGB_COLORS, HBITMAP, HDC, HGDIOBJ, AC_SRC_ALPHA,
    AC_SRC_OVER,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DispatchMessageW, HWND_TOPMOST, PeekMessageW, RegisterClassW,
    SetWindowDisplayAffinity, SetWindowPos, ShowWindow, TranslateMessage, UpdateLayeredWindow,
    MSG, PM_REMOVE, SWP_NOACTIVATE, SWP_NOMOVE, SWP_NOSIZE, SWP_NOZORDER, SW_HIDE,
    SW_SHOWNOACTIVATE, ULW_ALPHA, WDA_EXCLUDEFROMCAPTURE, WNDCLASSW, WS_EX_LAYERED,
    WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_EX_TOPMOST, WS_EX_TRANSPARENT, WS_POPUP,
};

const CLASS_NAME: &str = "StalzoneVisionAssistOverlay";

const HEAD_COLOR: (u8, u8, u8) = (255, 90, 90);
const BODY_COLOR: (u8, u8, u8) = (90, 190, 255);
const OTHER_COLOR: (u8, u8, u8) = (140, 255, 140);
const FOV_COLOR: (u8, u8, u8) = (0, 255, 130);
const TARGET_COLOR: (u8, u8, u8) = (255, 220, 40);

pub fn spawn(shared: Arc<Shared>) {
    std::thread::spawn(move || run(shared));
}

unsafe extern "system" fn wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

fn run(shared: Arc<Shared>) {
    unsafe {
        let instance = GetModuleHandleW(None).unwrap_or_default();
        let class_name = wide(CLASS_NAME);
        let window_name = wide("Stalzone Vision Overlay");

        let wc = WNDCLASSW {
            lpfnWndProc: Some(wnd_proc),
            hInstance: instance.into(),
            lpszClassName: PCWSTR(class_name.as_ptr()),
            ..Default::default()
        };
        RegisterClassW(&wc);

        let hwnd = match CreateWindowExW(
            WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            PCWSTR(class_name.as_ptr()),
            PCWSTR(window_name.as_ptr()),
            WS_POPUP,
            0,
            0,
            100,
            100,
            None,
            None,
            Some(instance.into()),
            None,
        ) {
            Ok(hwnd) => hwnd,
            Err(err) => {
                eprintln!("[overlay] CreateWindowExW failed: {err}");
                return;
            }
        };
        // Keep the overlay itself out of our own screen capture.
        let _ = SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE);

        let mut canvas = match Canvas::new() {
            Some(canvas) => canvas,
            None => {
                eprintln!("[overlay] failed to create the drawing surface");
                return;
            }
        };

        let mut rect: Option<(i32, i32, i32, i32)> = None;
        let mut placed: Option<(i32, i32, i32, i32)> = None;
        let mut rect_checked = Instant::now() - Duration::from_secs(10);
        let mut visible = false;
        let mut last_published: Option<Instant> = None;
        let mut last_fov = f32::NAN;
        let mut last_draw = Instant::now() - Duration::from_secs(10);
        let mut topmost_checked = Instant::now();
        let mut msg = MSG::default();

        while !shared.is_exiting() {
            while PeekMessageW(&mut msg, None, 0, 0, PM_REMOVE).as_bool() {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }

            let settings = shared.settings_snapshot();
            if !settings.overlay_enabled {
                if visible {
                    let _ = ShowWindow(hwnd, SW_HIDE);
                    visible = false;
                }
                std::thread::sleep(Duration::from_millis(50));
                continue;
            }

            if rect.is_none() || rect_checked.elapsed() > Duration::from_secs(2) {
                rect_checked = Instant::now();
                rect = monitor_rect(&settings);
            }
            let Some((x, y, width, height)) = rect else {
                std::thread::sleep(Duration::from_millis(100));
                continue;
            };
            // Move as well as resize: switching to a monitor with the same
            // resolution still changes the origin.
            if placed != Some((x, y, width, height)) {
                if !canvas.is_size(width as usize, height as usize) {
                    if !canvas.resize(width as usize, height as usize) {
                        std::thread::sleep(Duration::from_millis(100));
                        continue;
                    }
                }
                let _ = SetWindowPos(
                    hwnd,
                    None,
                    x,
                    y,
                    width,
                    height,
                    SWP_NOACTIVATE | SWP_NOZORDER,
                );
                placed = Some((x, y, width, height));
            }
            if !visible {
                let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
                visible = true;
            }
            // Games and other topmost windows can end up above us; re-assert
            // our place at the top of the topmost stack periodically.
            if topmost_checked.elapsed() > Duration::from_millis(500) {
                topmost_checked = Instant::now();
                let _ = SetWindowPos(
                    hwnd,
                    Some(HWND_TOPMOST),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE,
                );
            }

            let detections = shared.detections.lock().unwrap().clone();
            let stats = shared.stats.lock().unwrap().clone();
            let published = detections.as_ref().map(|set| set.published);
            let changed = published != last_published || settings.fov_percent != last_fov;

            if changed || last_draw.elapsed() > Duration::from_millis(500) {
                last_published = published;
                last_fov = settings.fov_percent;
                last_draw = Instant::now();

                let (w, h) = (canvas.width, canvas.height);
                let buffer = canvas.buffer();
                buffer.fill(0);

                // Detections live in captured-frame space; the overlay covers
                // the whole monitor, so shift by the capture origin.
                let offset = (stats.frame_origin.0 - x, stats.frame_origin.1 - y);
                if let Some(set) = &detections {
                    if set.published.elapsed() < Duration::from_millis(350) {
                        for det in &set.items {
                            let color = if det.class == settings.head_class {
                                HEAD_COLOR
                            } else if det.class == settings.body_class {
                                BODY_COLOR
                            } else {
                                OTHER_COLOR
                            };
                            draw_detection(buffer, w, h, det, offset, color);
                        }
                    }
                }
                let (acx, acy) = crate::aim::aim_center(&settings, w as u32, h as u32, (x, y));
                draw_fov(buffer, w, h, settings.fov_percent, acx as f32, acy as f32);
                if let Some((tx, ty)) = stats.target {
                    if stats.frame_size.0 > 0 && stats.frame_size.1 > 0 {
                        draw_target(
                            buffer,
                            w,
                            h,
                            tx + offset.0 as f32,
                            ty + offset.1 as f32,
                        );
                    }
                }

                let point_dst = POINT { x, y };
                let size = SIZE {
                    cx: width,
                    cy: height,
                };
                let point_src = POINT { x: 0, y: 0 };
                let blend = BLENDFUNCTION {
                    BlendOp: AC_SRC_OVER as u8,
                    BlendFlags: 0,
                    SourceConstantAlpha: 255,
                    AlphaFormat: AC_SRC_ALPHA as u8,
                };
                let _ = UpdateLayeredWindow(
                    hwnd,
                    Some(canvas.screen),
                    Some(&point_dst),
                    Some(&size),
                    Some(canvas.mem),
                    Some(&point_src),
                    COLORREF(0),
                    Some(&blend),
                    ULW_ALPHA,
                );
            }

            std::thread::sleep(Duration::from_millis(2));
        }
    }
}

fn monitor_rect(settings: &Settings) -> Option<(i32, i32, i32, i32)> {
    let monitors = xcap::Monitor::all().ok()?;
    if monitors.is_empty() {
        return None;
    }
    let monitor = &monitors[settings.monitor_index.min(monitors.len() - 1)];
    Some((
        monitor.x().ok()?,
        monitor.y().ok()?,
        monitor.width().ok()? as i32,
        monitor.height().ok()? as i32,
    ))
}

fn draw_detection(
    buffer: &mut [u8],
    width: usize,
    height: usize,
    det: &Detection,
    offset: (i32, i32),
    color: (u8, u8, u8),
) {
    // Capture and screen are both physical pixels, so this is 1:1 plus the
    // capture origin.
    let x1 = det.x as i32 + offset.0;
    let y1 = det.y as i32 + offset.1;
    let x2 = (det.x + det.w) as i32 + offset.0;
    let y2 = (det.y + det.h) as i32 + offset.1;
    for offset in 0..2 {
        draw_line(buffer, width, height, x1, y1 + offset, x2, y1 + offset, color);
        draw_line(buffer, width, height, x1, y2 - offset, x2, y2 - offset, color);
        draw_line(buffer, width, height, x1 + offset, y1, x1 + offset, y2, color);
        draw_line(buffer, width, height, x2 - offset, y1, x2 - offset, y2, color);
    }
}

fn draw_fov(
    buffer: &mut [u8],
    width: usize,
    height: usize,
    fov_percent: f32,
    cx: f32,
    cy: f32,
) {
    let fov = (fov_percent / 100.0).max(0.01);
    let radius = width.min(height) as f32 / 2.0 * fov;
    draw_ellipse(buffer, width, height, cx, cy, radius, radius, FOV_COLOR);
    draw_line(buffer, width, height, cx as i32 - 8, cy as i32, cx as i32 + 8, cy as i32, FOV_COLOR);
    draw_line(buffer, width, height, cx as i32, cy as i32 - 8, cx as i32, cy as i32 + 8, FOV_COLOR);
}

fn draw_target(buffer: &mut [u8], width: usize, height: usize, x: f32, y: f32) {
    let cx = x as i32;
    let cy = y as i32;
    for dy in -3..=3 {
        for dx in -3..=3 {
            if dx * dx + dy * dy <= 9 {
                put_pixel(buffer, width, height, cx + dx, cy + dy, TARGET_COLOR);
            }
        }
    }
}

fn draw_ellipse(
    buffer: &mut [u8],
    width: usize,
    height: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    color: (u8, u8, u8),
) {
    let steps = (((rx + ry) * 2.0) as usize).max(64);
    let mut prev: Option<(i32, i32)> = None;
    for i in 0..=steps {
        let t = i as f32 / steps as f32 * std::f32::consts::TAU;
        let point = (
            (cx + rx * t.cos()).round() as i32,
            (cy + ry * t.sin()).round() as i32,
        );
        if let Some((px, py)) = prev {
            draw_line(buffer, width, height, px, py, point.0, point.1, color);
        }
        prev = Some(point);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_line(
    buffer: &mut [u8],
    width: usize,
    height: usize,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    color: (u8, u8, u8),
) {
    let dx = (x1 - x0).abs();
    let dy = -(y1 - y0).abs();
    let step_x = if x0 < x1 { 1 } else { -1 };
    let step_y = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let (mut x, mut y) = (x0, y0);
    loop {
        put_pixel(buffer, width, height, x, y, color);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += step_x;
        }
        if e2 <= dx {
            err += dx;
            y += step_y;
        }
    }
}

#[inline]
fn put_pixel(buffer: &mut [u8], width: usize, height: usize, x: i32, y: i32, color: (u8, u8, u8)) {
    if x < 0 || y < 0 || x >= width as i32 || y >= height as i32 {
        return;
    }
    let index = (y as usize * width + x as usize) * 4;
    // BGRA, opaque => premultiplied equals the colour itself.
    buffer[index] = color.2;
    buffer[index + 1] = color.1;
    buffer[index + 2] = color.0;
    buffer[index + 3] = 255;
}

struct Canvas {
    screen: HDC,
    mem: HDC,
    bitmap: HBITMAP,
    old_bitmap: HGDIOBJ,
    bits: *mut u8,
    width: usize,
    height: usize,
}

impl Canvas {
    unsafe fn new() -> Option<Self> {
        unsafe {
            let screen = GetDC(None);
            if screen.is_invalid() {
                return None;
            }
            let mem = CreateCompatibleDC(Some(screen));
            if mem.is_invalid() {
                let _ = ReleaseDC(None, screen);
                return None;
            }
            Some(Self {
                screen,
                mem,
                bitmap: HBITMAP::default(),
                old_bitmap: HGDIOBJ::default(),
                bits: std::ptr::null_mut(),
                width: 0,
                height: 0,
            })
        }
    }

    fn is_size(&self, width: usize, height: usize) -> bool {
        self.width == width && self.height == height
    }

    unsafe fn resize(&mut self, width: usize, height: usize) -> bool {
        if width == 0 || height == 0 {
            return false;
        }
        if self.is_size(width, height) {
            return true;
        }
        unsafe {
            if !self.bitmap.is_invalid() {
                SelectObject(self.mem, self.old_bitmap);
                let _ = DeleteObject(self.bitmap.into());
                self.bitmap = HBITMAP::default();
            }
            let mut info = BITMAPINFO::default();
            info.bmiHeader.biSize = std::mem::size_of_val(&info.bmiHeader) as u32;
            info.bmiHeader.biWidth = width as i32;
            info.bmiHeader.biHeight = -(height as i32); // top-down
            info.bmiHeader.biPlanes = 1;
            info.bmiHeader.biBitCount = 32;
            info.bmiHeader.biCompression = BI_RGB.0;

            let mut bits: *mut c_void = std::ptr::null_mut();
            let Ok(bitmap) = CreateDIBSection(
                Some(self.mem),
                &info,
                DIB_RGB_COLORS,
                &mut bits,
                None,
                0,
            ) else {
                return false;
            };
            self.old_bitmap = SelectObject(self.mem, bitmap.into());
            self.bitmap = bitmap;
            self.bits = bits as *mut u8;
            self.width = width;
            self.height = height;
            true
        }
    }

    fn buffer(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.bits, self.width * self.height * 4) }
    }
}

impl Drop for Canvas {
    fn drop(&mut self) {
        unsafe {
            if !self.bitmap.is_invalid() {
                SelectObject(self.mem, self.old_bitmap);
                let _ = DeleteObject(self.bitmap.into());
            }
            let _ = DeleteDC(self.mem);
            let _ = ReleaseDC(None, self.screen);
        }
    }
}
