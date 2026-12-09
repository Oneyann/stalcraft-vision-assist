// Locates the game window so that aiming and the overlay use the centre of
// its client area instead of the centre of the monitor. In windowed mode the
// title bar and borders shift the game's crosshair away from the monitor
// centre, which made the overlay crosshair look misplaced.
use std::sync::Mutex;
use std::time::{Duration, Instant};
use windows::core::BOOL;
use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT};

/// (window title substring, when, client centre) of the last lookup.
static CACHE: Mutex<Option<(String, Instant, Option<(i32, i32)>)>> = Mutex::new(None);
/// Same caching for the client rectangle used by the capture thread.
static RECT_CACHE: Mutex<Option<(String, Instant, Option<(i32, i32, u32, u32)>)>> =
    Mutex::new(None);
/// Foreground check, cached briefly: the aim loop asks every millisecond.
static FG_CACHE: Mutex<Option<(String, Instant, bool)>> = Mutex::new(None);

/// True when the foreground window's title contains `needle`
/// (case-insensitive). An empty needle always matches.
pub fn foreground_matches(needle: &str) -> bool {
    if needle.trim().is_empty() {
        return true;
    }
    {
        let cache = FG_CACHE.lock().unwrap();
        if let Some((key, at, value)) = cache.as_ref() {
            if key == needle && at.elapsed() < Duration::from_millis(50) {
                return *value;
            }
        }
    }
    let value = unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.0.is_null() {
            false
        } else {
            match window_title(hwnd) {
                Some(title) => title.to_lowercase().contains(&needle.to_lowercase()),
                None => false,
            }
        }
    };
    *FG_CACHE.lock().unwrap() = Some((needle.to_string(), Instant::now(), value));
    value
}
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetClientRect, GetForegroundWindow, GetWindowTextLengthW, GetWindowTextW,
    IsWindow, IsWindowVisible,
};

/// Visible top-level windows with a non-empty title, excluding our own UI.
pub fn list_windows() -> Vec<String> {
    let mut titles: Vec<String> = Vec::new();
    let ptr = &mut titles as *mut Vec<String> as isize;
    unsafe {
        let _ = EnumWindows(Some(enum_proc), LPARAM(ptr));
    }
    titles.sort();
    titles.dedup();
    titles
}

unsafe extern "system" fn enum_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let titles = unsafe { &mut *(lparam.0 as *mut Vec<String>) };
    if unsafe { IsWindowVisible(hwnd).as_bool() } {
        if let Some(title) = unsafe { window_title(hwnd) } {
            if title != crate::shared::WINDOW_TITLE {
                titles.push(title);
            }
        }
    }
    BOOL(1) // keep enumerating
}

unsafe fn window_title(hwnd: HWND) -> Option<String> {
    if !unsafe { IsWindow(Some(hwnd)).as_bool() } {
        return None;
    }
    let len = unsafe { GetWindowTextLengthW(hwnd) };
    if len <= 0 {
        return None;
    }
    let mut buf = vec![0u16; len as usize + 1];
    let read = unsafe { GetWindowTextW(hwnd, &mut buf) };
    if read <= 0 {
        return None;
    }
    let title = String::from_utf16_lossy(&buf[..read as usize]);
    let title = title.trim().to_string();
    if title.is_empty() { None } else { Some(title) }
}

struct Search<'a> {
    needle: &'a str,
    found: Option<HWND>,
}

/// Screen coordinates of the client-area centre of the first visible window
/// whose title contains `needle` (case-insensitive).
///
/// The aim loop calls this every millisecond, so the result is cached for a
/// moment: enumerating every window at 1 kHz would waste a whole core.
pub fn client_center(needle: &str) -> Option<(i32, i32)> {
    if needle.trim().is_empty() {
        return None;
    }
    {
        let cache = CACHE.lock().unwrap();
        if let Some((key, at, value)) = cache.as_ref() {
            if key == needle && at.elapsed() < Duration::from_millis(500) {
                return *value;
            }
        }
    }
    let value = find_client_center(needle);
    *CACHE.lock().unwrap() = Some((needle.to_string(), Instant::now(), value));
    value
}

fn find_window(needle: &str) -> Option<HWND> {
    let mut search = Search {
        needle,
        found: None,
    };
    let ptr = &mut search as *mut Search as isize;
    unsafe {
        let _ = EnumWindows(Some(find_proc), LPARAM(ptr));
    }
    search.found
}

fn find_client_center(needle: &str) -> Option<(i32, i32)> {
    let hwnd = find_window(needle)?;
    // Окно может исчезнуть между перечислением и вызовом API: проверяем,
    // что оно ещё существует.
    unsafe {
        if !IsWindow(Some(hwnd)).as_bool() {
            return None;
        }
    }
    let mut rect = RECT::default();
    unsafe {
        GetClientRect(hwnd, &mut rect).ok()?;
    }
    let mut point = POINT {
        x: (rect.left + rect.right) / 2,
        y: (rect.top + rect.bottom) / 2,
    };
    unsafe {
        if !ClientToScreen(hwnd, &mut point).as_bool() {
            return None;
        }
    }
    Some((point.x, point.y))
}

/// Client rectangle in screen coordinates (cached like the centre).
pub fn client_rect(needle: &str) -> Option<(i32, i32, u32, u32)> {
    if needle.trim().is_empty() {
        return None;
    }
    {
        let cache = RECT_CACHE.lock().unwrap();
        if let Some((key, at, value)) = cache.as_ref() {
            if key == needle && at.elapsed() < Duration::from_millis(500) {
                return *value;
            }
        }
    }
    let value = find_client_rect(needle);
    *RECT_CACHE.lock().unwrap() = Some((needle.to_string(), Instant::now(), value));
    value
}

fn find_client_rect(needle: &str) -> Option<(i32, i32, u32, u32)> {
    let hwnd = find_window(needle)?;
    unsafe {
        if !IsWindow(Some(hwnd)).as_bool() {
            return None;
        }
    }
    let mut rect = RECT::default();
    unsafe {
        GetClientRect(hwnd, &mut rect).ok()?;
    }
    let mut top_left = POINT {
        x: rect.left,
        y: rect.top,
    };
    unsafe {
        if !ClientToScreen(hwnd, &mut top_left).as_bool() {
            return None;
        }
    }
    let width = (rect.right - rect.left).max(0) as u32;
    let height = (rect.bottom - rect.top).max(0) as u32;
    if width == 0 || height == 0 {
        return None;
    }
    Some((top_left.x, top_left.y, width, height))
}

unsafe extern "system" fn find_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
    let search = unsafe { &mut *(lparam.0 as *mut Search) };
    if unsafe { IsWindowVisible(hwnd).as_bool() } {
        if let Some(title) = unsafe { window_title(hwnd) } {
            if title
                .to_lowercase()
                .contains(&search.needle.to_lowercase())
            {
                search.found = Some(hwnd);
                return BOOL(0); // stop
            }
        }
    }
    BOOL(1)
}
