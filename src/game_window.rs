// Locates the game window so that aiming and the overlay use the centre of
// its client area instead of the centre of the monitor. In windowed mode the
// title bar and borders shift the game's crosshair away from the monitor
// centre, which made the overlay crosshair look misplaced.
use windows::core::BOOL;
use windows::Win32::Foundation::{HWND, LPARAM, POINT, RECT};
use windows::Win32::Graphics::Gdi::ClientToScreen;
use windows::Win32::UI::WindowsAndMessaging::{
    EnumWindows, GetClientRect, GetWindowTextLengthW, GetWindowTextW, IsWindowVisible,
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
pub fn client_center(needle: &str) -> Option<(i32, i32)> {
    if needle.trim().is_empty() {
        return None;
    }
    let mut search = Search {
        needle,
        found: None,
    };
    let ptr = &mut search as *mut Search as isize;
    unsafe {
        let _ = EnumWindows(Some(find_proc), LPARAM(ptr));
    }
    let hwnd = search.found?;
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
