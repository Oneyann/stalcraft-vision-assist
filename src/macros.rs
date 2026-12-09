// Macro recorder and player: records real keyboard/mouse input (raw mouse
// deltas plus low-level key hooks) and replays it with the original timing.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use windows::core::w;
use windows::Win32::UI::Input::{
    GetRawInputData, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTHEADER, RID_INPUT, RIM_TYPEMOUSE,
    RIDEV_INPUTSINK, RegisterRawInputDevices,
};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CallNextHookEx, CreateWindowExW, DefWindowProcW, DispatchMessageW, GetMessageW,
    KBDLLHOOKSTRUCT, LLKHF_INJECTED, LLMHF_INJECTED, MSG, MSLLHOOKSTRUCT, RegisterClassW,
    SetWindowsHookExW, TranslateMessage, UnhookWindowsHookEx, WH_KEYBOARD_LL, WH_MOUSE_LL,
    WINDOW_EX_STYLE, WINDOW_STYLE, WM_INPUT, WM_KEYDOWN, WM_LBUTTONDOWN, WM_LBUTTONUP,
    WM_MBUTTONDOWN, WM_MBUTTONUP, WM_RBUTTONDOWN, WM_RBUTTONUP, WM_SYSKEYDOWN, WNDCLASSW,
};

const VK_F6: u32 = 0x75;
const VK_F8: u32 = 0x77;
const VK_ESCAPE: u32 = 0x1B;

use crate::win_input::{send_button, send_key, send_mouse};



#[derive(Clone, Copy, Debug)]
enum Ev {
    Key { vk: u16, down: bool },
    Move { dx: i32, dy: i32 },
    Button { button: u8, down: bool },
}

#[derive(Clone, Copy)]
struct Timed {
    t: u64,
    ev: Ev,
}

static RECORDING: AtomicBool = AtomicBool::new(false);
static PLAYING: AtomicBool = AtomicBool::new(false);
/// Generation of the current playback: bumped on every play/stop, so an old
/// playback thread can never interfere with a new one.
static PLAY_TOKEN: AtomicU64 = AtomicU64::new(0);
static F6_DOWN: AtomicBool = AtomicBool::new(false);
static F8_DOWN: AtomicBool = AtomicBool::new(false);
static EPOCH_MS: AtomicU64 = AtomicU64::new(0);
static LOOPING: AtomicBool = AtomicBool::new(false);
static SPEED_X100: AtomicU32 = AtomicU32::new(100);
static EVENTS: OnceLock<Mutex<Vec<Timed>>> = OnceLock::new();
static STATUS: OnceLock<Mutex<String>> = OnceLock::new();
static DIR: OnceLock<Mutex<String>> = OnceLock::new();
static LAST_FILE: OnceLock<Mutex<String>> = OnceLock::new();

fn events() -> &'static Mutex<Vec<Timed>> {
    EVENTS.get_or_init(|| Mutex::new(Vec::new()))
}

fn set_status(text: &str) {
    *STATUS.get_or_init(|| Mutex::new(String::new())).lock().unwrap() = text.to_string();
}

pub fn status() -> String {
    STATUS
        .get_or_init(|| Mutex::new(String::new()))
        .lock()
        .unwrap()
        .clone()
}

fn dir() -> String {
    DIR.get_or_init(|| Mutex::new(String::new()))
        .lock()
        .unwrap()
        .clone()
}

pub fn set_dir(path: &str) {
    *DIR.get_or_init(|| Mutex::new(String::new())).lock().unwrap() = path.to_string();
}

pub fn set_options(looping: bool, speed: f32) {
    LOOPING.store(looping, Ordering::Relaxed);
    SPEED_X100.store((speed.clamp(0.25, 4.0) * 100.0) as u32, Ordering::Relaxed);
}

pub fn is_recording() -> bool {
    RECORDING.load(Ordering::Relaxed)
}

pub fn is_playing() -> bool {
    PLAYING.load(Ordering::Relaxed)
}

pub fn event_count() -> usize {
    events().lock().unwrap().len()
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn push(ev: Ev) {
    let t = now_ms().saturating_sub(EPOCH_MS.load(Ordering::Relaxed));
    let mut list = events().lock().unwrap();
    // Coalesce consecutive mouse moves so files stay small.
    if let Ev::Move { dx, dy } = ev {
        if let Some(last) = list.last_mut() {
            if let Ev::Move { dx: ldx, dy: ldy } = &mut last.ev {
                if t.saturating_sub(last.t) < 8 {
                    *ldx += dx;
                    *ldy += dy;
                    last.t = t;
                    return;
                }
            }
        }
    }
    list.push(Timed { t, ev });
}

pub fn toggle_record() {
    if RECORDING.load(Ordering::Relaxed) {
        stop_record();
    } else {
        start_record();
    }
}

fn start_record() {
    if PLAYING.load(Ordering::Relaxed) {
        set_status("сначала останови воспроизведение");
        return;
    }
    events().lock().unwrap().clear();
    EPOCH_MS.store(now_ms(), Ordering::Relaxed);
    RECORDING.store(true, Ordering::Relaxed);
    set_status("запись… F6 - остановить");
}

fn stop_record() {
    if !RECORDING.swap(false, Ordering::Relaxed) {
        return;
    }
    // This can run inside the input hook: only take the events (a move) and
    // let a worker thread write the file.
    let list = std::mem::take(&mut *events().lock().unwrap());
    std::thread::spawn(move || match save_events(&list) {
        Some(path) => set_status(&format!("сохранено: {}", path.display())),
        None => set_status("запись пуста"),
    });
}

/// Called when the program exits: never lose an ongoing recording.
pub fn shutdown() {
    if RECORDING.load(Ordering::Relaxed) {
        stop_record();
    }
    stop_play();
}

fn save_events(list: &[Timed]) -> Option<PathBuf> {
    if list.is_empty() {
        return None;
    }
    let root = PathBuf::from(dir());
    std::fs::create_dir_all(&root).ok()?;
    let path = root.join(format!("macro_{}.txt", now_ms()));
    let mut text = String::from("# sva macro v1\n");
    for item in list {
        match item.ev {
            Ev::Key { vk, down } => {
                text.push_str(&format!("k {} {} {}\n", vk, down as u8, item.t))
            }
            Ev::Move { dx, dy } => text.push_str(&format!("m {} {} {}\n", dx, dy, item.t)),
            Ev::Button { button, down } => {
                text.push_str(&format!("b {} {} {}\n", button, down as u8, item.t))
            }
        }
    }
    std::fs::write(&path, text).ok()?;
    *LAST_FILE.get_or_init(|| Mutex::new(String::new())).lock().unwrap() =
        path.display().to_string();
    Some(path)
}

pub fn list_files() -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir())
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().map(|e| e == "txt").unwrap_or(false))
                .collect()
        })
        .unwrap_or_default();
    files.sort();
    files
}

pub fn play_last() {
    let last = LAST_FILE
        .get_or_init(|| Mutex::new(String::new()))
        .lock()
        .unwrap()
        .clone();
    let path = if !last.is_empty() && Path::new(&last).exists() {
        PathBuf::from(last)
    } else {
        match list_files().last() {
            Some(newest) => newest.clone(),
            None => {
                set_status("нет сохранённых макросов");
                return;
            }
        }
    };
    play_file(&path);
}

pub fn play_file(path: &Path) {
    if RECORDING.load(Ordering::Relaxed) {
        set_status("сначала останови запись");
        return;
    }
    if PLAYING.load(Ordering::Relaxed) {
        set_status("уже воспроизводится");
        return;
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        PLAYING.store(false, Ordering::Relaxed);
        set_status("не удалось прочитать файл");
        return;
    };
    let mut list: Vec<Timed> = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() != 4 {
            continue;
        }
        let Ok(a) = parts[1].parse::<i32>() else { continue };
        let Ok(b) = parts[2].parse::<i32>() else { continue };
        let Ok(t) = parts[3].parse::<u64>() else { continue };
        let ev = match parts[0] {
            "k" => Ev::Key { vk: a as u16, down: b != 0 },
            "m" => Ev::Move { dx: a, dy: b },
            "b" => Ev::Button { button: a as u8, down: b != 0 },
            _ => continue,
        };
        list.push(Timed { t, ev });
    }
    if list.is_empty() {
        PLAYING.store(false, Ordering::Relaxed);
        set_status("в файле нет событий");
        return;
    }
    let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
    // Each playback gets a generation: a stale thread can never stop or
    // double-inject into a newer one.
    let token = PLAY_TOKEN.fetch_add(1, Ordering::Relaxed) + 1;
    PLAYING.store(true, Ordering::Relaxed);
    set_status(&format!("старт через 2 с… переключись в игру ({name})"));
    std::thread::spawn(move || playback(list, token, name));
}

pub fn stop_play() {
    PLAY_TOKEN.fetch_add(1, Ordering::Relaxed);
    PLAYING.store(false, Ordering::Relaxed);
}

fn playback(list: Vec<Timed>, token: u64, name: String) {
    let alive = || PLAY_TOKEN.load(Ordering::Relaxed) == token;
    let speed = SPEED_X100.load(Ordering::Relaxed) as f64 / 100.0;
    let looping = LOOPING.load(Ordering::Relaxed);
    // Give the user time to focus the game: clicking "Play" leaves the focus
    // in our own window.
    let mut held: Vec<Ev> = Vec::new();
    wait_until(Instant::now(), Duration::from_secs(2), &alive);
    'run: loop {
        let start = Instant::now();
        for item in &list {
            if !alive() {
                break 'run;
            }
            wait_until(
                start,
                Duration::from_millis((item.t as f64 / speed) as u64),
                &alive,
            );
            if !alive() {
                break 'run;
            }
            send_tracked(item.ev, &mut held);
        }
        if !looping || !alive() {
            break;
        }
    }
    // Never leave a key or button logically held, whatever ended the run.
    for ev in held.iter().rev() {
        match *ev {
            Ev::Key { vk, .. } => send_key(vk, false),
            Ev::Button { button, .. } => send_button(button, false),
            Ev::Move { .. } => {}
        }
    }
    if alive() {
        PLAYING.store(false, Ordering::Relaxed);
        set_status(&format!("воспроизведение завершено: {name}"));
    }
}

fn send_tracked(ev: Ev, held: &mut Vec<Ev>) {
    match ev {
        Ev::Key { vk, down } => {
            if down {
                held.push(Ev::Key { vk, down: true });
            } else {
                held.retain(|h| !matches!(h, Ev::Key { vk: k, .. } if *k == vk));
            }
            send_key(vk, down);
        }
        Ev::Button { button, down } => {
            if down {
                held.push(Ev::Button { button, down: true });
            } else {
                held.retain(|h| !matches!(h, Ev::Button { button: b, .. } if *b == button));
            }
            send_button(button, down);
        }
        Ev::Move { dx, dy } => {
            send_mouse(dx, dy);
        }
    }
}

/// Sleeps until `due` (measured from `start`), waking every few ms so a stop
/// request is honoured immediately instead of after a long pause.
fn wait_until(start: Instant, due: Duration, alive: &impl Fn() -> bool) {
    while start.elapsed() < due {
        if !alive() {
            return;
        }
        let left = due - start.elapsed();
        std::thread::sleep(left.min(Duration::from_millis(5)));
    }
}

pub fn spawn() {
    std::thread::spawn(|| {
        if let Err(err) = run_hooks() {
            set_status(&format!("перехват ввода не удался: {err}"));
        }
    });
}

unsafe extern "system" fn keyboard_hook(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 {
        let info = unsafe { &*(lparam.0 as *const KBDLLHOOKSTRUCT) };
        if (info.flags & LLKHF_INJECTED).0 == 0 {
            let down = matches!(wparam.0 as u32, WM_KEYDOWN | WM_SYSKEYDOWN);
            // Hotkeys are consumed entirely (their key-up too) and ignore
            // autorepeat, so they never leak into a recording.
            match info.vkCode {
                VK_F6 => {
                    if !down {
                        F6_DOWN.store(false, Ordering::Relaxed);
                    } else if !F6_DOWN.swap(true, Ordering::Relaxed) {
                        toggle_record();
                    }
                    return unsafe { CallNextHookEx(None, code, wparam, lparam) };
                }
                VK_F8 => {
                    if !down {
                        F8_DOWN.store(false, Ordering::Relaxed);
                    } else if !F8_DOWN.swap(true, Ordering::Relaxed) {
                        stop_play();
                    }
                    return unsafe { CallNextHookEx(None, code, wparam, lparam) };
                }
                VK_ESCAPE if down && is_playing() => stop_play(),
                _ => {}
            }
            if RECORDING.load(Ordering::Relaxed) {
                push(Ev::Key {
                    vk: info.vkCode as u16,
                    down,
                });
            }
        }
    }
    unsafe { CallNextHookEx(None, code, wparam, lparam) }
}

unsafe extern "system" fn mouse_hook(code: i32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
    if code >= 0 && RECORDING.load(Ordering::Relaxed) {
        let info = unsafe { &*(lparam.0 as *const MSLLHOOKSTRUCT) };
        if info.flags & LLMHF_INJECTED == 0 {
            let ev = match wparam.0 as u32 {
                WM_LBUTTONDOWN => Some((0, true)),
                WM_LBUTTONUP => Some((0, false)),
                WM_RBUTTONDOWN => Some((1, true)),
                WM_RBUTTONUP => Some((1, false)),
                WM_MBUTTONDOWN => Some((2, true)),
                WM_MBUTTONUP => Some((2, false)),
                _ => None,
            };
            if let Some((button, down)) = ev {
                push(Ev::Button { button, down });
            }
        }
    }
    unsafe { CallNextHookEx(None, code, wparam, lparam) }
}

unsafe extern "system" fn raw_window_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if msg == WM_INPUT {
        unsafe { handle_raw_input(lparam) };
        return LRESULT(0);
    }
    unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
}

unsafe fn handle_raw_input(lparam: LPARAM) {
    if !RECORDING.load(Ordering::Relaxed) {
        return;
    }
    let header_size = std::mem::size_of::<RAWINPUTHEADER>() as u32;
    let mut size = 0u32;
    let res = unsafe {
        GetRawInputData(
            HRAWINPUT(lparam.0 as *mut _),
            RID_INPUT,
            None,
            &mut size,
            header_size,
        )
    };
    if res == u32::MAX || size == 0 {
        return;
    }
    // RAWINPUT requires 4-byte alignment while Vec<u8> only guarantees 1,
    // so the packet is read through u32 words.
    let mut words = vec![0u32; (size as usize).div_ceil(4)];
    let read = unsafe {
        GetRawInputData(
            HRAWINPUT(lparam.0 as *mut _),
            RID_INPUT,
            Some(words.as_mut_ptr() as *mut std::ffi::c_void),
            &mut size,
            header_size,
        )
    };
    if read == u32::MAX || read as usize > words.len() * 4 {
        return;
    }
    let packet = unsafe { &*(words.as_ptr() as *const RAWINPUT) };
    if packet.header.dwType != RIM_TYPEMOUSE.0 {
        return;
    }
    // `data` is a union: read the mouse member only when the size fits.
    if (packet.header.dwSize as usize) < std::mem::size_of::<RAWINPUT>() {
        return;
    }
    let mouse = unsafe { packet.data.mouse };
    if mouse.usFlags.0 & 0x01 != 0 {
        return; // absolute coordinates (tablet, remote desktop)
    }
    if mouse.lLastX != 0 || mouse.lLastY != 0 {
        push(Ev::Move {
            dx: mouse.lLastX,
            dy: mouse.lLastY,
        });
    }
}

fn run_hooks() -> Result<(), String> {
    unsafe {
        let instance = GetModuleHandleW(None).map_err(|e| e.to_string())?;
        let class_name = w!("SVA_MacroSink");
        let wc = WNDCLASSW {
            lpfnWndProc: Some(raw_window_proc),
            hInstance: instance.into(),
            lpszClassName: class_name,
            ..Default::default()
        };
        RegisterClassW(&wc);
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE::default(),
            class_name,
            w!("sink"),
            WINDOW_STYLE::default(),
            0,
            0,
            0,
            0,
            None,
            None,
            Some(instance.into()),
            None,
        )
        .map_err(|e| e.to_string())?;

        let device = RAWINPUTDEVICE {
            usUsagePage: 1,
            usUsage: 2, // mouse
            dwFlags: RIDEV_INPUTSINK, // receive even when another window is focused
            hwndTarget: hwnd,
        };
        if RegisterRawInputDevices(&[device], std::mem::size_of::<RAWINPUTDEVICE>() as u32).is_err()
        {
            return Err("RegisterRawInputDevices".to_string());
        }

        let _keyboard =
            SetWindowsHookExW(WH_KEYBOARD_LL, Some(keyboard_hook), None, 0)
                .map_err(|e| format!("keyboard hook: {e}"))?;
        let _mouse = SetWindowsHookExW(WH_MOUSE_LL, Some(mouse_hook), None, 0)
            .map_err(|e| format!("mouse hook: {e}"))?;

        let mut msg = MSG::default();
        loop {
            let ret = GetMessageW(&mut msg, None, 0, 0);
            // 0 = WM_QUIT, -1 = error; as_bool() treats -1 as "true".
            if ret.0 == 0 || ret.0 == -1 {
                break;
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        let _ = UnhookWindowsHookEx(_keyboard);
        let _ = UnhookWindowsHookEx(_mouse);
    }
    Ok(())
}
