// Single Win32 SendInput binding shared by the aim and the macro modules.
// Keeping one declaration avoids two incompatible views of the same symbol.

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MouseInput {
    pub dx: i32,
    pub dy: i32,
    pub mouse_data: u32,
    pub flags: u32,
    pub time: u32,
    pub extra_info: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct KeybdInput {
    pub vk: u16,
    pub scan: u16,
    pub flags: u32,
    pub time: u32,
    pub extra_info: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union InputUnion {
    pub mi: MouseInput,
    pub ki: KeybdInput,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Input {
    pub input_type: u32,
    pub data: InputUnion,
}

pub const INPUT_MOUSE: u32 = 0;
pub const INPUT_KEYBOARD: u32 = 1;
pub const MOUSEEVENTF_MOVE: u32 = 0x0001;
pub const MOUSEEVENTF_LEFTDOWN: u32 = 0x0002;
pub const MOUSEEVENTF_LEFTUP: u32 = 0x0004;
pub const MOUSEEVENTF_RIGHTDOWN: u32 = 0x0008;
pub const MOUSEEVENTF_RIGHTUP: u32 = 0x0010;
pub const MOUSEEVENTF_MIDDLEDOWN: u32 = 0x0020;
pub const MOUSEEVENTF_MIDDLEUP: u32 = 0x0040;
pub const KEYEVENTF_KEYUP: u32 = 0x0002;

#[link(name = "user32")]
unsafe extern "system" {
    fn SendInput(count: u32, inputs: *const Input, size: i32) -> u32;
}

fn send(input: Input) -> bool {
    unsafe { SendInput(1, &input, std::mem::size_of::<Input>() as i32) == 1 }
}

/// Relative mouse movement in counts.
pub fn send_mouse(dx: i32, dy: i32) -> bool {
    send(Input {
        input_type: INPUT_MOUSE,
        data: InputUnion {
            mi: MouseInput {
                dx,
                dy,
                flags: MOUSEEVENTF_MOVE,
                ..Default::default()
            },
        },
    })
}

/// Press or release a mouse button: 0 left, 1 right, 2 middle.
pub fn send_button(button: u8, down: bool) {
    let flags = match (button, down) {
        (0, true) => MOUSEEVENTF_LEFTDOWN,
        (0, false) => MOUSEEVENTF_LEFTUP,
        (1, true) => MOUSEEVENTF_RIGHTDOWN,
        (1, false) => MOUSEEVENTF_RIGHTUP,
        (_, true) => MOUSEEVENTF_MIDDLEDOWN,
        (_, false) => MOUSEEVENTF_MIDDLEUP,
    };
    send(Input {
        input_type: INPUT_MOUSE,
        data: InputUnion {
            mi: MouseInput {
                flags,
                ..Default::default()
            },
        },
    });
}

pub fn send_key(vk: u16, down: bool) {
    send(Input {
        input_type: INPUT_KEYBOARD,
        data: InputUnion {
            ki: KeybdInput {
                vk,
                flags: if down { 0 } else { KEYEVENTF_KEYUP },
                ..Default::default()
            },
        },
    });
}
