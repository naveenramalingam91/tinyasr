//! Clipboard-preserving text insertion into the currently focused application.
//!
//! Saves the user's existing clipboard text, writes the clean UTF-8 transcript
//! (preserving Tamil/Hindi/CJK/RTL/Emoji and multi-line paragraphs), triggers the
//! app-appropriate paste shortcut (`Cmd+V`, `Ctrl+V`, `Ctrl+Shift+V`, or `Shift+Insert`),
//! and restores the user's clipboard after a brief settle delay.

use std::thread;
use std::time::Duration;

use arboard::Clipboard;

use crate::context::{ActiveWindowInfo, PasteShortcut};
use crate::{OsError, Result};

/// Configuration for pasting dictated text into the active window.
#[derive(Clone, Copy, Debug)]
pub struct PasteOptions {
    /// Restore the user's previous clipboard contents after pasting.
    pub restore_clipboard: bool,
    /// Delay in milliseconds to allow the target app to read the clipboard before restoring.
    pub restore_delay_ms: u64,
}

impl Default for PasteOptions {
    fn default() -> Self {
        Self {
            restore_clipboard: true,
            restore_delay_ms: 220,
        }
    }
}

/// Write `text` directly to the OS clipboard without triggering paste.
pub fn copy_to_clipboard(text: &str) -> Result<()> {
    #[cfg(target_os = "linux")]
    if is_wayland_session() && has_cmd("wl-copy") {
        let mut child = std::process::Command::new("wl-copy")
            .stdin(std::process::Stdio::piped())
            .spawn()?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            stdin.write_all(text.as_bytes())?;
        }
        let status = child.wait()?;
        if status.success() {
            return Ok(());
        }
    }

    let mut cb = Clipboard::new().map_err(|e| OsError::Clipboard(e.to_string()))?;
    cb.set_text(text.to_string())
        .map_err(|e| OsError::Clipboard(e.to_string()))
}

/// Insert `text` into the currently focused window while preserving the user's clipboard.
pub fn inject_text(text: &str, active_window: &ActiveWindowInfo, opts: PasteOptions) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }

    let previous = if opts.restore_clipboard {
        read_clipboard_text().ok()
    } else {
        None
    };

    write_transient_clipboard(text)?;
    // Give the window server a brief tick to publish the new clipboard selection.
    thread::sleep(Duration::from_millis(25));

    let shortcut = active_window.recommended_paste_shortcut();
    send_paste_shortcut(shortcut)?;

    if let Some(prev_text) = previous {
        let delay = Duration::from_millis(opts.restore_delay_ms);
        thread::spawn(move || {
            thread::sleep(delay);
            let _ = copy_to_clipboard(&prev_text);
        });
    }

    Ok(())
}

fn read_clipboard_text() -> Result<String> {
    #[cfg(target_os = "linux")]
    if is_wayland_session() && has_cmd("wl-paste") {
        if let Ok(out) = std::process::Command::new("wl-paste").arg("--no-newline").output() {
            if out.status.success() {
                return Ok(String::from_utf8_lossy(&out.stdout).into_owned());
            }
        }
    }

    let mut cb = Clipboard::new().map_err(|e| OsError::Clipboard(e.to_string()))?;
    cb.get_text().map_err(|e| OsError::Clipboard(e.to_string()))
}

fn write_transient_clipboard(text: &str) -> Result<()> {
    #[cfg(target_os = "windows")]
    {
        if write_windows_clipboard_excluding_history(text).is_ok() {
            return Ok(());
        }
    }
    copy_to_clipboard(text)
}

#[cfg(target_os = "macos")]
fn send_paste_shortcut(_shortcut: PasteShortcut) -> Result<()> {
    let status = std::process::Command::new("osascript")
        .args(["-e", r#"tell application "System Events" to keystroke "v" using command down"#])
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(OsError::Paste(
            "macOS Accessibility permission required to send Cmd+V".to_string(),
        ))
    }
}

#[cfg(target_os = "windows")]
fn send_paste_shortcut(shortcut: PasteShortcut) -> Result<()> {
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, SendInput, VK_CONTROL, VK_SHIFT,
    };

    const VK_V: u16 = 0x56;
    let key = |vk: u16, flags: u32| INPUT {
        r#type: INPUT_KEYBOARD,
        Anonymous: INPUT_0 {
            ki: KEYBDINPUT {
                wVk: vk,
                wScan: 0,
                dwFlags: flags,
                time: 0,
                dwExtraInfo: 0,
            },
        },
    };

    let mut inputs = Vec::with_capacity(6);
    inputs.push(key(VK_CONTROL, 0));
    if shortcut == PasteShortcut::CtrlShiftV {
        inputs.push(key(VK_SHIFT, 0));
    }
    inputs.push(key(VK_V, 0));
    inputs.push(key(VK_V, KEYEVENTF_KEYUP));
    if shortcut == PasteShortcut::CtrlShiftV {
        inputs.push(key(VK_SHIFT, KEYEVENTF_KEYUP));
    }
    inputs.push(key(VK_CONTROL, KEYEVENTF_KEYUP));

    let sent = unsafe { SendInput(inputs.len() as u32, inputs.as_ptr(), std::mem::size_of::<INPUT>() as i32) };
    if sent == inputs.len() as u32 {
        Ok(())
    } else {
        Err(OsError::Paste("Win32 SendInput failed (is target window elevated?)".to_string()))
    }
}

#[cfg(target_os = "windows")]
fn write_windows_clipboard_excluding_history(text: &str) -> Result<()> {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::DataExchange::{
        CloseClipboard, EmptyClipboard, OpenClipboard, RegisterClipboardFormatW, SetClipboardData,
    };
    use windows_sys::Win32::System::Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalUnlock};

    const CF_UNICODETEXT: u32 = 13;

    let wide: Vec<u16> = OsStr::new(text).encode_wide().chain(std::iter::once(0)).collect();
    let byte_len = wide.len() * 2;

    unsafe {
        if OpenClipboard(std::ptr::null_mut()) == 0 {
            return Err(OsError::Clipboard("OpenClipboard failed".into()));
        }
        EmptyClipboard();

        let hmem = GlobalAlloc(GMEM_MOVEABLE, byte_len);
        if !hmem.is_null() {
            let ptr = GlobalLock(hmem) as *mut u16;
            if !ptr.is_null() {
                std::ptr::copy_nonoverlapping(wide.as_ptr(), ptr, wide.len());
                GlobalUnlock(hmem);
                SetClipboardData(CF_UNICODETEXT, hmem as HANDLE);
            }
        }

        // Prevent polluting Windows 10/11 Win+V Clipboard History and Cloud Sync.
        for fmt_name in [
            "ExcludeClipboardContentFromMonitorProcessing",
            "CanIncludeInClipboardHistory",
        ] {
            let name_w: Vec<u16> = OsStr::new(fmt_name).encode_wide().chain(std::iter::once(0)).collect();
            let fmt = RegisterClipboardFormatW(name_w.as_ptr());
            if fmt != 0 {
                let h = GlobalAlloc(GMEM_MOVEABLE, 4);
                if !h.is_null() {
                    let p = GlobalLock(h) as *mut u32;
                    if !p.is_null() {
                        *p = 0;
                        GlobalUnlock(h);
                        SetClipboardData(fmt, h as HANDLE);
                    }
                }
            }
        }

        CloseClipboard();
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn send_paste_shortcut(shortcut: PasteShortcut) -> Result<()> {
    use std::process::Command;

    if is_wayland_session() {
        if has_cmd("wtype") {
            let args: &[&str] = match shortcut {
                PasteShortcut::CtrlShiftV => &["-M", "ctrl", "-M", "shift", "-k", "v", "-m", "shift", "-m", "ctrl"],
                PasteShortcut::ShiftInsert => &["-M", "shift", "-k", "Insert", "-m", "shift"],
                _ => &["-M", "ctrl", "-k", "v", "-m", "ctrl"],
            };
            let status = Command::new("wtype").args(args).status()?;
            if status.success() {
                return Ok(());
            }
        }
        return Err(OsError::Paste(
            "Wayland paste requires `wtype` + `wl-clipboard` (transcript copied to clipboard)".to_string(),
        ));
    }

    // X11 via xdotool
    if has_cmd("xdotool") {
        let key = match shortcut {
            PasteShortcut::CtrlShiftV => "ctrl+shift+v",
            PasteShortcut::ShiftInsert => "shift+Insert",
            _ => "ctrl+v",
        };
        let status = Command::new("xdotool")
            .args(["key", "--clearmodifiers", key])
            .status()?;
        if status.success() {
            return Ok(());
        }
    }

    Err(OsError::Paste(
        "X11 paste requires `xdotool` (transcript copied to clipboard)".to_string(),
    ))
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
fn send_paste_shortcut(_shortcut: PasteShortcut) -> Result<()> {
    Err(OsError::Paste("unsupported platform".into()))
}

#[cfg(target_os = "linux")]
pub fn is_wayland_session() -> bool {
    std::env::var_os("WAYLAND_DISPLAY").is_some()
        || std::env::var("XDG_SESSION_TYPE")
            .map(|v| v.eq_ignore_ascii_case("wayland"))
            .unwrap_or(false)
}

#[cfg(target_os = "linux")]
pub fn has_cmd(bin: &str) -> bool {
    std::process::Command::new("sh")
        .args(["-c", &format!("command -v {bin} >/dev/null 2>&1")])
        .status()
        .is_ok_and(|s| s.success())
}
