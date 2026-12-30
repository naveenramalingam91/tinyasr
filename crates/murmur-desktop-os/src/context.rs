//! Active foreground window & application context inspection across macOS, Windows, and Linux.
//!
//! Used to:
//! 1. Feed window title & app name into `tinyasr::Session::set_context` (`ContextGraph`)
//! 2. Infer `AppTone` (General / Chat / Email / Code / Terminal)
//! 3. Select the exact paste shortcut (e.g., `Ctrl+Shift+V` for Linux/Windows terminals, `Shift+Insert` for Emacs)

use murmur_engine::DictationContext;
use murmur_postprocess::AppTone;
use serde::{Deserialize, Serialize};

/// Preferred paste keystroke strategy for the currently focused application.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PasteShortcut {
    /// macOS `Cmd+V`
    CmdV,
    /// Windows / Linux standard `Ctrl+V`
    CtrlV,
    /// Linux / Windows terminals (`Ctrl+Shift+V`)
    CtrlShiftV,
    /// Emacs on Linux (`Shift+Insert`, because `Ctrl+V` scrolls)
    ShiftInsert,
}

/// Snapshot of the user's currently focused desktop window right before dictation starts.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveWindowInfo {
    pub app_id: Option<String>,
    pub window_title: Option<String>,
    pub is_terminal: bool,
    pub is_emacs: bool,
}

impl ActiveWindowInfo {
    pub fn into_dictation_context(self) -> DictationContext {
        let inferred = AppTone::infer_from_app(self.app_id.as_deref(), self.window_title.as_deref());
        DictationContext {
            app_id: self.app_id,
            window_title: self.window_title,
            surrounding_text: None,
            selected_text: None,
            tone_override: Some(inferred),
            extra_bias_phrases: Vec::new(),
            language_override: None,
            raw_mode: false,
        }
    }

    pub fn recommended_paste_shortcut(&self) -> PasteShortcut {
        #[cfg(target_os = "macos")]
        {
            PasteShortcut::CmdV
        }
        #[cfg(target_os = "windows")]
        {
            if self.is_terminal {
                PasteShortcut::CtrlShiftV
            } else {
                PasteShortcut::CtrlV
            }
        }
        #[cfg(target_os = "linux")]
        {
            if self.is_emacs {
                PasteShortcut::ShiftInsert
            } else if self.is_terminal {
                PasteShortcut::CtrlShiftV
            } else {
                PasteShortcut::CtrlV
            }
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        {
            PasteShortcut::CtrlV
        }
    }
}

pub fn classify_window(app_id: Option<String>, window_title: Option<String>) -> ActiveWindowInfo {
    let hay = format!(
        "{} {}",
        app_id.as_deref().unwrap_or_default().to_lowercase(),
        window_title.as_deref().unwrap_or_default().to_lowercase()
    );
    const TERMINALS: &[&str] = &[
        "gnome-terminal",
        "org.gnome.terminal",
        "konsole",
        "alacritty",
        "kitty",
        "wezterm",
        "ghostty",
        "foot",
        "tilix",
        "terminator",
        "xfce4-terminal",
        "urxvt",
        "xterm",
        "windowsterminal",
        "wt.exe",
        "powershell",
        "cmd.exe",
        "warp",
        "hyper",
        "iterm",
        "apple.terminal",
    ];
    let is_emacs = hay.contains("emacs");
    let is_terminal = !is_emacs && TERMINALS.iter().any(|t| hay.contains(t));
    ActiveWindowInfo {
        app_id,
        window_title,
        is_terminal,
        is_emacs,
    }
}

/// Capture the foreground application ID and window title on the current platform.
pub fn capture_active_window() -> ActiveWindowInfo {
    #[cfg(target_os = "macos")]
    {
        capture_macos()
    }
    #[cfg(target_os = "windows")]
    {
        capture_windows()
    }
    #[cfg(target_os = "linux")]
    {
        capture_linux()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        ActiveWindowInfo::default()
    }
}

#[cfg(target_os = "macos")]
fn capture_macos() -> ActiveWindowInfo {
    use std::process::Command;
    // Fast AppleScript query via System Events (requires Accessibility permission for window title).
    let script = r#"
        tell application "System Events"
            set frontApp to first application process whose frontmost is true
            set appBundle to bundle identifier of frontApp
            set winTitle to ""
            try
                set winTitle to name of front window of frontApp
            end try
            return appBundle & "|||" & winTitle
        end tell
    "#;
    let Ok(out) = Command::new("osascript").arg("-e").arg(script).output() else {
        return ActiveWindowInfo::default();
    };
    if !out.status.success() {
        return ActiveWindowInfo::default();
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let mut parts = text.splitn(2, "|||");
    let app_id = parts.next().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    let title = parts.next().map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
    classify_window(app_id, title)
}

#[cfg(target_os = "windows")]
fn capture_windows() -> ActiveWindowInfo {
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, QueryFullProcessImageNameW,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId,
    };

    unsafe {
        let hwnd = GetForegroundWindow();
        if hwnd.is_null() {
            return ActiveWindowInfo::default();
        }
        let len = GetWindowTextLengthW(hwnd);
        let window_title = if len > 0 {
            let mut buf = vec![0u16; (len + 1) as usize];
            let written = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if written > 0 {
                Some(OsString::from_wide(&buf[..written as usize]).to_string_lossy().into_owned())
            } else {
                None
            }
        } else {
            None
        };

        let mut pid: u32 = 0;
        GetWindowThreadProcessId(hwnd, &mut pid);
        let app_id = if pid != 0 {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if !handle.is_null() {
                let mut buf = vec![0u16; 512];
                let mut size = buf.len() as u32;
                let ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut size);
                CloseHandle(handle);
                if ok != 0 && size > 0 {
                    let full = OsString::from_wide(&buf[..size as usize]).to_string_lossy().into_owned();
                    std::path::Path::new(&full)
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .or(Some(full))
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        classify_window(app_id, window_title)
    }
}

#[cfg(target_os = "linux")]
fn capture_linux() -> ActiveWindowInfo {
    use std::process::Command;

    // 1. Hyprland (Wayland)
    if std::env::var_os("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        if let Ok(out) = Command::new("hyprctl").args(["activewindow", "-j"]).output() {
            if out.status.success() {
                if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&out.stdout) {
                    let cls = v.get("class").and_then(|x| x.as_str()).map(String::from);
                    let title = v.get("title").and_then(|x| x.as_str()).map(String::from);
                    if cls.is_some() || title.is_some() {
                        return classify_window(cls, title);
                    }
                }
            }
        }
    }

    // 2. X11 / XWayland fallback via xdotool
    if std::env::var_os("DISPLAY").is_some() {
        let title = Command::new("xdotool")
            .args(["getactivewindow", "getwindowname"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty());
        let cls = Command::new("xdotool")
            .args(["getactivewindow", "getwindowclassname"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty());
        if cls.is_some() || title.is_some() {
            return classify_window(cls, title);
        }
    }

    ActiveWindowInfo::default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_terminals_and_emacs_correctly() {
        let term = classify_window(Some("Alacritty".into()), Some("zsh".into()));
        assert!(term.is_terminal);
        assert!(!term.is_emacs);

        let emacs = classify_window(Some("emacs".into()), Some("notes.org - GNU Emacs".into()));
        assert!(emacs.is_emacs);
        assert!(!emacs.is_terminal);

        let browser = classify_window(Some("google-chrome".into()), Some("Gmail - Inbox".into()));
        assert!(!browser.is_terminal);
        assert!(!browser.is_emacs);
        let ctx = browser.into_dictation_context();
        assert_eq!(ctx.tone_override, Some(AppTone::Email));
    }
}
