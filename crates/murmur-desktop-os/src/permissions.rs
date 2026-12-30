//! Platform permission & runtime readiness diagnostics + OS Settings deep links.

use serde::{Deserialize, Serialize};

use crate::audio::list_input_devices;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckState {
    Ready,
    NeedsAttention,
    Optional,
    NotApplicable,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionItem {
    pub id: String,
    pub label: String,
    pub state: CheckState,
    pub detail: String,
    pub can_open_settings: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlatformReadiness {
    pub os: String,
    pub arch: String,
    pub session_type: String,
    pub microphone_count: usize,
    pub items: Vec<PermissionItem>,
}

pub fn check_platform_readiness() -> PlatformReadiness {
    let mics = list_input_devices();
    let mut items = Vec::new();

    items.push(PermissionItem {
        id: "microphone".into(),
        label: "Microphone Input".into(),
        state: if mics.is_empty() {
            CheckState::NeedsAttention
        } else {
            CheckState::Ready
        },
        detail: if mics.is_empty() {
            "No microphone input detected. Connect a microphone and check OS privacy settings.".into()
        } else {
            format!("{} microphone(s) available.", mics.len())
        },
        can_open_settings: cfg!(any(target_os = "macos", target_os = "windows")),
    });

    #[cfg(target_os = "macos")]
    {
        items.push(PermissionItem {
            id: "accessibility".into(),
            label: "Accessibility (Auto-Paste & Context)".into(),
            state: CheckState::Optional,
            detail: "Required on macOS to paste transcripts into other apps and read window titles.".into(),
            can_open_settings: true,
        });
        items.push(PermissionItem {
            id: "input_monitoring".into(),
            label: "Input Monitoring (Global Hold-to-Talk)".into(),
            state: CheckState::Optional,
            detail: "Required for modifier-only Push-to-Talk keys such as Fn / Globe.".into(),
            can_open_settings: true,
        });
    }

    #[cfg(target_os = "windows")]
    {
        items.push(PermissionItem {
            id: "win_mic_privacy".into(),
            label: "Windows Desktop Microphone Access".into(),
            state: CheckState::Ready,
            detail: "Ensure 'Let desktop apps access your microphone' is enabled in Windows Privacy settings.".into(),
            can_open_settings: true,
        });
    }

    #[cfg(target_os = "linux")]
    {
        let wayland = crate::paste::is_wayland_session();
        if wayland {
            let has_wtype = crate::paste::has_cmd("wtype");
            let has_wl = crate::paste::has_cmd("wl-copy");
            items.push(PermissionItem {
                id: "wayland_paste".into(),
                label: "Wayland Paste Helpers (wtype + wl-clipboard)".into(),
                state: if has_wtype && has_wl {
                    CheckState::Ready
                } else {
                    CheckState::NeedsAttention
                },
                detail: if has_wtype && has_wl {
                    "wtype and wl-copy detected for direct Wayland pasting.".into()
                } else {
                    "Install `wtype` and `wl-clipboard` for automatic pasting on Wayland (otherwise transcripts copy to clipboard).".into()
                },
                can_open_settings: false,
            });
        } else {
            let has_xdotool = crate::paste::has_cmd("xdotool");
            items.push(PermissionItem {
                id: "x11_paste".into(),
                label: "X11 Paste Helper (xdotool)".into(),
                state: if has_xdotool {
                    CheckState::Ready
                } else {
                    CheckState::NeedsAttention
                },
                detail: if has_xdotool {
                    "xdotool detected for automatic pasting on X11.".into()
                } else {
                    "Install `xdotool` for automatic pasting on X11 (otherwise transcripts copy to clipboard).".into()
                },
                can_open_settings: false,
            });
        }
    }

    let session_type = {
        #[cfg(target_os = "linux")]
        {
            if crate::paste::is_wayland_session() {
                "wayland".to_string()
            } else if std::env::var_os("DISPLAY").is_some() {
                "x11".to_string()
            } else {
                "headless".to_string()
            }
        }
        #[cfg(target_os = "macos")]
        {
            "aqua".to_string()
        }
        #[cfg(target_os = "windows")]
        {
            "win32".to_string()
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
        {
            "unknown".to_string()
        }
    };

    PlatformReadiness {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        session_type,
        microphone_count: mics.len(),
        items,
    }
}

/// Open the corresponding OS privacy / settings pane when supported.
pub fn open_permission_settings(permission_id: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        let uri = match permission_id {
            "microphone" => "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone",
            "accessibility" => "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
            "input_monitoring" => "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
            _ => "x-apple.systempreferences:com.apple.preference.security",
        };
        std::process::Command::new("open").arg(uri).status().is_ok()
    }
    #[cfg(target_os = "windows")]
    {
        let uri = match permission_id {
            "microphone" | "win_mic_privacy" => "ms-settings:privacy-microphone",
            _ => "ms-settings:privacy",
        };
        std::process::Command::new("cmd").args(["/C", "start", "", uri]).status().is_ok()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = permission_id;
        false
    }
}
