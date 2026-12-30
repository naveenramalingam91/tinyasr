//! Cross-platform OS integration primitives for Murmur Desktop (macOS, Windows, Linux):
//! - Live microphone capture (`cpal`) with Bluetooth HFP detection
//! - Active foreground window & app context inspection (for `tinyasr` `ContextGraph` & tone)
//! - Clipboard-preserving paste injection (terminal & Emacs aware)
//! - OS permissions diagnostics & deep-link settings helpers
//! - Local IPC control server (`murmur toggle|start|stop|cancel|status`) for Wayland/scripts/foot pedals

pub mod audio;
pub mod context;
pub mod ipc;
pub mod paste;
pub mod permissions;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum OsError {
    #[error("audio device error: {0}")]
    Audio(String),
    #[error("clipboard error: {0}")]
    Clipboard(String),
    #[error("paste injection failed: {0}")]
    Paste(String),
    #[error("ipc error: {0}")]
    Ipc(String),
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, OsError>;
