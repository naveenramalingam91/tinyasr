//! Cross-platform microphone enumeration and live streaming capture via `cpal`.
//!
//! `cpal::Stream` is `!Send` on several OS audio backends (CoreAudio / WASAPI / ALSA).
//! [`MicCapture`] hosts the `cpal::Stream` on a dedicated lightweight OS thread so
//! `MicCapture` itself is cleanly `Send + Sync` with zero `unsafe` code, and streams
//! are always created and dropped on the same OS thread.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use cpal::SampleFormat;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use serde::{Deserialize, Serialize};

use crate::{OsError, Result};

/// Metadata describing an audio input device on the host machine.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioInputDevice {
    pub id: String,
    pub name: String,
    pub is_default: bool,
    /// Heuristic flag for Bluetooth headsets (e.g. AirPods) whose HFP mic profile degrades quality.
    pub is_bluetooth: bool,
    pub sample_rate: u32,
    pub channels: u16,
}

/// Enumerate available microphone input devices.
pub fn list_input_devices() -> Vec<AudioInputDevice> {
    let host = cpal::default_host();
    let default_name = host.default_input_device().and_then(|d| d.name().ok());

    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for dev in devices {
        let Ok(name) = dev.name() else {
            continue;
        };
        let Ok(cfg) = dev.default_input_config() else {
            continue;
        };
        let is_default = default_name.as_deref() == Some(name.as_str());
        out.push(AudioInputDevice {
            id: name.clone(),
            is_bluetooth: looks_like_bluetooth(&name),
            name,
            is_default,
            sample_rate: cfg.sample_rate().0,
            channels: cfg.channels(),
        });
    }
    // Put default device first for immediate clarity in Settings.
    out.sort_by(|a, b| b.is_default.cmp(&a.is_default).then_with(|| a.name.cmp(&b.name)));
    out
}

fn looks_like_bluetooth(name: &str) -> bool {
    let l = name.to_lowercase();
    ["airpods", "bluetooth", "hands-free", "hfp", "buds", "wf-1000", "wh-1000", "bose qc"]
        .iter()
        .any(|k| l.contains(k))
}

struct MicThreadHandle {
    stop_tx: Option<Sender<()>>,
    join: Option<JoinHandle<()>>,
}

/// Thread-safe handle (`Send + Sync`) to an active live microphone capture stream.
pub struct MicCapture {
    active: Arc<AtomicBool>,
    worker: Mutex<MicThreadHandle>,
    pub device_name: String,
    pub sample_rate: u32,
    pub channels: usize,
}

impl MicCapture {
    /// Open and start streaming from `device_id` (or the OS default microphone if `None`),
    /// forwarding interleaved `f32` audio buffers into `on_samples`.
    pub fn start<F>(device_id: Option<&str>, on_samples: F) -> Result<Self>
    where
        F: Fn(&[f32]) + Send + Sync + 'static,
    {
        let target_id = device_id
            .filter(|s| !s.trim().is_empty() && *s != "default")
            .map(|s| s.to_string());
        let active = Arc::new(AtomicBool::new(true));
        let active_c = Arc::clone(&active);
        let cb = Arc::new(on_samples);

        let (init_tx, init_rx) = mpsc::sync_channel::<Result<(String, u32, usize)>>(1);
        let (stop_tx, stop_rx) = mpsc::channel::<()>();

        let join = thread::Builder::new()
            .name("murmur-mic".into())
            .spawn(move || {
                let setup = open_stream_on_thread(target_id.as_deref(), active_c, cb);
                match setup {
                    Ok((stream, name, sr, ch)) => {
                        let _ = init_tx.send(Ok((name, sr, ch)));
                        // Keep stream alive on this exact OS thread until signaled to stop.
                        let _ = stop_rx.recv();
                        drop(stream);
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                    }
                }
            })?;

        let (device_name, sample_rate, channels) = init_rx
            .recv()
            .map_err(|_| OsError::Audio("microphone thread terminated during startup".into()))??;

        Ok(Self {
            active,
            worker: Mutex::new(MicThreadHandle {
                stop_tx: Some(stop_tx),
                join: Some(join),
            }),
            device_name,
            sample_rate,
            channels,
        })
    }

    pub fn stop(&self) {
        self.active.store(false, Ordering::Relaxed);
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(tx) = guard.stop_tx.take() {
                let _ = tx.send(());
            }
            if let Some(join) = guard.join.take() {
                let _ = join.join();
            }
        }
    }
}

impl Drop for MicCapture {
    fn drop(&mut self) {
        self.stop();
    }
}

fn open_stream_on_thread(
    device_id: Option<&str>,
    active: Arc<AtomicBool>,
    cb: Arc<dyn Fn(&[f32]) + Send + Sync>,
) -> Result<(cpal::Stream, String, u32, usize)> {
    let host = cpal::default_host();
    let device = match device_id {
        Some(target) => host
            .input_devices()
            .map_err(|e| OsError::Audio(e.to_string()))?
            .find(|d| d.name().ok().as_deref() == Some(target))
            .or_else(|| host.default_input_device()),
        None => host.default_input_device(),
    }
    .ok_or_else(|| OsError::Audio("no microphone input device detected".to_string()))?;

    let device_name = device.name().unwrap_or_else(|_| "Default Microphone".to_string());
    let supported = device
        .default_input_config()
        .map_err(|e| OsError::Audio(format!("default input config failed: {e}")))?;

    let sample_rate = supported.sample_rate().0;
    let channels = supported.channels() as usize;
    let sample_format = supported.sample_format();
    let stream_config: cpal::StreamConfig = supported.into();

    let err_fn = |err| {
        eprintln!("murmur-desktop-os mic stream error: {err}");
    };

    let stream = match sample_format {
        SampleFormat::F32 => {
            let active_c = Arc::clone(&active);
            let cb_c = Arc::clone(&cb);
            device.build_input_stream(
                &stream_config,
                move |data: &[f32], _| {
                    if active_c.load(Ordering::Relaxed) {
                        cb_c(data);
                    }
                },
                err_fn,
                None,
            )
        }
        SampleFormat::I16 => {
            let active_c = Arc::clone(&active);
            let cb_c = Arc::clone(&cb);
            device.build_input_stream(
                &stream_config,
                move |data: &[i16], _| {
                    if active_c.load(Ordering::Relaxed) {
                        let converted: Vec<f32> = data
                            .iter()
                            .map(|&s| (s as f32 / 32768.0).clamp(-1.0, 1.0))
                            .collect();
                        cb_c(&converted);
                    }
                },
                err_fn,
                None,
            )
        }
        SampleFormat::U16 => {
            let active_c = Arc::clone(&active);
            let cb_c = Arc::clone(&cb);
            device.build_input_stream(
                &stream_config,
                move |data: &[u16], _| {
                    if active_c.load(Ordering::Relaxed) {
                        let converted: Vec<f32> = data
                            .iter()
                            .map(|&s| ((s as f32 - 32768.0) / 32768.0).clamp(-1.0, 1.0))
                            .collect();
                        cb_c(&converted);
                    }
                },
                err_fn,
                None,
            )
        }
        other => {
            return Err(OsError::Audio(format!(
                "unsupported microphone sample format: {other:?}"
            )));
        }
    }
    .map_err(|e| OsError::Audio(format!("failed to open mic stream: {e}")))?;

    stream
        .play()
        .map_err(|e| OsError::Audio(format!("failed to start mic stream: {e}")))?;

    Ok((stream, device_name, sample_rate, channels))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn mic_capture_is_send_and_sync() {
        assert_send_sync::<MicCapture>();
    }

    #[test]
    fn bluetooth_heuristic_identifies_common_headsets() {
        assert!(looks_like_bluetooth("Naveen's AirPods Pro"));
        assert!(looks_like_bluetooth("WH-1000XM5 Hands-Free AG Audio"));
        assert!(!looks_like_bluetooth("MacBook Pro Microphone"));
        assert!(!looks_like_bluetooth("Shure MV7 USB"));
    }
}
