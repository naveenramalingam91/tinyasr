//! Local IPC control plane enabling `murmur toggle|start|stop|cancel|status`
//! to control a running Murmur Desktop instance (essential for Wayland compositors,
//! foot pedals, Stream Deck, Logitech Options+, and custom shell bindings).

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};

use serde::{Deserialize, Serialize};

use crate::{OsError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlCommand {
    Toggle,
    Start,
    Stop,
    Cancel,
    Status,
    ShowMain,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControlResponse {
    pub ok: bool,
    pub state: String,
    pub message: String,
}

/// Default local socket path on Unix or port file on Windows.
pub fn default_ipc_endpoint() -> PathBuf {
    #[cfg(unix)]
    {
        if let Ok(runtime) = std::env::var("XDG_RUNTIME_DIR") {
            if !runtime.is_empty() {
                return PathBuf::from(runtime).join("murmur.sock");
            }
        }
        let user = std::env::var("USER").unwrap_or_else(|_| "user".into());
        std::env::temp_dir().join(format!("murmur-{user}.sock"))
    }
    #[cfg(windows)]
    {
        let base = std::env::var("LOCALAPPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir());
        base.join("Murmur").join("ipc-port.txt")
    }
}

/// Running local IPC listener handle.
pub struct ControlServer {
    stop: Arc<AtomicBool>,
    endpoint: PathBuf,
    _thread: JoinHandle<()>,
}

impl ControlServer {
    pub fn start<F>(endpoint: PathBuf, handler: F) -> Result<Self>
    where
        F: Fn(ControlCommand) -> ControlResponse + Send + Sync + 'static,
    {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let endpoint_c = endpoint.clone();

        #[cfg(unix)]
        let thread = {
            use std::os::unix::net::UnixListener;
            if endpoint.exists() {
                let _ = std::fs::remove_file(&endpoint);
            }
            if let Some(parent) = endpoint.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let listener = UnixListener::bind(&endpoint)?;
            listener.set_nonblocking(true)?;

            thread::Builder::new()
                .name("murmur-ipc".into())
                .spawn(move || {
                    while !stop_c.load(Ordering::Relaxed) {
                        match listener.accept() {
                            Ok((mut stream, _)) => {
                                let mut line = String::new();
                                let mut reader = BufReader::new(&stream);
                                if reader.read_line(&mut line).is_ok() {
                                    let resp = match serde_json::from_str::<ControlCommand>(line.trim()) {
                                        Ok(cmd) => handler(cmd),
                                        Err(e) => ControlResponse {
                                            ok: false,
                                            state: "error".into(),
                                            message: format!("invalid command: {e}"),
                                        },
                                    };
                                    if let Ok(mut json) = serde_json::to_string(&resp) {
                                        json.push('\n');
                                        let _ = stream.write_all(json.as_bytes());
                                    }
                                }
                            }
                            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                thread::sleep(std::time::Duration::from_millis(25));
                            }
                            Err(_) => break,
                        }
                    }
                    let _ = std::fs::remove_file(&endpoint_c);
                })?
        };

        #[cfg(windows)]
        let thread = {
            use std::net::TcpListener;
            let listener = TcpListener::bind("127.0.0.1:0")?;
            let port = listener.local_addr()?.port();
            if let Some(parent) = endpoint.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            std::fs::write(&endpoint, port.to_string())?;
            listener.set_nonblocking(true)?;

            thread::Builder::new()
                .name("murmur-ipc".into())
                .spawn(move || {
                    while !stop_c.load(Ordering::Relaxed) {
                        match listener.accept() {
                            Ok((mut stream, _)) => {
                                let mut line = String::new();
                                let mut reader = BufReader::new(&stream);
                                if reader.read_line(&mut line).is_ok() {
                                    let resp = match serde_json::from_str::<ControlCommand>(line.trim()) {
                                        Ok(cmd) => handler(cmd),
                                        Err(e) => ControlResponse {
                                            ok: false,
                                            state: "error".into(),
                                            message: format!("invalid command: {e}"),
                                        },
                                    };
                                    if let Ok(mut json) = serde_json::to_string(&resp) {
                                        json.push('\n');
                                        let _ = stream.write_all(json.as_bytes());
                                    }
                                }
                            }
                            Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                                thread::sleep(std::time::Duration::from_millis(25));
                            }
                            Err(_) => break,
                        }
                    }
                    let _ = std::fs::remove_file(&endpoint_c);
                })?
        };

        Ok(Self {
            stop,
            endpoint,
            _thread: thread,
        })
    }

    pub fn endpoint(&self) -> &PathBuf {
        &self.endpoint
    }
}

impl Drop for ControlServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// Send a control command to a running Murmur Desktop instance.
pub fn send_control_command(endpoint: &PathBuf, cmd: ControlCommand) -> Result<ControlResponse> {
    let mut payload = serde_json::to_string(&cmd).map_err(|e| OsError::Ipc(e.to_string()))?;
    payload.push('\n');

    #[cfg(unix)]
    {
        use std::os::unix::net::UnixStream;
        let mut stream = UnixStream::connect(endpoint)
            .map_err(|e| OsError::Ipc(format!("cannot reach Murmur desktop at {}: {e}", endpoint.display())))?;
        stream.write_all(payload.as_bytes())?;
        stream.flush()?;
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line)?;
        serde_json::from_str(line.trim()).map_err(|e| OsError::Ipc(e.to_string()))
    }

    #[cfg(windows)]
    {
        use std::net::TcpStream;
        let port_str = std::fs::read_to_string(endpoint)
            .map_err(|e| OsError::Ipc(format!("cannot read Murmur desktop IPC port: {e}")))?;
        let port: u16 = port_str
            .trim()
            .parse()
            .map_err(|e| OsError::Ipc(format!("invalid port: {e}")))?;
        let mut stream = TcpStream::connect(("127.0.0.1", port))?;
        stream.write_all(payload.as_bytes())?;
        stream.flush()?;
        let mut line = String::new();
        BufReader::new(stream).read_line(&mut line)?;
        serde_json::from_str(line.trim()).map_err(|e| OsError::Ipc(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipc_roundtrip_controls_server() {
        let sock = std::env::temp_dir().join(format!("murmur_ipc_test_{}.sock", std::process::id()));
        let server = ControlServer::start(sock.clone(), |cmd| ControlResponse {
            ok: true,
            state: "listening".into(),
            message: format!("handled {cmd:?}"),
        })
        .unwrap();

        let resp = send_control_command(server.endpoint(), ControlCommand::Toggle).unwrap();
        assert!(resp.ok);
        assert_eq!(resp.state, "listening");
        assert!(resp.message.contains("Toggle"));
    }
}
