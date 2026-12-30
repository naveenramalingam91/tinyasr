# Murmur Desktop (macOS, Windows, Linux)

Offline, 75-language Wispr Flow-like voice dictation desktop app built with **Tauri v2** + **Rust** + [`tinyasr`](../../README.md).

## Architecture

- **`src-tauri/`** (`murmur-desktop`): Embeds `murmur-engine` and `murmur-desktop-os` directly in-process (zero network/IPC overhead for ASR), exposes the system tray, global shortcuts, a floating always-on-top HUD capsule (`#hud`), and a local IPC server (`murmur toggle`).
- **`ui/`** (`murmur-desktop-ui`): Lightweight Vite + React + TypeScript + Vanilla CSS studio covering live dictation, searchable history, all 37 `.tzf` language packs (75 languages), personal dictionary, voice snippets, and OS permissions.
- **`crates/murmur-desktop-os`**: Platform hooks for `cpal` live microphone capture, foreground app/window detection, clipboard-preserving paste injection, OS settings deep links, and local IPC.

## Development

```bash
# 1. Build the UI
cd apps/desktop/ui
npm install
npm run build

# 2. Run the desktop app (from repo root)
cargo run -p murmur-desktop

# Or run live dev mode with Tauri CLI
npx @tauri-apps/cli dev
```

## Platform Notes

### macOS (13+, Apple Silicon & Intel)
- Grant **Microphone** and **Accessibility** permissions (Settings → Privacy & Security) for global auto-paste and window-title context biasing.
- Default shortcut: `Alt+Space` (configurable in Settings).

### Windows (10/11, x64 & ARM64)
- Ensure **Microphone access** and **Let desktop apps access your microphone** are enabled in Windows Privacy Settings.
- Auto-paste uses `SendInput` (`Ctrl+V`, or `Ctrl+Shift+V` in detected terminals) and sets Windows clipboard-history exclusion formats so `Win+V` stays clean.

### Linux (Wayland & X11, x86_64 & ARM64)
- **Wayland pasting**: Install `wtype` and `wl-clipboard` (`sudo apt install wtype wl-clipboard`).
- **X11 pasting**: Install `xdotool` (`sudo apt install xdotool`).
- **Wayland / Hyprland / Sway / Foot Pedal Hotkeys**: Bind any desktop shortcut or foot pedal directly to:
  ```bash
  murmur toggle
  ```
  (Also supports `murmur start`, `murmur stop`, `murmur cancel`, and `murmur status`.)
