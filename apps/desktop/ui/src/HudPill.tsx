import { useEffect, useState } from "react";
import {
  api,
  type AudioLevelEvent,
  type DictationStatusPayload,
  type LanguageSwitchedEvent,
  type PartialEvent,
} from "./api";

const BAR_WEIGHTS = [0.42, 0.72, 1.0, 0.85, 0.62, 0.92, 0.78, 0.5, 0.36];

export function HudPill() {
  const [status, setStatus] = useState<"idle" | "listening" | "finalizing">("listening");
  const [lang, setLang] = useState<string>("auto");
  const [level, setLevel] = useState<number>(0.12);
  const [preview, setPreview] = useState<string>("Listening…");

  useEffect(() => {
    document.body.classList.add("hud-body");
    const unsubs: (() => void)[] = [];

    api.subscribe<DictationStatusPayload>("murmur://state", (p) => {
      setStatus(p.state);
      if (p.language) setLang(p.language);
      if (p.state === "listening") setPreview("Listening…");
      if (p.state === "finalizing") setPreview("Polishing transcript…");
    }).then((fn) => unsubs.push(fn));

    api.subscribe<AudioLevelEvent>("murmur://audio-level", (ev) => {
      setLevel(ev.normalized);
    }).then((fn) => unsubs.push(fn));

    api.subscribe<PartialEvent>("murmur://partial", (ev) => {
      const joined = [ev.committed, ev.open, ev.tail].filter(Boolean).join(" ").trim();
      if (joined) setPreview(joined);
    }).then((fn) => unsubs.push(fn));

    api.subscribe<LanguageSwitchedEvent>("murmur://language-switched", (ev) => {
      setLang(ev.to);
    }).then((fn) => unsubs.push(fn));

    return () => {
      document.body.classList.remove("hud-body");
      unsubs.forEach((u) => u());
    };
  }, []);

  return (
    <main className="hud-frame">
      <div className="hud-pill" data-tauri-drag-region>
        <div className="hud-bars" aria-hidden="true">
          {BAR_WEIGHTS.map((w, idx) => {
            const h =
              status === "finalizing"
                ? 5 + ((idx % 3) + 1) * 3
                : Math.max(4, Math.min(22, Math.round(4 + level * 20 * w)));
            return <span key={idx} style={{ height: `${h}px` }} />;
          })}
        </div>

        <div className="hud-text-wrap" data-tauri-drag-region>
          <div className="hud-status">
            <span>{status === "finalizing" ? "Finishing" : "Murmur"}</span>
            <span className="hud-lang">{lang.toUpperCase()}</span>
          </div>
          <div className="hud-preview" title={preview}>
            {preview}
          </div>
        </div>

        <div className="hud-actions">
          <button
            id="hud-stop"
            className="hud-btn hud-btn-stop"
            title="Stop & Paste"
            onClick={() => api.stopDictation()}
          >
            ✓
          </button>
          <button
            id="hud-cancel"
            className="hud-btn hud-btn-cancel"
            title="Cancel"
            onClick={() => api.cancelDictation()}
          >
            ×
          </button>
        </div>
      </div>
    </main>
  );
}
