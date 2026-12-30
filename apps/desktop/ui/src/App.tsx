import { useEffect, useMemo, useState } from "react";
import {
  api,
  type AudioInputDevice,
  type AudioLevelEvent,
  type DesktopSettings,
  type DictationOutput,
  type DictationStatusPayload,
  type DictionaryEntry,
  type HistoryRecord,
  type LanguageSwitchedEvent,
  type ModelPackView,
  type ModelProgressEvent,
  type PartialEvent,
  type PlatformReadiness,
  type UsageStats,
  type VoiceSnippet,
} from "./api";

type Tab = "dictate" | "models" | "dictionary" | "snippets" | "settings";
type PackFilter = "all" | "installed" | "seeded" | "indic" | "european" | "asian" | "rtl";

const INDIC_PACKS = new Set(["hi-mr-ur", "ta-te-kn-ml", "gu-bn-pa-si-or-as", "bn"]);
const ASIAN_PACKS = new Set(["zh", "yue", "ja", "ko", "vi", "th-lo", "id-ms", "my", "en-km", "mn"]);
const RTL_PACKS = new Set(["ar", "fa", "he", "ku", "hi-mr-ur"]);
const WAVE_WEIGHTS = [0.45, 0.78, 1.0, 0.88, 0.65, 0.94, 0.72, 0.48];

function formatBytes(b: number): string {
  return `${(b / (1024 * 1024)).toFixed(1)} MB`;
}

function formatTimeAgo(ms: number): string {
  const sec = Math.max(0, Math.floor((Date.now() - ms) / 1000));
  if (sec < 60) return "just now";
  if (sec < 3600) return `${Math.floor(sec / 60)}m ago`;
  if (sec < 86400) return `${Math.floor(sec / 3600)}h ago`;
  return new Date(ms).toLocaleDateString();
}

export function App() {
  const [tab, setTab] = useState<Tab>("dictate");
  const [status, setStatus] = useState<DictationStatusPayload>({ state: "idle" });
  const [activeLang, setActiveLang] = useState<string>("auto");
  const [level, setLevel] = useState<number>(0);
  const [partial, setPartial] = useState<PartialEvent>({ committed: "", open: "", tail: "" });
  const [lastOutput, setLastOutput] = useState<DictationOutput | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const [settings, setSettings] = useState<DesktopSettings | null>(null);
  const [models, setModels] = useState<ModelPackView[]>([]);
  const [packProgress, setPackProgress] = useState<Record<string, ModelProgressEvent>>({});
  const [modelQuery, setModelQuery] = useState("");
  const [packFilter, setPackFilter] = useState<PackFilter>("all");

  const [history, setHistory] = useState<HistoryRecord[]>([]);
  const [historyQuery, setHistoryQuery] = useState("");
  const [stats, setStats] = useState<UsageStats | null>(null);

  const [dictionary, setDictionary] = useState<DictionaryEntry[]>([]);
  const [dictCanonical, setDictCanonical] = useState("");
  const [dictAliases, setDictAliases] = useState("");

  const [snippets, setSnippets] = useState<VoiceSnippet[]>([]);
  const [snipTrigger, setSnipTrigger] = useState("");
  const [snipExpansion, setSnipExpansion] = useState("");
  const [snipExact, setSnipExact] = useState(false);

  const [mics, setMics] = useState<AudioInputDevice[]>([]);
  const [readiness, setReadiness] = useState<PlatformReadiness | null>(null);
  const [ipcEndpoint, setIpcEndpoint] = useState<string>("");

  async function refreshAll() {
    try {
      const [st, cfg, ms, hist, stStats, dict, snips, devices, perms, ep] = await Promise.all([
        api.getDictationState(),
        api.getSettings(),
        api.listModels(),
        api.listHistory(50, 0),
        api.getStats(),
        api.listDictionary(),
        api.listSnippets(),
        api.listMicrophones(),
        api.getPermissions(),
        api.getIpcEndpoint(),
      ]);
      setStatus(st);
      setSettings(cfg);
      setModels(ms);
      setHistory(hist);
      setStats(stStats);
      setDictionary(dict);
      setSnippets(snips);
      setMics(devices);
      setReadiness(perms);
      setIpcEndpoint(ep);
    } catch (e) {
      setErrorMsg(String(e));
    }
  }

  useEffect(() => {
    refreshAll();
    const unsubs: (() => void)[] = [];

    api.subscribe<DictationStatusPayload>("murmur://state", (p) => {
      setStatus(p);
      if (p.language) setActiveLang(p.language);
      if (p.state === "listening") {
        setErrorMsg(null);
        setPartial({ committed: "", open: "", tail: "" });
      }
    }).then((fn) => unsubs.push(fn));

    api.subscribe<AudioLevelEvent>("murmur://audio-level", (ev) => {
      setLevel(ev.normalized);
    }).then((fn) => unsubs.push(fn));

    api.subscribe<PartialEvent>("murmur://partial", (ev) => {
      setPartial(ev);
    }).then((fn) => unsubs.push(fn));

    api.subscribe<LanguageSwitchedEvent>("murmur://language-switched", (ev) => {
      setActiveLang(ev.to);
    }).then((fn) => unsubs.push(fn));

    api.subscribe<DictationOutput>("murmur://completed", (out) => {
      setLastOutput(out);
      setActiveLang(out.language);
      setPartial({ committed: out.clean_text, open: "", tail: "" });
      setLevel(0);
      Promise.all([api.listHistory(50, 0), api.getStats()]).then(([h, s]) => {
        setHistory(h);
        setStats(s);
      });
    }).then((fn) => unsubs.push(fn));

    api.subscribe<ModelProgressEvent>("murmur://model-progress", (ev) => {
      setPackProgress((prev) => ({ ...prev, [ev.packId]: ev }));
    }).then((fn) => unsubs.push(fn));

    api.subscribe<{ message: string }>("murmur://error", (ev) => {
      setErrorMsg(ev.message);
    }).then((fn) => unsubs.push(fn));

    return () => {
      unsubs.forEach((u) => u());
    };
  }, []);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", settings?.theme ?? "system");
  }, [settings?.theme]);

  useEffect(() => {
    const q = historyQuery.trim();
    const timer = setTimeout(() => {
      (q ? api.searchHistory(q, 50) : api.listHistory(50, 0)).then(setHistory).catch(() => {});
    }, 140);
    return () => clearTimeout(timer);
  }, [historyQuery]);

  async function patchSettings(patch: Partial<DesktopSettings>) {
    if (!settings) return;
    const next = { ...settings, ...patch };
    setSettings(next);
    try {
      const saved = await api.updateSettings(next);
      setSettings(saved);
    } catch (e) {
      setErrorMsg(String(e));
    }
  }

  async function handleToggleStudioRecord() {
    setErrorMsg(null);
    try {
      if (status.state === "listening") {
        await api.stopDictation();
      } else {
        await api.startDictation(true);
      }
    } catch (e) {
      setErrorMsg(String(e));
    }
  }

  async function handlePreparePack(packId: string) {
    setErrorMsg(null);
    try {
      await api.prepareModel(packId);
      setPackProgress((prev) => {
        const copy = { ...prev };
        delete copy[packId];
        return copy;
      });
      setModels(await api.listModels());
    } catch (e) {
      setErrorMsg(String(e));
    }
  }

  async function handleDeletePack(packId: string) {
    await api.deleteModel(packId);
    setModels(await api.listModels());
  }

  async function handleAddDictionary(e: React.FormEvent) {
    e.preventDefault();
    const canonical = dictCanonical.trim();
    if (!canonical) return;
    const aliases = dictAliases
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    await api.upsertDictionary({ canonical, aliases, language: null, boost: 0 });
    setDictCanonical("");
    setDictAliases("");
    setDictionary(await api.listDictionary());
  }

  async function handleAddSnippet(e: React.FormEvent) {
    e.preventDefault();
    const trigger = snipTrigger.trim();
    const expansion = snipExpansion.trim();
    if (!trigger || !expansion) return;
    await api.upsertSnippet({
      trigger,
      expansion,
      match_mode: snipExact ? "exact_utterance" : "inline",
    });
    setSnipTrigger("");
    setSnipExpansion("");
    setSnipExact(false);
    setSnippets(await api.listSnippets());
  }

  async function handleCopy(text: string, key: string) {
    await api.copyText(text);
    setCopiedId(key);
    setTimeout(() => setCopiedId((cur) => (cur === key ? null : cur)), 1400);
  }

  const filteredModels = useMemo(() => {
    const q = modelQuery.trim().toLowerCase();
    return models.filter((m) => {
      if (packFilter === "installed" && m.status !== "installed") return false;
      if (packFilter === "seeded" && m.status !== "seeded_offline") return false;
      if (packFilter === "indic" && !INDIC_PACKS.has(m.id)) return false;
      if (packFilter === "asian" && !ASIAN_PACKS.has(m.id)) return false;
      if (packFilter === "rtl" && !RTL_PACKS.has(m.id)) return false;
      if (packFilter === "european" && (INDIC_PACKS.has(m.id) || ASIAN_PACKS.has(m.id) || RTL_PACKS.has(m.id))) {
        return false;
      }
      if (!q) return true;
      return (
        m.id.toLowerCase().includes(q) ||
        m.name.toLowerCase().includes(q) ||
        m.languages.some((l) => l.toLowerCase().includes(q)) ||
        m.languageLabels.some((l) => l.toLowerCase().includes(q))
      );
    });
  }, [models, modelQuery, packFilter]);

  const installedCount = models.filter((m) => m.status === "installed").length;
  const languageModeSummary =
    settings?.languageMode.mode === "fixed"
      ? settings.languageMode.language.toUpperCase()
      : "Auto (75 langs)";

  return (
    <div className="shell">
      <aside className="rail">
        <div>
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">
              <span />
              <span />
              <span />
              <span />
              <span />
            </div>
            <div className="brand-text">
              <span className="brand-name">Murmur</span>
              <span className="brand-sub">Offline Dictation</span>
            </div>
          </div>

          <nav className="nav" aria-label="Primary navigation">
            <button
              id="nav-dictate"
              className={`nav-btn ${tab === "dictate" ? "active" : ""}`}
              onClick={() => setTab("dictate")}
            >
              <span>Dictate</span>
              <span className="nav-count">{history.length}</span>
            </button>
            <button
              id="nav-models"
              className={`nav-btn ${tab === "models" ? "active" : ""}`}
              onClick={() => setTab("models")}
            >
              <span>Languages</span>
              <span className="nav-count">{installedCount}/{models.length || 37}</span>
            </button>
            <button
              id="nav-dictionary"
              className={`nav-btn ${tab === "dictionary" ? "active" : ""}`}
              onClick={() => setTab("dictionary")}
            >
              <span>Dictionary</span>
              <span className="nav-count">{dictionary.length}</span>
            </button>
            <button
              id="nav-snippets"
              className={`nav-btn ${tab === "snippets" ? "active" : ""}`}
              onClick={() => setTab("snippets")}
            >
              <span>Snippets</span>
              <span className="nav-count">{snippets.length}</span>
            </button>
            <button
              id="nav-settings"
              className={`nav-btn ${tab === "settings" ? "active" : ""}`}
              onClick={() => setTab("settings")}
            >
              <span>Settings</span>
            </button>
          </nav>
        </div>

        <div className="rail-footer">
          <div className="shortcut-row">
            <span>Hotkey</span>
            <kbd className="kbd">{settings?.shortcut ?? "Alt+Space"}</kbd>
          </div>
          <div className="shortcut-row">
            <span>Language</span>
            <span className="nav-count">{languageModeSummary}</span>
          </div>
          <div className="status-line">
            <span className={`dot ${status.state === "listening" ? "live" : ""}`} />
            <span>
              {status.state === "listening"
                ? `Listening (${activeLang})`
                : status.state === "finalizing"
                  ? "Finishing…"
                  : "100% On-Device"}
            </span>
          </div>
        </div>
      </aside>

      <main className="content">
        <div className="page">
          {errorMsg && (
            <div className="banner-error" role="alert">
              <span>{errorMsg}</span>
              <button className="btn btn-sm btn-ghost" onClick={() => setErrorMsg(null)}>
                Dismiss
              </button>
            </div>
          )}

          {tab === "dictate" && (
            <>
              <header className="page-header">
                <div>
                  <h1>Dictate anywhere</h1>
                  <p>
                    Press <kbd className="kbd">{settings?.shortcut ?? "Alt+Space"}</kbd> in any app to speak and
                    paste, or test directly below.
                  </p>
                </div>
                {stats && stats.total_words > 0 && (
                  <div className="stats-strip">
                    <span>
                      <strong>{stats.total_words.toLocaleString()}</strong> words
                    </span>
                    <span>
                      <strong>{Math.round(stats.average_wpm)}</strong> WPM
                    </span>
                  </div>
                )}
              </header>

              <section className="panel studio-stage" aria-label="Live dictation pad">
                <div className="studio-controls">
                  <div className="studio-left">
                    <button
                      id="btn-record-toggle"
                      className={`btn ${status.state === "listening" ? "btn-record" : "btn-primary"}`}
                      onClick={handleToggleStudioRecord}
                      disabled={status.state === "finalizing"}
                    >
                      {status.state === "listening"
                        ? "Stop Dictation"
                        : status.state === "finalizing"
                          ? "Finishing…"
                          : "Start Dictation"}
                    </button>

                    {status.state === "listening" && (
                      <button
                        id="btn-record-cancel"
                        className="btn btn-ghost"
                        onClick={() => api.cancelDictation()}
                      >
                        Cancel
                      </button>
                    )}

                    <div className={`wave-bars ${status.state === "listening" ? "live" : ""}`} aria-hidden="true">
                      {WAVE_WEIGHTS.map((w, i) => (
                        <span
                          key={i}
                          style={{
                            height: `${
                              status.state === "listening"
                                ? Math.max(4, Math.min(22, Math.round(4 + level * 20 * w)))
                                : 4
                            }px`,
                          }}
                        />
                      ))}
                    </div>
                  </div>

                  <div className="studio-left">
                    <span className="lang-tag">{activeLang}</span>
                    {lastOutput && (
                      <span className="nav-count">
                        {lastOutput.asr_ms}ms · {lastOutput.rtf > 0 ? `${(1 / lastOutput.rtf).toFixed(0)}× RT` : "ready"}
                      </span>
                    )}
                    {(partial.committed || lastOutput?.clean_text) && (
                      <button
                        className="btn btn-sm"
                        onClick={() =>
                          handleCopy(partial.committed || lastOutput?.clean_text || "", "stage")
                        }
                      >
                        {copiedId === "stage" ? "Copied" : "Copy"}
                      </button>
                    )}
                  </div>
                </div>

                <div className="transcript-box">
                  {partial.committed || partial.open || partial.tail ? (
                    <>
                      <span>{partial.committed}</span>
                      {partial.open && (
                        <span className="transcript-open">
                          {partial.committed ? " " : ""}
                          {partial.open}
                        </span>
                      )}
                      {partial.tail && (
                        <span className="transcript-tail">
                          {partial.committed || partial.open ? " " : ""}
                          {partial.tail}
                        </span>
                      )}
                    </>
                  ) : (
                    <span className="transcript-placeholder">
                      Speak naturally in any of 75 languages. Murmur removes fillers, expands snippets, biases
                      your dictionary terms, and pastes cleanly at your cursor.
                    </span>
                  )}
                </div>
              </section>

              <div className="section-bar">
                <h2>Recent Dictations</h2>
                <div className="search-wrap">
                  <input
                    id="history-search"
                    className="input"
                    type="search"
                    placeholder="Search transcripts…"
                    value={historyQuery}
                    onChange={(e) => setHistoryQuery(e.target.value)}
                  />
                </div>
              </div>

              <section className="list" aria-label="Dictation history">
                {history.length === 0 ? (
                  <div className="panel panel-tight">
                    <span className="transcript-placeholder">
                      No dictations saved yet. Every local transcript appears here for quick re-copy.
                    </span>
                  </div>
                ) : (
                  history.map((item) => (
                    <article key={item.id} className="history-item">
                      <p className="history-text">{item.clean_text}</p>
                      <div className="history-meta">
                        <div className="history-tags">
                          <span>{item.language}</span>
                          <span>{(item.duration_ms / 1000).toFixed(1)}s</span>
                          <span>{item.word_count}w</span>
                          {item.app_id && <span>{item.app_id}</span>}
                          <span>{formatTimeAgo(item.created_at_ms)}</span>
                        </div>
                        <div className="history-actions">
                          <button
                            className="btn btn-sm btn-ghost"
                            onClick={() => handleCopy(item.clean_text, `h-${item.id}`)}
                          >
                            {copiedId === `h-${item.id}` ? "Copied" : "Copy"}
                          </button>
                          <button
                            className="btn btn-sm btn-ghost"
                            onClick={async () => {
                              await api.deleteHistory(item.id);
                              setHistory(await api.listHistory(50, 0));
                              setStats(await api.getStats());
                            }}
                          >
                            Delete
                          </button>
                        </div>
                      </div>
                    </article>
                  ))
                )}
              </section>
            </>
          )}

          {tab === "models" && (
            <>
              <header className="page-header">
                <div>
                  <h1>Languages & Offline Models</h1>
                  <p>
                    37 quantized INT4 Zipformer packs covering 75 languages (~30–38 MB each, ~40 MB RAM).
                  </p>
                </div>
                {settings && (
                  <select
                    id="lang-mode-select"
                    className="select"
                    style={{ maxWidth: 230 }}
                    value={
                      settings.languageMode.mode === "fixed"
                        ? settings.languageMode.language
                        : "auto"
                    }
                    onChange={(e) => {
                      const val = e.target.value;
                      patchSettings({
                        languageMode:
                          val === "auto"
                            ? { mode: "auto", candidates: [] }
                            : { mode: "fixed", language: val },
                      });
                    }}
                  >
                    <option value="auto">Auto-detect (tinylid)</option>
                    {models.flatMap((m) =>
                      m.languages.map((code, i) => (
                        <option key={`${m.id}-${code}`} value={code}>
                          {m.languageLabels[i] || code} ({code})
                        </option>
                      )),
                    )}
                  </select>
                )}
              </header>

              <div className="section-bar">
                <div className="filter-row">
                  {(
                    [
                      ["all", "All"],
                      ["installed", "Installed"],
                      ["seeded", "Local Seed"],
                      ["indic", "Indic"],
                      ["european", "European"],
                      ["asian", "East & SE Asia"],
                      ["rtl", "Arabic / RTL"],
                    ] as [PackFilter, string][]
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      className={`chip ${packFilter === id ? "active" : ""}`}
                      onClick={() => setPackFilter(id)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
                <div className="search-wrap">
                  <input
                    id="model-search"
                    className="input"
                    type="search"
                    placeholder="Search Tamil, Hindi, French…"
                    value={modelQuery}
                    onChange={(e) => setModelQuery(e.target.value)}
                  />
                </div>
              </div>

              <section className="list" aria-label="Language model packs">
                {filteredModels.map((m) => {
                  const prog = packProgress[m.id];
                  const pct =
                    prog && prog.bytesTotal > 0
                      ? Math.min(100, Math.round((prog.bytesDone / prog.bytesTotal) * 100))
                      : 0;
                  return (
                    <div key={m.id} className="pack-row">
                      <div className="pack-info">
                        <div className="pack-title-line">
                          <span className="pack-name">{m.name}</span>
                          <span className="badge badge-neutral">{m.format}</span>
                          <span className="badge badge-neutral">{formatBytes(m.gzBytes)}</span>
                          {m.status === "installed" && (
                            <span className="badge badge-ok">
                              {m.loadedInRam ? "Loaded in RAM" : "Installed"}
                            </span>
                          )}
                          {m.status === "seeded_offline" && (
                            <span className="badge badge-warn">Offline Ready</span>
                          )}
                        </div>
                        <span className="pack-langs">{m.languages.join(", ")}</span>
                      </div>

                      <div className="studio-left">
                        {prog ? (
                          <div style={{ display: "flex", flexDirection: "column", gap: 4, alignItems: "flex-end" }}>
                            <span className="nav-count">
                              {prog.stage} {pct}%
                            </span>
                            <div className="progress-bar">
                              <div className="progress-fill" style={{ width: `${pct}%` }} />
                            </div>
                          </div>
                        ) : m.status === "installed" ? (
                          <button className="btn btn-sm btn-ghost" onClick={() => handleDeletePack(m.id)}>
                            Remove
                          </button>
                        ) : (
                          <button className="btn btn-sm" onClick={() => handlePreparePack(m.id)}>
                            {m.status === "seeded_offline" ? "Unpack Offline" : "Download"}
                          </button>
                        )}
                      </div>
                    </div>
                  );
                })}
              </section>
            </>
          )}

          {tab === "dictionary" && (
            <>
              <header className="page-header">
                <div>
                  <h1>Personal Dictionary</h1>
                  <p>
                    Custom names, acronyms, and product terms boost `tinyasr` acoustic decoding via
                    ContextGraph and enforce exact casing.
                  </p>
                </div>
              </header>

              <form className="panel form-grid" onSubmit={handleAddDictionary}>
                <div className="field">
                  <label htmlFor="dict-canonical">Canonical spelling</label>
                  <input
                    id="dict-canonical"
                    className="input"
                    placeholder="e.g. tinyasr, PostgreSQL, Thirukkural"
                    value={dictCanonical}
                    onChange={(e) => setDictCanonical(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="dict-aliases">Spoken aliases (comma-separated, optional)</label>
                  <input
                    id="dict-aliases"
                    className="input"
                    placeholder="e.g. tiny asr, postgres"
                    value={dictAliases}
                    onChange={(e) => setDictAliases(e.target.value)}
                  />
                </div>
                <button id="dict-add" className="btn btn-primary" type="submit">
                  Add Word
                </button>
              </form>

              <section className="list">
                {dictionary.length === 0 ? (
                  <div className="panel panel-tight">
                    <span className="transcript-placeholder">
                      No custom words yet. Add names, technical terms, or jargon you dictate often.
                    </span>
                  </div>
                ) : (
                  dictionary.map((entry) => (
                    <div key={entry.canonical} className="pack-row">
                      <div className="pack-info">
                        <span className="pack-name">{entry.canonical}</span>
                        {entry.aliases.length > 0 && (
                          <span className="pack-langs">Aliases: {entry.aliases.join(", ")}</span>
                        )}
                      </div>
                      <button
                        className="btn btn-sm btn-ghost"
                        onClick={async () => {
                          await api.deleteDictionary(entry.canonical);
                          setDictionary(await api.listDictionary());
                        }}
                      >
                        Remove
                      </button>
                    </div>
                  ))
                )}
              </section>
            </>
          )}

          {tab === "snippets" && (
            <>
              <header className="page-header">
                <div>
                  <h1>Voice Snippets</h1>
                  <p>Expand short spoken triggers into links, email signatures, or recurring templates.</p>
                </div>
              </header>

              <form className="panel" onSubmit={handleAddSnippet} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div className="field">
                  <label htmlFor="snip-trigger">Spoken trigger phrase</label>
                  <input
                    id="snip-trigger"
                    className="input"
                    placeholder="e.g. my calendly, sign off"
                    value={snipTrigger}
                    onChange={(e) => setSnipTrigger(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="snip-expansion">Inserted text</label>
                  <textarea
                    id="snip-expansion"
                    className="textarea"
                    placeholder="e.g. https://cal.com/your-link"
                    value={snipExpansion}
                    onChange={(e) => setSnipExpansion(e.target.value)}
                  />
                </div>
                <div className="studio-controls">
                  <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
                    <input
                      type="checkbox"
                      checked={snipExact}
                      onChange={(e) => setSnipExact(e.target.checked)}
                    />
                    Match only when spoken as the entire utterance
                  </label>
                  <button id="snip-add" className="btn btn-primary" type="submit">
                    Save Snippet
                  </button>
                </div>
              </form>

              <section className="list">
                {snippets.length === 0 ? (
                  <div className="panel panel-tight">
                    <span className="transcript-placeholder">No snippets saved yet.</span>
                  </div>
                ) : (
                  snippets.map((s) => (
                    <div key={s.trigger} className="pack-row">
                      <div className="pack-info">
                        <div className="pack-title-line">
                          <span className="pack-name">“{s.trigger}”</span>
                          <span className="badge badge-neutral">
                            {s.match_mode === "exact_utterance" ? "Exact" : "Inline"}
                          </span>
                        </div>
                        <span className="pack-langs">{s.expansion}</span>
                      </div>
                      <button
                        className="btn btn-sm btn-ghost"
                        onClick={async () => {
                          await api.deleteSnippet(s.trigger);
                          setSnippets(await api.listSnippets());
                        }}
                      >
                        Remove
                      </button>
                    </div>
                  ))
                )}
              </section>
            </>
          )}

          {tab === "settings" && settings && (
            <>
              <header className="page-header">
                <div>
                  <h1>Settings & System Permissions</h1>
                  <p>
                    {readiness
                      ? `${readiness.os} (${readiness.arch}) · session: ${readiness.session_type}`
                      : "Configure microphone, shortcuts, and offline cleanup."}
                  </p>
                </div>
                <button className="btn btn-sm" onClick={refreshAll}>
                  Recheck System
                </button>
              </header>

              {readiness && readiness.items.length > 0 && (
                <section className="panel" aria-label="OS permissions">
                  {readiness.items.map((item) => (
                    <div key={item.id} className="setting-row">
                      <div>
                        <div className="pack-title-line">
                          <span className="setting-label">{item.label}</span>
                          <span
                            className={`badge ${
                              item.state === "ready"
                                ? "badge-ok"
                                : item.state === "needs_attention"
                                  ? "badge-warn"
                                  : "badge-neutral"
                            }`}
                          >
                            {item.state.replace("_", " ")}
                          </span>
                        </div>
                        <div className="setting-desc">{item.detail}</div>
                      </div>
                      {item.can_open_settings && (
                        <button className="btn btn-sm" onClick={() => api.openOsPermission(item.id)}>
                          Open Settings
                        </button>
                      )}
                    </div>
                  ))}
                </section>
              )}

              <section className="panel" aria-label="Input and shortcuts">
                <div className="setting-row">
                  <div>
                    <div className="setting-label">Microphone</div>
                    <div className="setting-desc">
                      Built-in or wired USB microphones give lower latency than Bluetooth HFP headsets.
                    </div>
                  </div>
                  <select
                    id="mic-select"
                    className="select"
                    style={{ maxWidth: 260 }}
                    value={settings.microphoneId}
                    onChange={(e) => patchSettings({ microphoneId: e.target.value })}
                  >
                    <option value="default">System Default Microphone</option>
                    {mics.map((d) => (
                      <option key={d.id} value={d.id}>
                        {d.name}
                        {d.is_bluetooth ? " (Bluetooth HFP)" : ""}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="setting-row">
                  <div>
                    <div className="setting-label">Global Dictation Shortcut</div>
                    <div className="setting-desc">
                      Works globally on macOS, Windows, and X11. On Wayland, bind your compositor key to{" "}
                      <code>murmur toggle</code>.
                    </div>
                  </div>
                  <input
                    id="shortcut-input"
                    className="input"
                    style={{ maxWidth: 210 }}
                    value={settings.shortcut}
                    onChange={(e) => patchSettings({ shortcut: e.target.value })}
                  />
                </div>

                <div className="setting-row">
                  <div>
                    <div className="setting-label">Trigger Mode</div>
                    <div className="setting-desc">Press once to start/stop, or hold while speaking.</div>
                  </div>
                  <select
                    className="select"
                    style={{ maxWidth: 210 }}
                    value={settings.triggerMode}
                    onChange={(e) =>
                      patchSettings({ triggerMode: e.target.value as "toggle" | "push_to_talk" })
                    }
                  >
                    <option value="toggle">Hands-Free Toggle</option>
                    <option value="push_to_talk">Push-to-Talk (Hold)</option>
                  </select>
                </div>

                <div className="setting-row">
                  <div>
                    <div className="setting-label">CLI / Foot Pedal Control</div>
                    <div className="setting-desc">Local IPC endpoint: {ipcEndpoint}</div>
                  </div>
                  <code className="code-chip">murmur toggle</code>
                </div>
              </section>

              <section className="panel" aria-label="Cleanup and pasting">
                {(
                  [
                    ["autoPaste", "Auto-Paste at Cursor", "Paste finished transcripts directly into the focused app."],
                    ["restoreClipboard", "Preserve Clipboard", "Restore your previous clipboard contents after pasting."],
                    ["showHud", "Floating Dictation Pill", "Show compact live waveform & transcript capsule while speaking."],
                    ["removeFillers", "Strip Filler Words", "Remove hesitation sounds (um, uh, erm) outside code editors."],
                    ["collapseStutters", "Collapse Accidental Repeats", "Clean up stutters like 'I I think' into 'I think'."],
                    ["enableVoiceCommands", "Spoken Commands", "Format 'new line', 'new paragraph', 'bullet point', and 'scratch that'."],
                    ["chatDropTrailingPeriod", "Casual Chat Punctuation", "Drop trailing period on single-sentence chat messages."],
                    ["offlineOnly", "Strict Air-Gapped Mode", "Block all network requests; only load local/seeded models."],
                  ] as [keyof DesktopSettings, string, string][]
                ).map(([key, label, desc]) => (
                  <div key={key} className="setting-row">
                    <div>
                      <div className="setting-label">{label}</div>
                      <div className="setting-desc">{desc}</div>
                    </div>
                    <button
                      role="switch"
                      aria-checked={Boolean(settings[key])}
                      className={`switch ${settings[key] ? "on" : ""}`}
                      onClick={() => patchSettings({ [key]: !settings[key] } as Partial<DesktopSettings>)}
                    />
                  </div>
                ))}

                <div className="setting-row">
                  <div>
                    <div className="setting-label">Appearance</div>
                    <div className="setting-desc">Match your OS theme or pick light / dark explicitly.</div>
                  </div>
                  <select
                    className="select"
                    style={{ maxWidth: 160 }}
                    value={settings.theme}
                    onChange={(e) =>
                      patchSettings({ theme: e.target.value as "system" | "light" | "dark" })
                    }
                  >
                    <option value="system">System</option>
                    <option value="light">Light Paper</option>
                    <option value="dark">Dark Ink</option>
                  </select>
                </div>
              </section>
            </>
          )}
        </div>
      </main>
    </div>
  );
}
