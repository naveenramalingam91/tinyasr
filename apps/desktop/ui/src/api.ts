import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

export type LanguageMode =
  | { mode: "auto"; candidates: string[] }
  | { mode: "fixed"; language: string };

export interface DesktopSettings {
  shortcut: string;
  triggerMode: "toggle" | "push_to_talk";
  autoPaste: boolean;
  restoreClipboard: boolean;
  showHud: boolean;
  microphoneId: string;
  theme: "system" | "light" | "dark";
  languageMode: LanguageMode;
  removeFillers: boolean;
  collapseStutters: boolean;
  enableVoiceCommands: boolean;
  chatDropTrailingPeriod: boolean;
  offlineOnly: boolean;
}

export interface DictationStatusPayload {
  state: "idle" | "listening" | "finalizing";
  language?: string | null;
  packId?: string | null;
  activeApp?: string | null;
  windowTitle?: string | null;
}

export interface AudioLevelEvent {
  rms: number;
  dbfs: number;
  normalized: number;
}

export interface PartialEvent {
  committed: string;
  open: string;
  tail: string;
}

export interface LanguageSwitchedEvent {
  from: string;
  to: string;
  packId: string;
  confidence: number;
}

export interface DictationOutput {
  raw_text: string;
  clean_text: string;
  language: string;
  pack_id: string;
  tone: string;
  duration_ms: number;
  asr_ms: number;
  postprocess_ms: number;
  rtf: number;
  language_switched: boolean;
  lid_confidence: number | null;
  history_id: number | null;
}

export interface ModelPackView {
  id: string;
  name: string;
  format: string;
  languages: string[];
  languageLabels: string[];
  gzBytes: number;
  rawBytes: number;
  approxRamMib: number;
  status: "installed" | "seeded_offline" | "not_installed";
  loadedInRam: boolean;
}

export interface ModelProgressEvent {
  packId: string;
  assetId: string;
  stage: string;
  bytesDone: number;
  bytesTotal: number;
}

export interface AudioInputDevice {
  id: string;
  name: string;
  is_default: boolean;
  is_bluetooth: boolean;
  sample_rate: number;
  channels: number;
}

export interface PermissionItem {
  id: string;
  label: string;
  state: "ready" | "needs_attention" | "optional" | "not_applicable";
  detail: string;
  can_open_settings: boolean;
}

export interface PlatformReadiness {
  os: string;
  arch: string;
  session_type: string;
  microphone_count: number;
  items: PermissionItem[];
}

export interface DictionaryEntry {
  canonical: string;
  aliases: string[];
  language: string | null;
  boost: number;
}

export interface VoiceSnippet {
  trigger: string;
  expansion: string;
  match_mode: "inline" | "exact_utterance";
}

export interface HistoryRecord {
  id: number;
  created_at_ms: number;
  duration_ms: number;
  language: string;
  pack_id: string;
  app_id: string | null;
  window_title: string | null;
  raw_text: string;
  clean_text: string;
  word_count: number;
}

export interface UsageStats {
  total_dictations: number;
  total_words: number;
  total_duration_ms: number;
  average_wpm: number;
  top_languages: [string, number][];
}

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

// Lightweight preview fallback when inspecting the Vite UI outside a Tauri shell.
const PREVIEW_SETTINGS: DesktopSettings = {
  shortcut: "Alt+Space",
  triggerMode: "toggle",
  autoPaste: true,
  restoreClipboard: true,
  showHud: true,
  microphoneId: "default",
  theme: "system",
  languageMode: { mode: "auto", candidates: [] },
  removeFillers: true,
  collapseStutters: true,
  enableVoiceCommands: true,
  chatDropTrailingPeriod: true,
  offlineOnly: false,
};

const PREVIEW_MODELS: ModelPackView[] = [
  {
    id: "en-ru-uk",
    name: "English, Russian, Ukrainian",
    format: "TZF3",
    languages: ["en", "ru", "uk"],
    languageLabels: ["English", "Russian (Русский)", "Ukrainian (Українська)"],
    gzBytes: 33_400_000,
    rawBytes: 38_100_000,
    approxRamMib: 40,
    status: "installed",
    loadedInRam: true,
  },
  {
    id: "ta-te-kn-ml",
    name: "Tamil, Telugu, Kannada, Malayalam",
    format: "TZF7",
    languages: ["ta", "te", "kn", "ml"],
    languageLabels: ["Tamil (தமிழ்)", "Telugu (తెలుగు)", "Kannada (ಕನ್ನಡ)", "Malayalam (മലയാളം)"],
    gzBytes: 38_800_000,
    rawBytes: 42_500_000,
    approxRamMib: 40,
    status: "seeded_offline",
    loadedInRam: false,
  },
  {
    id: "hi-mr-ur",
    name: "Hindi, Marathi, Urdu",
    format: "TZF6",
    languages: ["hi", "hi-Deva", "mr", "mr-Deva", "ur"],
    languageLabels: ["Hindi (हिन्दी)", "Hindi — Pure Devanagari", "Marathi (मराठी)", "Marathi — Pure Devanagari", "Urdu (اردو)"],
    gzBytes: 31_800_000,
    rawBytes: 36_200_000,
    approxRamMib: 40,
    status: "seeded_offline",
    loadedInRam: false,
  },
];

export const api = {
  async getDictationState(): Promise<DictationStatusPayload> {
    if (!isTauriRuntime()) return { state: "idle" };
    return invoke("get_dictation_state");
  },
  async startDictation(fromMainWindow = true): Promise<DictationStatusPayload> {
    if (!isTauriRuntime()) return { state: "listening", language: "en", packId: "en-ru-uk" };
    return invoke("start_dictation", { fromMainWindow });
  },
  async stopDictation(): Promise<DictationOutput | null> {
    if (!isTauriRuntime()) return null;
    return invoke("stop_dictation");
  },
  async cancelDictation(): Promise<void> {
    if (!isTauriRuntime()) return;
    return invoke("cancel_dictation");
  },
  async listMicrophones(): Promise<AudioInputDevice[]> {
    if (!isTauriRuntime()) {
      return [{ id: "default", name: "Built-in Microphone (Preview)", is_default: true, is_bluetooth: false, sample_rate: 48000, channels: 1 }];
    }
    return invoke("list_microphones");
  },
  async getPermissions(): Promise<PlatformReadiness> {
    if (!isTauriRuntime()) {
      return {
        os: "browser-preview",
        arch: "wasm",
        session_type: "preview",
        microphone_count: 1,
        items: [
          {
            id: "microphone",
            label: "Microphone Input",
            state: "ready",
            detail: "Browser preview mode — run inside Tauri desktop shell for live OS capture.",
            can_open_settings: false,
          },
        ],
      };
    }
    return invoke("get_permissions");
  },
  async openOsPermission(permissionId: string): Promise<boolean> {
    if (!isTauriRuntime()) return false;
    return invoke("open_os_permission", { permissionId });
  },
  async getIpcEndpoint(): Promise<string> {
    if (!isTauriRuntime()) return "/run/user/1000/murmur.sock";
    return invoke("get_ipc_endpoint");
  },
  async listModels(): Promise<ModelPackView[]> {
    if (!isTauriRuntime()) return PREVIEW_MODELS;
    return invoke("list_models");
  },
  async prepareModel(packId: string): Promise<ModelPackView> {
    return invoke("prepare_model", { packId });
  },
  async deleteModel(packId: string): Promise<boolean> {
    if (!isTauriRuntime()) return false;
    return invoke("delete_model", { packId });
  },
  async getSettings(): Promise<DesktopSettings> {
    if (!isTauriRuntime()) return PREVIEW_SETTINGS;
    return invoke("get_settings");
  },
  async updateSettings(settings: DesktopSettings): Promise<DesktopSettings> {
    if (!isTauriRuntime()) return settings;
    return invoke("update_settings", { settings });
  },
  async listDictionary(): Promise<DictionaryEntry[]> {
    if (!isTauriRuntime()) return [];
    return invoke("list_dictionary");
  },
  async upsertDictionary(entry: DictionaryEntry): Promise<void> {
    if (!isTauriRuntime()) return;
    return invoke("upsert_dictionary", { entry });
  },
  async deleteDictionary(canonical: string): Promise<boolean> {
    if (!isTauriRuntime()) return false;
    return invoke("delete_dictionary", { canonical });
  },
  async listSnippets(): Promise<VoiceSnippet[]> {
    if (!isTauriRuntime()) return [];
    return invoke("list_snippets");
  },
  async upsertSnippet(snippet: VoiceSnippet): Promise<void> {
    if (!isTauriRuntime()) return;
    return invoke("upsert_snippet", { snippet });
  },
  async deleteSnippet(trigger: string): Promise<boolean> {
    if (!isTauriRuntime()) return false;
    return invoke("delete_snippet", { trigger });
  },
  async listHistory(limit = 50, offset = 0): Promise<HistoryRecord[]> {
    if (!isTauriRuntime()) return [];
    return invoke("list_history", { limit, offset });
  },
  async searchHistory(query: string, limit = 50): Promise<HistoryRecord[]> {
    if (!isTauriRuntime()) return [];
    return invoke("search_history", { query, limit });
  },
  async deleteHistory(id: number): Promise<boolean> {
    if (!isTauriRuntime()) return false;
    return invoke("delete_history", { id });
  },
  async clearHistory(): Promise<number> {
    if (!isTauriRuntime()) return 0;
    return invoke("clear_history");
  },
  async getStats(): Promise<UsageStats> {
    if (!isTauriRuntime()) {
      return { total_dictations: 0, total_words: 0, total_duration_ms: 0, average_wpm: 0, top_languages: [] };
    }
    return invoke("get_stats");
  },
  async copyText(text: string): Promise<void> {
    if (!isTauriRuntime()) {
      await navigator.clipboard?.writeText(text);
      return;
    }
    return invoke("copy_text", { text });
  },
  async subscribe<T>(eventName: string, handler: (payload: T) => void): Promise<UnlistenFn> {
    if (!isTauriRuntime()) return () => {};
    return listen<T>(eventName, (ev) => handler(ev.payload));
  },
};
