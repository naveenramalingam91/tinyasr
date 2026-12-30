//! Local-first SQLite persistence for Murmur.
//!
//! Uses `rusqlite` with `bundled` SQLite so macOS, Windows, Linux, Android, and iOS
//! all share the exact same database schema and zero external runtime libraries.

use std::path::Path;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use murmur_postprocess::{AppTone, CleanupConfig, DictionaryEntry, SnippetMatchMode, VoiceSnippet};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum StoreError {
    #[error("sqlite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, StoreError>;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistoryRecord {
    pub id: i64,
    pub created_at_ms: i64,
    pub duration_ms: i64,
    pub language: String,
    pub pack_id: String,
    pub app_id: Option<String>,
    pub window_title: Option<String>,
    pub raw_text: String,
    pub clean_text: String,
    pub word_count: i64,
    pub audio_path: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NewHistoryRecord {
    pub duration_ms: i64,
    pub language: String,
    pub pack_id: String,
    pub app_id: Option<String>,
    pub window_title: Option<String>,
    pub raw_text: String,
    pub clean_text: String,
    pub audio_path: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AppProfile {
    pub app_id: String,
    pub display_name: String,
    pub tone: AppTone,
    pub preferred_language: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct UsageStats {
    pub total_dictations: i64,
    pub total_words: i64,
    pub total_duration_ms: i64,
    /// Estimated average speaking words-per-minute across dictations with non-zero duration.
    pub average_wpm: f64,
    /// Top languages ordered by dictation count `(language_code, count)`.
    pub top_languages: Vec<(String, i64)>,
}

/// Thread-safe local SQLite store for Murmur.
pub struct MurmurStore {
    conn: Mutex<Connection>,
}

impl MurmurStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = Connection::open(path)?;
        let store = Self {
            conn: Mutex::new(conn),
        };
        store.init_schema()?;
        Ok(store)
    }

    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        let store = Self {
            conn: Mutex::new(conn),
        };
        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute_batch(
            "
            PRAGMA journal_mode = WAL;
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS dictation_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at_ms INTEGER NOT NULL,
                duration_ms INTEGER NOT NULL,
                language TEXT NOT NULL,
                pack_id TEXT NOT NULL,
                app_id TEXT,
                window_title TEXT,
                raw_text TEXT NOT NULL,
                clean_text TEXT NOT NULL,
                word_count INTEGER NOT NULL,
                audio_path TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_history_created ON dictation_history(created_at_ms DESC);

            CREATE TABLE IF NOT EXISTS dictionary (
                canonical TEXT PRIMARY KEY,
                aliases_json TEXT NOT NULL,
                language TEXT,
                boost REAL NOT NULL DEFAULT 0.0,
                created_at_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS snippets (
                trigger TEXT PRIMARY KEY,
                expansion TEXT NOT NULL,
                match_mode TEXT NOT NULL DEFAULT 'inline',
                usage_count INTEGER NOT NULL DEFAULT 0,
                created_at_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS app_profiles (
                app_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                tone TEXT NOT NULL,
                preferred_language TEXT
            );

            CREATE TABLE IF NOT EXISTS kv_settings (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            );
            ",
        )?;
        Ok(())
    }

    // ---- History ----

    pub fn insert_history(&self, rec: &NewHistoryRecord) -> Result<i64> {
        let now = now_ms();
        let word_count = count_words(&rec.clean_text);
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO dictation_history
             (created_at_ms, duration_ms, language, pack_id, app_id, window_title, raw_text, clean_text, word_count, audio_path)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                now,
                rec.duration_ms,
                rec.language,
                rec.pack_id,
                rec.app_id,
                rec.window_title,
                rec.raw_text,
                rec.clean_text,
                word_count,
                rec.audio_path,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub fn list_history(&self, limit: usize, offset: usize) -> Result<Vec<HistoryRecord>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, created_at_ms, duration_ms, language, pack_id, app_id, window_title, raw_text, clean_text, word_count, audio_path
             FROM dictation_history
             ORDER BY created_at_ms DESC, id DESC
             LIMIT ?1 OFFSET ?2",
        )?;
        let rows = stmt.query_map(params![limit as i64, offset as i64], map_history_row)?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn search_history(&self, query: &str, limit: usize) -> Result<Vec<HistoryRecord>> {
        let pattern = format!("%{}%", query.trim());
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, created_at_ms, duration_ms, language, pack_id, app_id, window_title, raw_text, clean_text, word_count, audio_path
             FROM dictation_history
             WHERE clean_text LIKE ?1 OR raw_text LIKE ?1 OR COALESCE(window_title, '') LIKE ?1
             ORDER BY created_at_ms DESC, id DESC
             LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![pattern, limit as i64], map_history_row)?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn delete_history(&self, id: i64) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        Ok(conn.execute("DELETE FROM dictation_history WHERE id = ?1", params![id])? > 0)
    }

    pub fn clear_history(&self) -> Result<usize> {
        let conn = self.conn.lock().unwrap();
        Ok(conn.execute("DELETE FROM dictation_history", [])?)
    }

    pub fn stats(&self) -> Result<UsageStats> {
        let conn = self.conn.lock().unwrap();
        let (total_dictations, total_words, total_duration_ms): (i64, i64, i64) = conn.query_row(
            "SELECT COUNT(*), COALESCE(SUM(word_count), 0), COALESCE(SUM(duration_ms), 0) FROM dictation_history",
            [],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )?;

        let average_wpm = if total_duration_ms > 0 {
            (total_words as f64) / (total_duration_ms as f64 / 60_000.0)
        } else {
            0.0
        };

        let mut stmt = conn.prepare(
            "SELECT language, COUNT(*) AS cnt FROM dictation_history GROUP BY language ORDER BY cnt DESC LIMIT 10",
        )?;
        let top_languages = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        Ok(UsageStats {
            total_dictations,
            total_words,
            total_duration_ms,
            average_wpm,
            top_languages,
        })
    }

    // ---- Personal Dictionary ----

    pub fn upsert_dictionary_entry(&self, entry: &DictionaryEntry) -> Result<()> {
        let aliases_json = serde_json::to_string(&entry.aliases)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO dictionary (canonical, aliases_json, language, boost, created_at_ms)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT(canonical) DO UPDATE SET
               aliases_json = excluded.aliases_json,
               language = excluded.language,
               boost = excluded.boost",
            params![
                entry.canonical.trim(),
                aliases_json,
                entry.language,
                entry.boost,
                now_ms(),
            ],
        )?;
        Ok(())
    }

    pub fn list_dictionary(&self) -> Result<Vec<DictionaryEntry>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT canonical, aliases_json, language, boost FROM dictionary ORDER BY canonical COLLATE NOCASE",
        )?;
        let rows = stmt.query_map([], |r| {
            let aliases_json: String = r.get(1)?;
            let aliases: Vec<String> = serde_json::from_str(&aliases_json).unwrap_or_default();
            Ok(DictionaryEntry {
                canonical: r.get(0)?,
                aliases,
                language: r.get(2)?,
                boost: r.get(3)?,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn delete_dictionary_entry(&self, canonical: &str) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        Ok(conn.execute("DELETE FROM dictionary WHERE canonical = ?1", params![canonical])? > 0)
    }

    // ---- Voice Snippets ----

    pub fn upsert_snippet(&self, snippet: &VoiceSnippet) -> Result<()> {
        let mode = match snippet.match_mode {
            SnippetMatchMode::Inline => "inline",
            SnippetMatchMode::ExactUtterance => "exact_utterance",
        };
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO snippets (trigger, expansion, match_mode, created_at_ms)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(trigger) DO UPDATE SET
               expansion = excluded.expansion,
               match_mode = excluded.match_mode",
            params![snippet.trigger.trim(), snippet.expansion, mode, now_ms()],
        )?;
        Ok(())
    }

    pub fn list_snippets(&self) -> Result<Vec<VoiceSnippet>> {
        let conn = self.conn.lock().unwrap();
        let mut stmt = conn.prepare("SELECT trigger, expansion, match_mode FROM snippets ORDER BY trigger COLLATE NOCASE")?;
        let rows = stmt.query_map([], |r| {
            let mode_str: String = r.get(2)?;
            let match_mode = match mode_str.as_str() {
                "exact_utterance" => SnippetMatchMode::ExactUtterance,
                _ => SnippetMatchMode::Inline,
            };
            Ok(VoiceSnippet {
                trigger: r.get(0)?,
                expansion: r.get(1)?,
                match_mode,
            })
        })?;
        rows.collect::<std::result::Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn increment_snippet_usage(&self, trigger: &str) -> Result<()> {
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "UPDATE snippets SET usage_count = usage_count + 1 WHERE trigger = ?1",
            params![trigger],
        )?;
        Ok(())
    }

    pub fn delete_snippet(&self, trigger: &str) -> Result<bool> {
        let conn = self.conn.lock().unwrap();
        Ok(conn.execute("DELETE FROM snippets WHERE trigger = ?1", params![trigger])? > 0)
    }

    // ---- App Tone Profiles ----

    pub fn upsert_app_profile(&self, profile: &AppProfile) -> Result<()> {
        let tone_str = serde_json::to_string(&profile.tone)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO app_profiles (app_id, display_name, tone, preferred_language)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(app_id) DO UPDATE SET
               display_name = excluded.display_name,
               tone = excluded.tone,
               preferred_language = excluded.preferred_language",
            params![
                profile.app_id,
                profile.display_name,
                tone_str,
                profile.preferred_language,
            ],
        )?;
        Ok(())
    }

    pub fn get_app_profile(&self, app_id: &str) -> Result<Option<AppProfile>> {
        let conn = self.conn.lock().unwrap();
        conn.query_row(
            "SELECT app_id, display_name, tone, preferred_language FROM app_profiles WHERE app_id = ?1",
            params![app_id],
            |r| {
                let tone_str: String = r.get(2)?;
                let tone = serde_json::from_str(&tone_str).unwrap_or(AppTone::General);
                Ok(AppProfile {
                    app_id: r.get(0)?,
                    display_name: r.get(1)?,
                    tone,
                    preferred_language: r.get(3)?,
                })
            },
        )
        .optional()
        .map_err(Into::into)
    }

    // ---- Settings & Cleanup Snapshot ----

    pub fn set_setting<T: Serialize>(&self, key: &str, value: &T) -> Result<()> {
        let json = serde_json::to_string(value)?;
        let conn = self.conn.lock().unwrap();
        conn.execute(
            "INSERT INTO kv_settings (key, value_json) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
            params![key, json],
        )?;
        Ok(())
    }

    pub fn get_setting<T: for<'de> Deserialize<'de>>(&self, key: &str) -> Result<Option<T>> {
        let conn = self.conn.lock().unwrap();
        let raw: Option<String> = conn
            .query_row("SELECT value_json FROM kv_settings WHERE key = ?1", params![key], |r| r.get(0))
            .optional()?;
        match raw {
            Some(s) => Ok(Some(serde_json::from_str(&s)?)),
            None => Ok(None),
        }
    }

    /// Build a live `CleanupConfig` hydrated with the user's persisted dictionary and snippets.
    pub fn build_cleanup_config(&self, base: CleanupConfig) -> Result<CleanupConfig> {
        let mut cfg = base;
        cfg.dictionary = self.list_dictionary()?;
        cfg.snippets = self.list_snippets()?;
        Ok(cfg)
    }
}

fn map_history_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<HistoryRecord> {
    Ok(HistoryRecord {
        id: r.get(0)?,
        created_at_ms: r.get(1)?,
        duration_ms: r.get(2)?,
        language: r.get(3)?,
        pack_id: r.get(4)?,
        app_id: r.get(5)?,
        window_title: r.get(6)?,
        raw_text: r.get(7)?,
        clean_text: r.get(8)?,
        word_count: r.get(9)?,
        audio_path: r.get(10)?,
    })
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn count_words(s: &str) -> i64 {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let whitespace_words = trimmed.split_whitespace().count();
    if whitespace_words > 1 || trimmed.chars().all(|c| c.is_ascii()) {
        whitespace_words as i64
    } else {
        // Rough CJK/Thai/Khmer fallback when text has no ASCII spaces.
        trimmed.chars().filter(|c| c.is_alphanumeric()).count().max(1) as i64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crud_history_dictionary_snippets_and_stats() {
        let store = MurmurStore::open_in_memory().unwrap();

        store
            .upsert_dictionary_entry(&DictionaryEntry {
                canonical: "Murmur".into(),
                aliases: vec!["mermer".into()],
                language: None,
                boost: 1.5,
            })
            .unwrap();
        assert_eq!(store.list_dictionary().unwrap().len(), 1);

        store
            .upsert_snippet(&VoiceSnippet {
                trigger: "my email".into(),
                expansion: "hi@murmur.dev".into(),
                match_mode: SnippetMatchMode::Inline,
            })
            .unwrap();
        assert_eq!(store.list_snippets().unwrap().len(), 1);

        let id = store
            .insert_history(&NewHistoryRecord {
                duration_ms: 6_000,
                language: "en".into(),
                pack_id: "en-ru-uk".into(),
                app_id: Some("com.apple.Notes".into()),
                window_title: Some("Ideas".into()),
                raw_text: "Um hello Murmur world.".into(),
                clean_text: "Hello Murmur world.".into(),
                audio_path: None,
            })
            .unwrap();
        assert!(id > 0);

        let found = store.search_history("Murmur", 10).unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].word_count, 3);

        let stats = store.stats().unwrap();
        assert_eq!(stats.total_dictations, 1);
        assert_eq!(stats.total_words, 3);
        assert!((stats.average_wpm - 30.0).abs() < 1e-3);
        assert_eq!(stats.top_languages, vec![("en".to_string(), 1)]);

        store.set_setting("last_lang", &"ta").unwrap();
        assert_eq!(store.get_setting::<String>("last_lang").unwrap().as_deref(), Some("ta"));
    }
}
