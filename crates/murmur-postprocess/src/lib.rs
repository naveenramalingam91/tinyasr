//! Tier 1 deterministic offline post-processing for Murmur.
//!
//! Runs in sub-millisecond time in pure Rust across all platforms:
//! 1. Spoken formatting & edit commands (`new line`, `new paragraph`, `bullet point`, `scratch that`)
//! 2. Multilingual hesitation/filler-word removal (respecting literal/code app profiles)
//! 3. Accidental stutter / repeated-word collapse (`I I think` -> `I think`)
//! 4. Personal dictionary canonical replacements & `tinyasr` context-biasing phrase export
//! 5. Voice snippets / macro expansion (`my email` -> `user@example.com`)
//! 6. Whitespace, punctuation, capitalization & app-aware tone polish

use serde::{Deserialize, Serialize};

/// Target application writing style profile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AppTone {
    /// Standard punctuated prose (notes, documents, browsers).
    #[default]
    General,
    /// Concise conversational messages (Slack, WhatsApp, iMessage, Discord).
    Chat,
    /// Structured professional writing (Mail, Gmail, Outlook).
    Email,
    /// Code editors and IDEs — preserves literal casing and disables aggressive filler stripping.
    Code,
    /// Terminals and CLI prompts — literal, avoids stray trailing punctuation on short commands.
    Terminal,
}

impl AppTone {
    /// Infer an appropriate default tone from an app bundle ID, executable name, or window title.
    pub fn infer_from_app(app_id: Option<&str>, window_title: Option<&str>) -> Self {
        let hay = format!(
            "{} {}",
            app_id.unwrap_or_default().to_lowercase(),
            window_title.unwrap_or_default().to_lowercase()
        );
        if hay.trim().is_empty() {
            return AppTone::General;
        }
        const TERMINALS: &[&str] = &[
            "terminal", "iterm", "ghostty", "alacritty", "kitty", "wezterm", "warp", "powershell", "cmd.exe", "konsole",
        ];
        if TERMINALS.iter().any(|k| hay.contains(k)) {
            return AppTone::Terminal;
        }
        const EDITORS: &[&str] = &[
            "vscode", "visual studio", "cursor", "windsurf", "xcode", "jetbrains", "intellij", "pycharm", "rustrover", "neovim", "vim", "emacs", "zed",
        ];
        if EDITORS.iter().any(|k| hay.contains(k)) {
            return AppTone::Code;
        }
        const CHATS: &[&str] = &[
            "slack", "whatsapp", "telegram", "discord", "messages", "imessage", "signal", "teams", "messenger",
        ];
        if CHATS.iter().any(|k| hay.contains(k)) {
            return AppTone::Chat;
        }
        const EMAILS: &[&str] = &["mail", "gmail", "outlook", "thunderbird", "superhuman", "proton mail"];
        if EMAILS.iter().any(|k| hay.contains(k)) {
            return AppTone::Email;
        }
        AppTone::General
    }
}

/// Custom personal dictionary entry used both for `tinyasr` shallow-fusion context biasing
/// and deterministic post-ASR canonical spelling/casing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DictionaryEntry {
    /// Exact desired output form (e.g. `"tinyasr"`, `"PostgreSQL"`, `"Thirukkural"`).
    pub canonical: String,
    /// Optional spoken or misheard variants that map to `canonical` (e.g. `["tiny asr", "tiny a s r"]`).
    #[serde(default)]
    pub aliases: Vec<String>,
    /// Optional language code filter (`None` applies to all languages).
    #[serde(default)]
    pub language: Option<String>,
    /// Optional context-biasing boost weight (`<= 0.0` uses `tinyasr::DEFAULT_CONTEXT_SCORE`).
    #[serde(default)]
    pub boost: f32,
}

/// Matching strategy for voice snippets / macros.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnippetMatchMode {
    /// Expand anywhere the trigger phrase appears on word boundaries.
    #[default]
    Inline,
    /// Expand only when the entire utterance equals the trigger phrase (ignoring punctuation/case).
    ExactUtterance,
}

/// Reusable voice macro (e.g., say `"my calendly"` -> `"https://cal.com/..."`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceSnippet {
    pub trigger: String,
    pub expansion: String,
    #[serde(default)]
    pub match_mode: SnippetMatchMode,
}

/// Configuration for the Tier 1 deterministic post-processor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CleanupConfig {
    pub remove_fillers: bool,
    pub collapse_stutters: bool,
    pub enable_voice_commands: bool,
    /// In `AppTone::Chat`, remove a trailing `.` on short single-sentence replies.
    pub chat_drop_trailing_period: bool,
    #[serde(default)]
    pub dictionary: Vec<DictionaryEntry>,
    #[serde(default)]
    pub snippets: Vec<VoiceSnippet>,
}

impl Default for CleanupConfig {
    fn default() -> Self {
        Self {
            remove_fillers: true,
            collapse_stutters: true,
            enable_voice_commands: true,
            chat_drop_trailing_period: true,
            dictionary: Vec::new(),
            snippets: Vec::new(),
        }
    }
}

/// Output produced by [`PostProcessor::process`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PostProcessResult {
    pub raw_text: String,
    pub clean_text: String,
    pub tone: AppTone,
    pub fillers_removed: usize,
    pub stutters_collapsed: usize,
    pub commands_applied: Vec<String>,
    pub dictionary_hits: Vec<String>,
    pub snippets_expanded: Vec<String>,
}

/// Stateless Tier 1 deterministic dictation post-processor.
#[derive(Clone, Debug, Default)]
pub struct PostProcessor {
    config: CleanupConfig,
}

impl PostProcessor {
    pub fn new(config: CleanupConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &CleanupConfig {
        &self.config
    }

    pub fn config_mut(&mut self) -> &mut CleanupConfig {
        &mut self.config
    }

    /// Collect custom dictionary phrases suitable for [`tinyasr::Session::set_context_phrases`].
    pub fn context_biasing_phrases(&self, language: Option<&str>) -> Vec<String> {
        let lang_base = language.map(base_lang);
        let mut out = Vec::new();
        for entry in &self.config.dictionary {
            if let (Some(filter), Some(active)) = (entry.language.as_deref(), lang_base.as_deref()) {
                if !base_lang(filter).eq_ignore_ascii_case(active) {
                    continue;
                }
            }
            let c = entry.canonical.trim();
            if !c.is_empty() && !out.iter().any(|x: &String| x == c) {
                out.push(c.to_string());
            }
        }
        out
    }

    /// Clean and format raw ASR text for a given language code and app tone.
    pub fn process(&self, raw_text: &str, language: &str, tone: AppTone) -> PostProcessResult {
        let raw = raw_text.trim().to_string();
        if raw.is_empty() {
            return PostProcessResult {
                raw_text: raw,
                clean_text: String::new(),
                tone,
                fillers_removed: 0,
                stutters_collapsed: 0,
                commands_applied: Vec::new(),
                dictionary_hits: Vec::new(),
                snippets_expanded: Vec::new(),
            };
        }

        let mut text = raw.clone();
        let mut fillers_removed = 0usize;
        let mut stutters_collapsed = 0usize;
        let mut commands_applied = Vec::new();
        let mut dictionary_hits = Vec::new();
        let mut snippets_expanded = Vec::new();

        // 1. Exact-utterance snippets short-circuit before edits so triggers match cleanly.
        if let Some((trigger, expansion)) = match_exact_snippet(&text, &self.config.snippets) {
            snippets_expanded.push(trigger);
            return PostProcessResult {
                raw_text: raw,
                clean_text: expansion,
                tone,
                fillers_removed,
                stutters_collapsed,
                commands_applied,
                dictionary_hits,
                snippets_expanded,
            };
        }

        // 2. Spoken formatting & edit commands.
        if self.config.enable_voice_commands {
            text = apply_voice_commands(&text, &mut commands_applied);
        }

        // 3. Filler removal (skipped in literal Code/Terminal modes to avoid mangling identifiers).
        let literal_mode = matches!(tone, AppTone::Code | AppTone::Terminal);
        if self.config.remove_fillers && !literal_mode {
            text = strip_fillers(&text, language, &mut fillers_removed);
        }

        // 4. Stutter / repeated-word collapse.
        if self.config.collapse_stutters && !literal_mode {
            text = collapse_stutters(&text, &mut stutters_collapsed);
        }

        // 5. Personal dictionary canonical replacements.
        if !self.config.dictionary.is_empty() {
            text = apply_dictionary(&text, language, &self.config.dictionary, &mut dictionary_hits);
        }

        // 6. Inline voice snippets.
        if !self.config.snippets.is_empty() {
            text = apply_inline_snippets(&text, &self.config.snippets, &mut snippets_expanded);
        }

        // 7. Normalize spacing, punctuation, capitalization, and tone finish.
        text = normalize_formatting(&text);
        if tone == AppTone::Chat && self.config.chat_drop_trailing_period {
            text = apply_chat_tone(&text);
        } else if tone == AppTone::Terminal {
            text = apply_terminal_tone(&text);
        }

        PostProcessResult {
            raw_text: raw,
            clean_text: text,
            tone,
            fillers_removed,
            stutters_collapsed,
            commands_applied,
            dictionary_hits,
            snippets_expanded,
        }
    }
}

fn base_lang(code: &str) -> String {
    code.split(['-', '_']).next().unwrap_or(code).to_lowercase()
}

fn strip_edge_punct(s: &str) -> &str {
    s.trim_matches(|c: char| !c.is_alphanumeric())
}

fn match_exact_snippet(text: &str, snippets: &[VoiceSnippet]) -> Option<(String, String)> {
    let norm = normalize_trigger(text);
    if norm.is_empty() {
        return None;
    }
    for s in snippets {
        if normalize_trigger(&s.trigger) == norm {
            return Some((s.trigger.clone(), s.expansion.clone()));
        }
    }
    None
}

fn normalize_trigger(s: &str) -> String {
    s.split_whitespace()
        .map(|w| strip_edge_punct(w).to_lowercase())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn apply_voice_commands(input: &str, applied: &mut Vec<String>) -> String {
    // Process line by line so existing tinypar newlines are preserved.
    let mut lines_out = Vec::new();
    for line in input.split('\n') {
        let mut s = line.to_string();

        // "scratch that" / "cancel that": drop the preceding clause/sentence up to the command.
        s = apply_scratch_that(&s, applied);

        // Spoken structural commands (longest first).
        let replacements: &[(&str, &str, &str)] = &[
            ("new paragraph", "\n\n", "new_paragraph"),
            ("next paragraph", "\n\n", "new_paragraph"),
            ("new line", "\n", "new_line"),
            ("next line", "\n", "new_line"),
            ("bullet point", "\n- ", "bullet_point"),
            ("next bullet", "\n- ", "bullet_point"),
        ];
        for &(phrase, replacement, tag) in replacements {
            let (next, count) = replace_phrase_ci(&s, phrase, replacement, true);
            if count > 0 {
                // If `new line` + `bullet point` produced `\n \n- ` or `\n\n- ` from a single newline, collapse cleanly.
                s = if tag == "bullet_point" {
                    next.replace("\n \n- ", "\n- ").replace("\n\n- ", "\n- ")
                } else {
                    next
                };
                for _ in 0..count {
                    applied.push(tag.to_string());
                }
            }
        }
        lines_out.push(s);
    }
    lines_out.join("\n")
}

fn apply_scratch_that(input: &str, applied: &mut Vec<String>) -> String {
    let mut cur = input.to_string();
    loop {
        let lower = cur.to_lowercase();
        let found = ["scratch that", "delete that", "cancel that"]
            .iter()
            .filter_map(|&kw| find_phrase_boundary(&lower, kw).map(|(s, e)| (s, e, kw)))
            .min_by_key(|&(s, _, _)| s);
        let Some((start, end, _kw)) = found else {
            break;
        };
        applied.push("scratch_that".to_string());
        let before = cur[..start].trim_end();
        let after = cur[end..].trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '.' | ',' | '!' | '?' | ';' | ':'));

        // Trim back to the previous sentence end (. ! ? \n) if one exists; otherwise drop everything before.
        let kept_before = match before.rfind(['.', '!', '?', '\n']) {
            Some(idx) => &before[..=idx],
            None => "",
        };

        cur = match (kept_before.trim().is_empty(), after.trim().is_empty()) {
            (true, true) => String::new(),
            (true, false) => after.to_string(),
            (false, true) => kept_before.trim_end().to_string(),
            (false, false) => format!("{} {}", kept_before.trim_end(), after.trim_start()),
        };
    }
    cur
}

fn fillers_for_language(lang: &str) -> &'static [&'static str] {
    match base_lang(lang).as_str() {
        "en" => &["um", "umm", "ummm", "uh", "uhh", "uhhh", "erm", "er", "hmm", "hmmm", "mhm"],
        "fr" => &["euh", "euhh", "heu", "ben", "bah", "hm", "hmm"],
        "de" => &["äh", "ähm", "ähh", "öhm", "hmm", "mh"],
        "es" => &["eh", "ehh", "em", "emm", "este", "hmm"],
        "ru" | "uk" | "be" => &["ээ", "эээ", "мм", "ммм", "нуу"],
        "hi" | "mr" => &["अम्म", "उम्म", "हम्म", "um", "uh", "erm"],
        "ta" | "te" | "kn" | "ml" => &["um", "uh", "erm", "hmm"],
        _ => &["um", "uh", "erm", "hmm"],
    }
}

fn strip_fillers(input: &str, language: &str, removed: &mut usize) -> String {
    let fillers = fillers_for_language(language);
    let mut out_lines = Vec::new();
    for line in input.split('\n') {
        let mut kept: Vec<String> = Vec::new();
        let mut capitalize_next = false;

        for token in line.split_whitespace() {
            let core = strip_edge_punct(token);
            let lower = core.to_lowercase();
            let is_filler = !lower.is_empty() && fillers.iter().any(|&f| f == lower);

            if is_filler {
                *removed += 1;
                // If the filler was at sentence start (e.g. "Um, we should..."), transfer capitalization.
                if token.chars().next().is_some_and(|c| c.is_uppercase()) && kept.is_empty() {
                    capitalize_next = true;
                }
                // Parenthetical filler ", uh," -> remove the opening comma left on the previous word.
                if token.ends_with(',') {
                    if let Some(prev) = kept.last_mut() {
                        if prev.ends_with(',') {
                            prev.pop();
                        }
                    }
                }
                // If the filler carried terminal punctuation (e.g., "Yes, um."), preserve it on the previous token.
                if let Some(last_char) = token.chars().last() {
                    if matches!(last_char, '.' | '!' | '?') {
                        if let Some(prev) = kept.last_mut() {
                            if prev.ends_with(',') {
                                prev.pop();
                            }
                            if !prev.ends_with(['.', '!', '?', ';', ':']) {
                                prev.push(last_char);
                            }
                        }
                    }
                }
                continue;
            }

            let mut tok = token.to_string();
            if capitalize_next {
                tok = capitalize_first(&tok);
                capitalize_next = false;
            }
            kept.push(tok);
        }
        out_lines.push(kept.join(" "));
    }
    out_lines.join("\n")
}

fn collapse_stutters(input: &str, collapsed: &mut usize) -> String {
    let mut out_lines = Vec::new();
    for line in input.split('\n') {
        let mut kept: Vec<String> = Vec::new();
        for token in line.split_whitespace() {
            let cur_core = strip_edge_punct(token).to_lowercase();
            let duplicate = if !cur_core.is_empty()
                && cur_core.chars().all(|c| c.is_alphabetic() || c == '\'' || c == '’')
            {
                kept.last().is_some_and(|prev| {
                    let prev_ends_sentence = prev.ends_with(['.', '!', '?', ';', ':']);
                    !prev_ends_sentence && strip_edge_punct(prev).to_lowercase() == cur_core
                })
            } else {
                false
            };

            if duplicate {
                *collapsed += 1;
                // Keep punctuation from the second copy (e.g., "yes, yes." -> "yes.") while preserving initial case.
                if let Some(prev) = kept.last_mut() {
                    let prev_cap = prev.chars().next().is_some_and(|c| c.is_uppercase());
                    let mut merged = token.to_string();
                    if prev_cap {
                        merged = capitalize_first(&merged);
                    }
                    *prev = merged;
                }
            } else {
                kept.push(token.to_string());
            }
        }
        out_lines.push(kept.join(" "));
    }
    out_lines.join("\n")
}

fn apply_dictionary(
    input: &str,
    language: &str,
    entries: &[DictionaryEntry],
    hits: &mut Vec<String>,
) -> String {
    let active_base = base_lang(language);
    // Build (needle, canonical) pairs sorted longest-first so multi-word aliases win.
    let mut pairs: Vec<(&str, &str)> = Vec::new();
    for e in entries {
        if let Some(filter) = e.language.as_deref() {
            if !base_lang(filter).eq_ignore_ascii_case(&active_base) {
                continue;
            }
        }
        let canon = e.canonical.trim();
        if canon.is_empty() {
            continue;
        }
        pairs.push((canon, canon));
        for a in &e.aliases {
            let a = a.trim();
            if !a.is_empty() {
                pairs.push((a, canon));
            }
        }
    }
    pairs.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

    let mut out = input.to_string();
    for (needle, canonical) in pairs {
        let (next, count) = replace_phrase_ci(&out, needle, canonical, false);
        if count > 0 {
            out = next;
            if !hits.iter().any(|h| h == canonical) {
                hits.push(canonical.to_string());
            }
        }
    }
    out
}

fn apply_inline_snippets(input: &str, snippets: &[VoiceSnippet], expanded: &mut Vec<String>) -> String {
    let mut inline: Vec<&VoiceSnippet> = snippets
        .iter()
        .filter(|s| s.match_mode == SnippetMatchMode::Inline && !s.trigger.trim().is_empty())
        .collect();
    inline.sort_by(|a, b| b.trigger.len().cmp(&a.trigger.len()));

    let mut out = input.to_string();
    for s in inline {
        let (next, count) = replace_phrase_ci(&out, s.trigger.trim(), &s.expansion, false);
        if count > 0 {
            out = next;
            if !expanded.iter().any(|e| e == &s.trigger) {
                expanded.push(s.trigger.clone());
            }
        }
    }
    out
}

/// Case-insensitive Unicode-boundary phrase replacement.
/// When `consume_trailing_punct` is true, also consumes trailing `, . : ;` immediately after the phrase
/// (useful for spoken commands like `"New line, hello"` -> `"\nhello"`).
fn replace_phrase_ci(text: &str, phrase: &str, replacement: &str, consume_trailing_punct: bool) -> (String, usize) {
    let needle = phrase.to_lowercase();
    if needle.is_empty() {
        return (text.to_string(), 0);
    }

    let mut result = String::with_capacity(text.len());
    let mut count = 0usize;
    let mut cursor = 0usize;

    while cursor < text.len() {
        let rem = &text[cursor..];
        let rem_lower = rem.to_lowercase();
        let Some((rel_start, rel_end)) = find_phrase_boundary(&rem_lower, &needle) else {
            result.push_str(rem);
            break;
        };

        // Map char offsets from lowercased slice back onto `rem` safely.
        let char_start = rem_lower[..rel_start].chars().count();
        let char_len = rem_lower[rel_start..rel_end].chars().count();
        let byte_start = nth_char_byte(rem, char_start);
        let mut byte_end = nth_char_byte(rem, char_start + char_len);

        if consume_trailing_punct {
            while let Some(c) = rem[byte_end..].chars().next() {
                if matches!(c, ',' | '.' | ';' | ':') {
                    byte_end += c.len_utf8();
                } else {
                    break;
                }
            }
        }

        let matched = &rem[byte_start..byte_end];
        if matched == replacement {
            // Already identical (e.g. canonical dictionary entry already cased properly).
            result.push_str(&rem[..byte_end]);
        } else {
            result.push_str(&rem[..byte_start]);
            result.push_str(replacement);
            count += 1;
        }
        cursor += byte_end;
    }

    (result, count)
}

fn find_phrase_boundary(haystack_lower: &str, needle_lower: &str) -> Option<(usize, usize)> {
    let mut search_from = 0usize;
    while let Some(idx) = haystack_lower[search_from..].find(needle_lower) {
        let start = search_from + idx;
        let end = start + needle_lower.len();
        let left_ok = haystack_lower[..start]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric() && c != '_');
        let right_ok = haystack_lower[end..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric() && c != '_');
        if left_ok && right_ok {
            return Some((start, end));
        }
        let step = haystack_lower[start..].chars().next().map_or(1, |c| c.len_utf8());
        search_from = start + step;
    }
    None
}

fn nth_char_byte(s: &str, n: usize) -> usize {
    s.char_indices().nth(n).map_or(s.len(), |(i, _)| i)
}

fn capitalize_first(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut done = false;
    for c in s.chars() {
        if !done && c.is_alphabetic() {
            for uc in c.to_uppercase() {
                out.push(uc);
            }
            done = true;
        } else {
            out.push(c);
        }
    }
    out
}

fn normalize_formatting(input: &str) -> String {
    let mut lines = Vec::new();
    let mut blank_run = 0usize;

    for raw_line in input.split('\n') {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            blank_run += 1;
            if blank_run <= 1 && !lines.is_empty() {
                lines.push(String::new());
            }
            continue;
        }
        blank_run = 0;

        // Collapse multiple spaces and remove orphaned space before punctuation.
        let mut line = String::with_capacity(trimmed.len());
        let mut prev_space = false;
        for ch in trimmed.chars() {
            if ch.is_whitespace() {
                if !prev_space && !line.is_empty() {
                    line.push(' ');
                    prev_space = true;
                }
            } else {
                if matches!(ch, ',' | '.' | '!' | '?' | ';' | ':') && line.ends_with(' ') {
                    line.pop();
                }
                // Drop double punctuation like ",," or ",."
                if ch == ',' && line.ends_with([',', '.', '!', '?']) {
                    prev_space = false;
                    continue;
                }
                line.push(ch);
                prev_space = false;
            }
        }

        // Remove stray leading comma/semicolon left after filler removal.
        let cleaned = line.trim_start_matches(|c: char| matches!(c, ',' | ';' | ':') || c.is_whitespace());
        let cleaned = if cleaned.starts_with("- ") {
            format!("- {}", capitalize_first(cleaned[2..].trim_start()))
        } else {
            capitalize_first(cleaned)
        };
        lines.push(cleaned);
    }

    while lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    lines.join("\n")
}

fn apply_chat_tone(text: &str) -> String {
    if text.contains('\n') || text.chars().count() > 140 {
        return text.to_string();
    }
    let sentence_ends = text.chars().filter(|&c| matches!(c, '.' | '!' | '?')).count();
    if sentence_ends == 1 && text.ends_with('.') && !text.ends_with("...") {
        text[..text.len() - 1].to_string()
    } else {
        text.to_string()
    }
}

fn apply_terminal_tone(text: &str) -> String {
    if !text.contains('\n') && text.ends_with('.') && !text.ends_with("...") && text.split_whitespace().count() <= 8 {
        text[..text.len() - 1].to_string()
    } else {
        text.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_fillers_and_collapses_stutters() {
        let pp = PostProcessor::default();
        let res = pp.process("Um, I I think we should, uh, ship it today.", "en", AppTone::General);
        assert_eq!(res.clean_text, "I think we should ship it today.");
        assert_eq!(res.fillers_removed, 2);
        assert_eq!(res.stutters_collapsed, 1);
    }

    #[test]
    fn code_mode_preserves_literal_tokens() {
        let pp = PostProcessor::default();
        let res = pp.process("um_var = er + 1", "en", AppTone::Code);
        assert_eq!(res.clean_text, "Um_var = er + 1");
        assert_eq!(res.fillers_removed, 0);
    }

    #[test]
    fn chat_mode_drops_single_trailing_period() {
        let pp = PostProcessor::default();
        let res = pp.process("Sounds good to me.", "en", AppTone::Chat);
        assert_eq!(res.clean_text, "Sounds good to me");

        let multi = pp.process("Sounds good. See you at 5.", "en", AppTone::Chat);
        assert_eq!(multi.clean_text, "Sounds good. See you at 5.");
    }

    #[test]
    fn voice_commands_format_lines_bullets_and_scratch_that() {
        let pp = PostProcessor::default();
        let res = pp.process(
            "Meet on Tuesday. Wait scratch that. Meet on Wednesday new line bullet point bring slides bullet point test demo",
            "en",
            AppTone::General,
        );
        assert_eq!(res.clean_text, "Meet on Tuesday. Meet on Wednesday\n- Bring slides\n- Test demo");
        assert!(res.commands_applied.contains(&"scratch_that".to_string()));
        assert!(res.commands_applied.contains(&"new_line".to_string()));
        assert!(res.commands_applied.contains(&"bullet_point".to_string()));
    }

    #[test]
    fn personal_dictionary_and_snippets_work() {
        let cfg = CleanupConfig {
            dictionary: vec![
                DictionaryEntry {
                    canonical: "tinyasr".into(),
                    aliases: vec!["tiny asr".into(), "tiny a s r".into()],
                    language: None,
                    boost: 1.5,
                },
                DictionaryEntry {
                    canonical: "PostgreSQL".into(),
                    aliases: vec!["postgres".into()],
                    language: None,
                    boost: 1.5,
                },
            ],
            snippets: vec![
                VoiceSnippet {
                    trigger: "my calendly".into(),
                    expansion: "https://cal.com/naveen".into(),
                    match_mode: SnippetMatchMode::Inline,
                },
                VoiceSnippet {
                    trigger: "sign off".into(),
                    expansion: "Best regards,\nNaveen".into(),
                    match_mode: SnippetMatchMode::ExactUtterance,
                },
            ],
            ..Default::default()
        };
        let pp = PostProcessor::new(cfg);

        let r1 = pp.process("We use tiny asr with postgres, book at my calendly.", "en", AppTone::Email);
        assert_eq!(r1.clean_text, "We use tinyasr with PostgreSQL, book at https://cal.com/naveen.");
        assert!(r1.dictionary_hits.contains(&"PostgreSQL".to_string()));
        assert!(r1.dictionary_hits.contains(&"tinyasr".to_string()));
        assert_eq!(r1.snippets_expanded, vec!["my calendly"]);

        let r2 = pp.process("Sign off.", "en", AppTone::Email);
        assert_eq!(r2.clean_text, "Best regards,\nNaveen");
    }

    #[test]
    fn infer_tone_detects_apps() {
        assert_eq!(AppTone::infer_from_app(Some("com.microsoft.VSCode"), None), AppTone::Code);
        assert_eq!(AppTone::infer_from_app(Some("com.tinyspeck.slackmacgap"), None), AppTone::Chat);
        assert_eq!(AppTone::infer_from_app(Some("com.apple.Terminal"), None), AppTone::Terminal);
        assert_eq!(AppTone::infer_from_app(None, Some("Inbox - Gmail")), AppTone::Email);
    }
}
