//! `murmur` CLI — offline model management, WAV/live-simulation transcription,
//! personal dictionary & snippet management, history, and latency benchmarking.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand};
use murmur_audio::{TARGET_SAMPLE_RATE, read_wav_file};
use murmur_engine::{DictationContext, DictationEvent, LanguageMode, MurmurConfig, MurmurEngine};
use murmur_models::{PackInstallStatus, TransferProgress};
use murmur_postprocess::{AppTone, DictionaryEntry, SnippetMatchMode, VoiceSnippet};

#[derive(Parser)]
#[command(
    name = "murmur",
    version,
    about = "Murmur — 100% offline multilingual voice dictation powered by tinyasr"
)]
struct Cli {
    /// Directory for unpacked model cache and SQLite database.
    #[arg(long, global = true)]
    data_dir: Option<PathBuf>,

    /// Local seed directory containing compressed .tzf.gz / core assets (defaults to ./models if present).
    #[arg(long, global = true)]
    seed_dir: Option<PathBuf>,

    /// Disable network model downloads (strict air-gapped offline mode).
    #[arg(long, global = true)]
    offline: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect, resolve, and prepare offline language packs.
    Models {
        #[command(subcommand)]
        action: ModelAction,
    },
    /// Transcribe a WAV file (full-context or simulated live streaming with auto-LID).
    Transcribe {
        /// Path to a PCM/float WAV file (any sample rate/channels).
        wav: PathBuf,
        /// Language code (`auto`, `en`, `ta`, `hi`, `hi-Deva`, `ja`, `ar-EG`, etc.).
        #[arg(long, default_value = "auto")]
        lang: String,
        /// Comma-separated candidate language codes when `--lang auto`.
        #[arg(long)]
        candidates: Option<String>,
        /// Simulate live 40 ms streaming chunks (including progressive tinylid switching).
        #[arg(long)]
        live: bool,
        /// Target app bundle ID / exe name for tone inference.
        #[arg(long)]
        app: Option<String>,
        /// Active window title for acoustic context biasing.
        #[arg(long)]
        title: Option<String>,
        /// Surrounding text context for acoustic biasing.
        #[arg(long)]
        context: Option<String>,
        /// Extra comma-separated bias phrases.
        #[arg(long)]
        bias: Option<String>,
        /// Explicit tone override (`general`, `chat`, `email`, `code`, `terminal`).
        #[arg(long)]
        tone: Option<String>,
        /// Skip Tier 1 post-processing cleanup.
        #[arg(long)]
        raw: bool,
        /// Emit structured JSON output.
        #[arg(long)]
        json: bool,
    },
    /// Benchmark model load, streaming latency, and full-context RTF on a WAV file.
    Bench {
        wav: PathBuf,
        #[arg(long, default_value = "auto")]
        lang: String,
        #[arg(long, default_value_t = 4)]
        beam: usize,
    },
    /// Manage personal dictionary words (used for acoustic biasing and canonical spelling).
    Dict {
        #[command(subcommand)]
        action: DictAction,
    },
    /// Manage voice snippets / macros.
    Snippet {
        #[command(subcommand)]
        action: SnippetAction,
    },
    /// Inspect saved dictation history and usage statistics.
    History {
        #[arg(long, default_value_t = 20)]
        limit: usize,
        #[arg(long)]
        search: Option<String>,
        #[arg(long)]
        stats: bool,
    },
    /// Toggle dictation on a running Murmur Desktop app (bind to any hotkey or foot pedal).
    Toggle,
    /// Start dictation on a running Murmur Desktop app.
    Start,
    /// Stop dictation and paste result on a running Murmur Desktop app.
    Stop,
    /// Cancel active dictation on a running Murmur Desktop app.
    Cancel,
    /// Query status of a running Murmur Desktop app.
    Status,
}

#[derive(Subcommand)]
enum ModelAction {
    /// List all 37 active ASR packs covering 75 languages.
    List {
        #[arg(long)]
        installed: bool,
    },
    /// Resolve any language tag/alias (e.g. `ta-IN`, `zh-TW`, `kmr`) to its pack and code.
    Resolve { code: String },
    /// Unpack/download and verify core assets + the pack for a language or pack ID.
    Prepare { target: String },
}

#[derive(Subcommand)]
enum DictAction {
    List,
    Add {
        canonical: String,
        #[arg(long = "alias")]
        aliases: Vec<String>,
        #[arg(long)]
        lang: Option<String>,
    },
    Remove { canonical: String },
}

#[derive(Subcommand)]
enum SnippetAction {
    List,
    Add {
        trigger: String,
        expansion: String,
        #[arg(long)]
        exact: bool,
    },
    Remove { trigger: String },
}

fn default_data_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.is_empty() {
            return PathBuf::from(xdg).join("murmur");
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".local/share/murmur");
    }
    PathBuf::from(".murmur")
}

fn build_engine(cli: &Cli, lang: &str, candidates: Option<&str>, beam: usize) -> Result<MurmurEngine, Box<dyn std::error::Error>> {
    let data_dir = cli.data_dir.clone().unwrap_or_else(default_data_dir);
    let mut cfg = MurmurConfig::new(data_dir.join("models"));
    cfg.db_path = Some(data_dir.join("murmur.db"));
    cfg.allow_model_download = !cli.offline;
    cfg.beam = beam;

    if let Some(ref seed) = cli.seed_dir {
        cfg.seed_dirs.push(seed.clone());
    } else {
        let local_models = PathBuf::from("models");
        if local_models.is_dir() {
            cfg.seed_dirs.push(local_models);
        }
    }

    cfg.language_mode = if lang.eq_ignore_ascii_case("auto") {
        let cands = candidates
            .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
            .unwrap_or_default();
        LanguageMode::Auto { candidates: cands }
    } else {
        LanguageMode::Fixed {
            language: lang.to_string(),
        }
    };

    Ok(MurmurEngine::new(cfg)?)
}

fn parse_tone(s: &str) -> Option<AppTone> {
    match s.to_lowercase().as_str() {
        "general" => Some(AppTone::General),
        "chat" => Some(AppTone::Chat),
        "email" => Some(AppTone::Email),
        "code" => Some(AppTone::Code),
        "terminal" => Some(AppTone::Terminal),
        _ => None,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match &cli.command {
        Commands::Models { action } => {
            let engine = build_engine(&cli, "auto", None, murmur_engine::DEFAULT_BEAM)?;
            let store = engine.models().store();
            let manifest = engine.manifest();

            match action {
                ModelAction::List { installed } => {
                    println!("{:<22} {:<6} {:<15} {:>8}  {}", "PACK ID", "FMT", "STATUS", "GZ SIZE", "LANGUAGES");
                    println!("{}", "-".repeat(86));
                    for p in &manifest.packs {
                        let st = store.pack_status(&p.id)?;
                        if *installed && st != PackInstallStatus::Installed {
                            continue;
                        }
                        let st_str = match st {
                            PackInstallStatus::Installed => "installed",
                            PackInstallStatus::SeededOffline => "seeded-offline",
                            PackInstallStatus::NotInstalled => "not-installed",
                        };
                        println!(
                            "{:<22} {:<6} {:<15} {:>6.1}M  {} ({})",
                            p.id,
                            p.format,
                            st_str,
                            p.gz_bytes as f64 / (1024.0 * 1024.0),
                            p.name,
                            p.languages.join(", ")
                        );
                    }
                }
                ModelAction::Resolve { code } => match manifest.resolve_language(code) {
                    Some(r) => {
                        let st = store.pack_status(&r.pack_id)?;
                        println!(
                            "{code} -> pack={} code={} name=\"{}\" status={:?}",
                            r.pack_id,
                            r.code,
                            manifest.language_display_name(&r.code),
                            st
                        );
                    }
                    None => {
                        eprintln!("Unknown language code: {code}");
                        std::process::exit(1);
                    }
                },
                ModelAction::Prepare { target } => {
                    let pack_id = if manifest.pack(target).is_some() {
                        target.clone()
                    } else if let Some(r) = manifest.resolve_language(target) {
                        r.pack_id
                    } else {
                        return Err(format!("Unknown pack or language: {target}").into());
                    };
                    let progress = |p: TransferProgress| {
                        let pct = if p.bytes_total > 0 {
                            (p.bytes_done as f64 / p.bytes_total as f64) * 100.0
                        } else {
                            100.0
                        };
                        eprint!("\r[{:?}] {}: {:.1}%   ", p.stage, p.asset_id, pct);
                    };
                    let core = store.ensure_core_assets(Some(&progress))?;
                    let asr = store.ensure_pack(&pack_id, Some(&progress))?;
                    eprintln!("\rReady:                                        ");
                    println!("  VAD:     {}", core.silero_vad.display());
                    println!("  TinyLID: {}", core.tinylid.display());
                    println!("  TinyPar: {}", core.tinypar.display());
                    println!("  ASR:     {}", asr.display());
                }
            }
        }

        Commands::Transcribe {
            wav,
            lang,
            candidates,
            live,
            app,
            title,
            context,
            bias,
            tone,
            raw,
            json,
        } => {
            let engine = build_engine(&cli, lang, candidates.as_deref(), murmur_engine::DEFAULT_BEAM)?;
            let ctx = DictationContext {
                app_id: app.clone(),
                window_title: title.clone(),
                surrounding_text: context.clone(),
                selected_text: None,
                tone_override: tone.as_deref().and_then(parse_tone),
                extra_bias_phrases: bias
                    .as_deref()
                    .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
                    .unwrap_or_default(),
                language_override: None,
                raw_mode: *raw,
            };

            let out = if *live {
                let audio = read_wav_file(wav)?;
                let show_live = !*json;
                let cb = Arc::new(move |ev: DictationEvent| {
                    if !show_live {
                        return;
                    }
                    match ev {
                        DictationEvent::LanguageSwitched { from, to, confidence, .. } => {
                            eprintln!("[LID switch] {from} -> {to} ({:.0}%)", confidence * 100.0);
                        }
                        DictationEvent::Partial { committed, open, tail } => {
                            eprintln!("[live] {committed} | {open} | {tail}");
                        }
                        _ => {}
                    }
                });
                let handle = engine.start_session(ctx, audio.sample_rate, audio.channels as usize, Some(cb))?;
                // Feed 40 ms chunks to match live microphone cadence.
                let chunk_frames = ((audio.sample_rate as usize) * 40 / 1000).max(1);
                let chunk_len = chunk_frames * audio.channels as usize;
                for ch in audio.samples.chunks(chunk_len) {
                    handle.push_f32(ch)?;
                }
                handle.finish()?
            } else {
                engine.transcribe_wav_file(wav, ctx)?
            };

            if *json {
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                println!("{}", out.clean_text);
                eprintln!(
                    "--- lang={} pack={} duration={:.2}s asr={}ms post={}ms rtf={:.3}x ({:.1}x realtime)",
                    out.language,
                    out.pack_id,
                    out.duration_ms as f64 / 1000.0,
                    out.asr_ms,
                    out.postprocess_ms,
                    out.rtf,
                    if out.rtf > 0.0 { 1.0 / out.rtf } else { 0.0 }
                );
            }
        }

        Commands::Bench { wav, lang, beam } => {
            let t_init = Instant::now();
            let engine = build_engine(&cli, lang, None, *beam)?;
            let audio = read_wav_file(wav)?;
            let pcm = audio.to_16khz_mono();
            let dur_s = pcm.len() as f64 / TARGET_SAMPLE_RATE as f64;
            let init_ms = t_init.elapsed().as_millis();

            let out_full = engine.transcribe_pcm_16khz(&pcm, DictationContext::default())?;
            let handle = engine.start_session(DictationContext::default(), TARGET_SAMPLE_RATE, 1, None)?;
            let t_live = Instant::now();
            for ch in pcm.chunks(640) {
                handle.push_f32(ch)?;
            }
            let out_live = handle.finish()?;
            let live_wall_ms = t_live.elapsed().as_millis();

            println!("Murmur Benchmark ({})", wav.display());
            println!("  Audio:      {:.2}s (orig {} Hz {}ch -> 16 kHz mono)", dur_s, audio.sample_rate, audio.channels);
            println!("  Init/Load:  {init_ms} ms");
            println!(
                "  Full Pass:  {} ms ASR + {} ms cleanup | RTF={:.3} ({:.1}x realtime) | lang={}",
                out_full.asr_ms,
                out_full.postprocess_ms,
                out_full.rtf,
                if out_full.rtf > 0.0 { 1.0 / out_full.rtf } else { 0.0 },
                out_full.language
            );
            println!(
                "  Live Pass:  {} ms wall ({} ms ASR) | lang={} switched={}",
                live_wall_ms, out_live.asr_ms, out_live.language, out_live.language_switched
            );
            println!("  Text:       {}", out_full.clean_text);
        }

        Commands::Dict { action } => {
            let engine = build_engine(&cli, "auto", None, murmur_engine::DEFAULT_BEAM)?;
            match action {
                DictAction::List => {
                    for e in engine.store().list_dictionary()? {
                        println!(
                            "{:<24} lang={:<6} aliases=[{}]",
                            e.canonical,
                            e.language.as_deref().unwrap_or("*"),
                            e.aliases.join(", ")
                        );
                    }
                }
                DictAction::Add { canonical, aliases, lang } => {
                    engine.store().upsert_dictionary_entry(&DictionaryEntry {
                        canonical: canonical.clone(),
                        aliases: aliases.clone(),
                        language: lang.clone(),
                        boost: 0.0,
                    })?;
                    println!("Saved dictionary entry: {canonical}");
                }
                DictAction::Remove { canonical } => {
                    let removed = engine.store().delete_dictionary_entry(canonical)?;
                    println!("{}", if removed { "Removed." } else { "Not found." });
                }
            }
        }

        Commands::Snippet { action } => {
            let engine = build_engine(&cli, "auto", None, murmur_engine::DEFAULT_BEAM)?;
            match action {
                SnippetAction::List => {
                    for s in engine.store().list_snippets()? {
                        println!("{:?}  \"{}\" => {:?}", s.match_mode, s.trigger, s.expansion);
                    }
                }
                SnippetAction::Add {
                    trigger,
                    expansion,
                    exact,
                } => {
                    engine.store().upsert_snippet(&VoiceSnippet {
                        trigger: trigger.clone(),
                        expansion: expansion.clone(),
                        match_mode: if *exact {
                            SnippetMatchMode::ExactUtterance
                        } else {
                            SnippetMatchMode::Inline
                        },
                    })?;
                    println!("Saved snippet: \"{trigger}\"");
                }
                SnippetAction::Remove { trigger } => {
                    let removed = engine.store().delete_snippet(trigger)?;
                    println!("{}", if removed { "Removed." } else { "Not found." });
                }
            }
        }

        Commands::History { limit, search, stats } => {
            let engine = build_engine(&cli, "auto", None, murmur_engine::DEFAULT_BEAM)?;
            if *stats {
                let s = engine.store().stats()?;
                println!("Total dictations: {}", s.total_dictations);
                println!("Total words:      {}", s.total_words);
                println!("Total audio:      {:.1}s", s.total_duration_ms as f64 / 1000.0);
                println!("Average WPM:      {:.1}", s.average_wpm);
                if !s.top_languages.is_empty() {
                    println!("Top languages:    {:?}", s.top_languages);
                }
            } else {
                let items = match search {
                    Some(q) => engine.store().search_history(q, *limit)?,
                    None => engine.store().list_history(*limit, 0)?,
                };
                for h in items {
                    println!("#{} [{} | {}ms] {}", h.id, h.language, h.duration_ms, h.clean_text);
                }
            }
        }

        Commands::Toggle | Commands::Start | Commands::Stop | Commands::Cancel | Commands::Status => {
            use murmur_desktop_os::ipc::{ControlCommand, default_ipc_endpoint, send_control_command};
            let cmd = match cli.command {
                Commands::Toggle => ControlCommand::Toggle,
                Commands::Start => ControlCommand::Start,
                Commands::Stop => ControlCommand::Stop,
                Commands::Cancel => ControlCommand::Cancel,
                Commands::Status => ControlCommand::Status,
                _ => unreachable!(),
            };
            let ep = default_ipc_endpoint();
            let resp = send_control_command(&ep, cmd)?;
            println!("[{}] {}", resp.state, resp.message);
            if !resp.ok {
                std::process::exit(1);
            }
        }
    }

    Ok(())
}
