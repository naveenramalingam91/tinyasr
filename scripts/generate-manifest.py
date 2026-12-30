#!/usr/bin/env python3
"""Generate models/manifest.json from the local tinyasr models/ directory.

Reads authoritative language codes and format versions directly from each .tzf.gz
binary header and computes both compressed (.gz) and uncompressed SHA-256 hashes
and byte sizes for verified offline caching.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
OUTPUT_PATH = MODELS_DIR / "manifest.json"
DEFAULT_BASE_URL = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"

# Deprecated legacy packs superseded by newer TZF7 packs
DEPRECATED_PACKS = {"en-fa.tzf.gz"}

PACK_TITLES = {
    "en-ru-uk": "English, Russian, Ukrainian",
    "en-es-it-pt": "Spanish, Italian, Portuguese",
    "fr-de": "French, German",
    "hi-mr-ur": "Hindi, Marathi, Urdu",
    "ta-te-kn-ml": "Tamil, Telugu, Kannada, Malayalam",
    "gu-bn-pa-si-or-as": "Gujarati, Bengali, Punjabi, Sinhala, Odia, Assamese",
    "bn": "Bengali (Dedicated)",
    "zh": "Chinese (Simplified, Traditional)",
    "yue": "Cantonese",
    "ja": "Japanese (Standard, Hiragana, Katakana)",
    "ko": "Korean",
    "ar": "Arabic (Standard + 11 Dialects)",
    "fa": "Persian",
    "he": "Hebrew",
    "tr-az": "Turkish, Azerbaijani",
    "id-ms": "Indonesian, Malay",
    "vi": "Vietnamese",
    "th-lo": "Thai, Lao",
    "my": "Burmese",
    "en-km": "Khmer",
    "pl-cs-sk": "Polish, Czech, Slovak",
    "bg-sr-hr-bs-sl-mk": "Bulgarian, Serbian, Croatian, Bosnian, Slovenian, Macedonian",
    "nl-sv-no-da-is-af": "Dutch, Swedish, Norwegian, Danish, Icelandic, Afrikaans",
    "hu-fi-et": "Hungarian, Finnish, Estonian",
    "ro-sq": "Romanian, Albanian",
    "el": "Greek",
    "lt-lv": "Lithuanian, Latvian",
    "be": "Belarusian",
    "ka-hy": "Georgian, Armenian",
    "kk-ky": "Kazakh, Kyrgyz",
    "uz": "Uzbek",
    "ku": "Kurdish (Kurmanji, Sorani)",
    "tt-ba": "Tatar, Bashkir",
    "mn": "Mongolian",
    "tg": "Tajik",
    "tk": "Turkmen",
    "am": "Amharic",
}

LANGUAGE_NAMES = {
    "en": "English",
    "ru": "Russian (Русский)",
    "uk": "Ukrainian (Українська)",
    "es": "Spanish (Español)",
    "it": "Italian (Italiano)",
    "pt": "Portuguese (Português)",
    "fr": "French (Français)",
    "de": "German (Deutsch)",
    "hi": "Hindi (हिन्दी)",
    "hi-Deva": "Hindi — Pure Devanagari",
    "mr": "Marathi (मराठी)",
    "mr-Deva": "Marathi — Pure Devanagari",
    "ur": "Urdu (اردو)",
    "ta": "Tamil (தமிழ்)",
    "te": "Telugu (తెలుగు)",
    "kn": "Kannada (ಕನ್ನಡ)",
    "ml": "Malayalam (മലയാളം)",
    "gu": "Gujarati (ગુજરાતી)",
    "bn": "Bengali (বাংলা)",
    "pa": "Punjabi (ਪੰਜਾਬੀ)",
    "si": "Sinhala (සිංහල)",
    "or": "Odia (ଓଡ଼ିଆ)",
    "as": "Assamese (অসমীয়া)",
    "zh-Hans": "Chinese — Simplified (简体中文)",
    "zh-Hant": "Chinese — Traditional (繁體中文)",
    "yue": "Cantonese (廣東話)",
    "ja": "Japanese (日本語)",
    "ja-Hira": "Japanese — Hiragana",
    "ja-Kana": "Japanese — Katakana",
    "ko": "Korean (한국어)",
    "ar": "Arabic — Standard (العربية)",
    "ar-EG": "Arabic — Egyptian",
    "ar-Levantine": "Arabic — Levantine",
    "ar-Gulf": "Arabic — Gulf",
    "ar-IQ": "Arabic — Iraqi",
    "ar-MA": "Arabic — Moroccan",
    "ar-DZ": "Arabic — Algerian",
    "ar-TN": "Arabic — Tunisian",
    "ar-LY": "Arabic — Libyan",
    "ar-SD": "Arabic — Sudanese",
    "ar-YE": "Arabic — Yemeni",
    "ar-MR": "Arabic — Mauritanian",
    "fa": "Persian (فارسی)",
    "he": "Hebrew (עברית)",
    "tr": "Turkish (Türkçe)",
    "az": "Azerbaijani (Azərbaycan dili)",
    "id": "Indonesian (Bahasa Indonesia)",
    "ms": "Malay (Bahasa Melayu)",
    "vi": "Vietnamese (Tiếng Việt)",
    "th": "Thai (ไทย)",
    "lo": "Lao (ລາວ)",
    "my": "Burmese (မြန်မာ)",
    "km": "Khmer (ខ្មែរ)",
    "pl": "Polish (Polski)",
    "cs": "Czech (Čeština)",
    "sk": "Slovak (Slovenčina)",
    "bg": "Bulgarian (Български)",
    "sr": "Serbian — Cyrillic (Српски)",
    "sr_latn": "Serbian — Latin (Srpski)",
    "hr": "Croatian (Hrvatski)",
    "bs": "Bosnian (Bosanski)",
    "sl": "Slovenian (Slovenščina)",
    "mk": "Macedonian (Македонски)",
    "nl": "Dutch (Nederlands)",
    "sv": "Swedish (Svenska)",
    "no-Bokmål": "Norwegian — Bokmål",
    "no-Nynorsk": "Norwegian — Nynorsk",
    "da": "Danish (Dansk)",
    "is": "Icelandic (Íslenska)",
    "af": "Afrikaans",
    "hu": "Hungarian (Magyar)",
    "fi": "Finnish (Suomi)",
    "et": "Estonian (Eesti)",
    "ro": "Romanian (Română)",
    "sq": "Albanian (Shqip)",
    "el": "Greek (Ελληνικά)",
    "lt": "Lithuanian (Lietuvių)",
    "lv": "Latvian (Latviešu)",
    "be": "Belarusian (Беларуская)",
    "ka": "Georgian (ქართული)",
    "hy": "Armenian (Հայերեն)",
    "kk": "Kazakh (Қазақша)",
    "ky": "Kyrgyz (Кыргызча)",
    "uz-Latn": "Uzbek — Latin (Oʻzbekcha)",
    "uz-Latin-Russian": "Uzbek — Latin + Russian",
    "uz-Cyrl": "Uzbek — Cyrillic (Ўзбекча)",
    "ku-Kurmanji": "Kurdish — Kurmanji (Kurmancî)",
    "ku-Sorani": "Kurdish — Sorani (کوردیی ناوەندی)",
    "tt": "Tatar (Татарча)",
    "ba": "Bashkir (Башҡортса)",
    "mn": "Mongolian (Монгол)",
    "tg": "Tajik (Тоҷикӣ)",
    "tk": "Turkmen (Türkmençe)",
    "am": "Amharic (አማርኛ)",
}

# Preferred pack when a language appears in more than one pack.
PREFERRED_PACK_FOR_LANG = {
    "en": "en-ru-uk",
    "bn": "bn",
}

# Aliases emitted by tinylid or standard BCP-47 tags -> canonical model language code.
LID_ALIASES = {
    "zh": ("zh", "zh-Hans"),
    "uz": ("uz", "uz-Latn"),
    "no": ("nl-sv-no-da-is-af", "no-Bokmål"),
    "nb": ("nl-sv-no-da-is-af", "no-Bokmål"),
    "nn": ("nl-sv-no-da-is-af", "no-Nynorsk"),
    "ku": ("ku", "ku-Kurmanji"),
    "kmr": ("ku", "ku-Kurmanji"),
    "ckb": ("ku", "ku-Sorani"),
    "sr-latn": ("bg-sr-hr-bs-sl-mk", "sr_latn"),
}


def inspect_gz_file(path: Path) -> tuple[int, str, int, str]:
    """Return (gz_bytes, gz_sha256, raw_bytes, raw_sha256)."""
    gz_hash = hashlib.sha256()
    gz_size = 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            gz_size += len(chunk)
            gz_hash.update(chunk)

    raw_hash = hashlib.sha256()
    raw_size = 0
    with gzip.open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            raw_size += len(chunk)
            raw_hash.update(chunk)

    return gz_size, gz_hash.hexdigest(), raw_size, raw_hash.hexdigest()


def parse_tzf_header(path: Path) -> tuple[str, list[str]]:
    """Parse TZF magic and ordered lang.N codes directly from a .tzf.gz file."""
    with gzip.open(path, "rb") as f:
        magic = f.read(4).decode("ascii")
        (n_cfg,) = struct.unpack("<I", f.read(4))
        for _ in range(n_cfg):
            (klen,) = struct.unpack("<H", f.read(2))
            f.read(klen + 4)
        langs: list[str] = []
        if magic >= "TZF3":
            (n_txt,) = struct.unpack("<I", f.read(4))
            text: dict[str, str] = {}
            for _ in range(n_txt):
                (klen,) = struct.unpack("<H", f.read(2))
                k = f.read(klen).decode("utf-8")
                (vlen,) = struct.unpack("<H", f.read(2))
                v = f.read(vlen).decode("utf-8")
                text[k] = v
            i = 0
            while f"lang.{i}" in text:
                langs.append(text[f"lang.{i}"])
                i += 1
        return magic, langs


def main() -> None:
    core_specs = [
        ("silero_vad", "silero_vad.onnx.gz", "Silero VAD v5/v6 voice activity detector"),
        ("tinylid", "tinylid.bin.gz", "TinyLID 78-language spoken language identifier"),
        ("tinypar", "tinypar.tpar.gz", "TinyPar automatic paragraph and line-break formatter"),
    ]
    core_assets = {}
    for key, gz_name, desc in core_specs:
        p = MODELS_DIR / gz_name
        gz_bytes, gz_sha, raw_bytes, raw_sha = inspect_gz_file(p)
        core_assets[key] = {
            "id": key,
            "description": desc,
            "file": gz_name[:-3],
            "gz_file": gz_name,
            "gz_bytes": gz_bytes,
            "raw_bytes": raw_bytes,
            "gz_sha256": gz_sha,
            "raw_sha256": raw_sha,
        }

    packs = []
    routing: dict[str, dict[str, str]] = {}

    for p in sorted(MODELS_DIR.glob("*.tzf.gz")):
        if p.name in DEPRECATED_PACKS:
            continue
        pack_id = p.name[:-7]  # strip ".tzf.gz"
        fmt, langs = parse_tzf_header(p)
        gz_bytes, gz_sha, raw_bytes, raw_sha = inspect_gz_file(p)

        primary_langs = [
            lang
            for lang in langs
            if PREFERRED_PACK_FOR_LANG.get(lang, pack_id) == pack_id
        ]

        packs.append(
            {
                "id": pack_id,
                "name": PACK_TITLES.get(pack_id, pack_id),
                "file": p.name[:-3],
                "gz_file": p.name,
                "format": fmt,
                "languages": langs,
                "primary_languages": primary_langs,
                "gz_bytes": gz_bytes,
                "raw_bytes": raw_bytes,
                "gz_sha256": gz_sha,
                "raw_sha256": raw_sha,
                "approx_ram_mib": 40,
            }
        )

        for lang in primary_langs:
            routing[lang.lower()] = {"pack_id": pack_id, "code": lang}

    for alias, (pack_id, code) in LID_ALIASES.items():
        routing[alias.lower()] = {"pack_id": pack_id, "code": code}

    # Ensure deterministic sort for routing & language names
    routing = dict(sorted(routing.items()))
    language_names = dict(sorted(LANGUAGE_NAMES.items()))

    manifest = {
        "schema_version": 1,
        "tinyasr_api_version": 10,
        "default_base_url": DEFAULT_BASE_URL,
        "core_assets": core_assets,
        "packs": packs,
        "language_routing": routing,
        "language_names": language_names,
    }

    OUTPUT_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Wrote {OUTPUT_PATH.relative_to(ROOT)}: "
        f"{len(core_assets)} core assets, {len(packs)} active ASR packs, "
        f"{len(routing)} routed language/variant codes."
    )


if __name__ == "__main__":
    main()
