"""\
📚 Vocab App — Anki TSV Generator (Google Sheets edition)

Tabs: Add | Vocabulary | Generate
Front: English example sentence with the target vocabulary highlighted in orange.
Back: dashed divider, POS, IPA, short meaning, and Indonesian translation (English sentence is not repeated).
Output: UTF-8 tab-separated .txt file for Anki Basic note type.

Required Streamlit secrets:
  GEMINI_API_KEY = "..."
  SPREADSHEET_ID = "..."
  [gcp_service_account]
  ... service-account JSON fields ...

Optional secret:
  GEMINI_MODEL = "gemini-3.5-flash-lite"
"""

from __future__ import annotations

import html
import json
import re
import time
from datetime import datetime
from typing import Any

import gspread
import pandas as pd
import streamlit as st
from google import genai
from google.oauth2.service_account import Credentials


# ─── Configuration ──────────────────────────────────────────────────────────
st.set_page_config(page_title="📚 Vocab App", layout="centered", page_icon="📚")

COLUMNS = ["vocab", "phrase", "status"]
BATCH_SIZE = 10
MAX_RETRIES = 3
ORANGE = "#E67E22"

try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    SPREADSHEET_ID = st.secrets["SPREADSHEET_ID"]
    GCP_INFO = st.secrets["gcp_service_account"]
    MODEL_NAME = str(st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash-lite"))
except Exception as exc:
    st.error(f"Konfigurasi Secrets tidak lengkap atau tidak bisa dibaca: {exc}. Periksa `.streamlit/secrets.toml`.")
    st.stop()


# ─── Google Sheets ───────────────────────────────────────────────────────────
@st.cache_resource
def get_sheet():
    credentials = Credentials.from_service_account_info(
        dict(GCP_INFO),
        scopes=[
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive",
        ],
    )
    client = gspread.authorize(credentials)
    return client.open_by_key(SPREADSHEET_ID).worksheet("vocabulary")


def _clean_vocab_df(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the three app columns and remove duplicate vocabulary items."""
    clean = df.reindex(columns=COLUMNS).copy()
    for column in COLUMNS:
        clean[column] = clean[column].fillna("").astype(str).str.strip()

    clean["vocab"] = clean["vocab"].str.lower()
    clean["status"] = clean["status"].str.title()
    clean.loc[~clean["status"].isin(["New", "Done"]), "status"] = "New"
    clean = clean[clean["vocab"].str.len() > 0].copy()
    clean["_key"] = clean["vocab"].str.casefold()
    clean = clean.drop_duplicates("_key", keep="last").drop(columns="_key")
    return clean.sort_values("vocab", ignore_index=True)


@st.cache_data(ttl=300)
def load_vocab() -> pd.DataFrame:
    try:
        sheet = get_sheet()
        headers = [str(value).strip().lower() for value in sheet.row_values(1)]

        if not headers:
            sheet.update([COLUMNS], "A1", value_input_option="RAW")
        elif headers[:3] != COLUMNS:
            raise ValueError(
                "Header worksheet 'vocabulary' harus dimulai dengan kolom: "
                "vocab, phrase, status. Data di worksheet tidak diubah."
            )

        rows = sheet.get_all_records(default_blank="")
        if not rows:
            return pd.DataFrame(columns=COLUMNS)
        records_df = pd.DataFrame(rows)
        records_df.columns = [str(column).strip().lower() for column in records_df.columns]
        return _clean_vocab_df(records_df)
    except Exception as exc:
        st.error(f"Tidak bisa memuat Google Sheets: {exc}")
        st.stop()


def save_vocab(df: pd.DataFrame) -> pd.DataFrame:
    """Save only A:C; preserve unrelated columns and clear obsolete rows safely."""
    clean = _clean_vocab_df(df)
    sheet = get_sheet()
    old_last_row = len(sheet.get("A:C"))
    values = [COLUMNS] + clean.astype(str).values.tolist()
    target_rows = max(old_last_row, len(values))
    # Grow the worksheet if the vocabulary outgrows the default row capacity.
    if target_rows > sheet.row_count:
        sheet.resize(rows=target_rows)
    # Empty strings clear obsolete cells in the same API request.
    values.extend([["", "", ""] for _ in range(target_rows - len(values))])
    try:
        sheet.update(values, "A1", value_input_option="RAW")
    finally:
        # Avoid stale cached data if a write fails or partially reaches Google.
        load_vocab.clear()
    return clean


# ─── Gemini ──────────────────────────────────────────────────────────────────
@st.cache_resource
def get_gemini_client():
    return genai.Client(api_key=GEMINI_API_KEY)


gemini_client = get_gemini_client()


# ─── AI instructions and validation ──────────────────────────────────────────
_PROMPT = """Kamu adalah kamus Inggris–Indonesia yang teliti untuk penutur asli Indonesia.
Buat SATU hasil untuk setiap item input. Jangan menambah atau menghilangkan item.

KETEPATAN MAKNA:
- Gunakan phrase sebagai konteks untuk menentukan arti vocab.
- Jika phrase kosong, buat satu kalimat Inggris pendek dengan konteks yang cukup.
- Jangan mengarang arti untuk kata yang tidak dikenali, kemungkinan salah eja, nama diri,
  atau istilah yang konteksnya tidak cukup. Tandai needs_review=true dan jelaskan alasannya.
- Jangan menyimpulkan makna hanya dari kemiripan ejaan.
- Gunakan terjemahan Indonesia yang lazim, natural, dan sesuai konteks; hindari bahasa kuno
  atau terlalu baku. Gunakan frasa pendek jika satu kata tidak cukup.

PRONUNCIATION:
- Gunakan IPA sesuai aksen yang diminta: {accent}.
- Jangan mencampur simbol atau pelafalan British dan American dalam satu hasil.

PART OF SPEECH:
- Berikan kelas kata yang paling tepat.
- Untuk ungkapan, gunakan label yang informatif seperti Phrasal Verb, Idiom, atau Expression
  bila lebih tepat daripada sekadar Verb atau Noun.

ATURAN phrase_id:
- Terjemahkan phrase_en secara natural, bukan kata demi kata.
- Gunakan padanan vocab yang sama dengan field translation.
- Bungkus HANYA satu kata/frasa Indonesia yang menerjemahkan vocab dengan [[ ]] dan [[ ]].
- Tepat SATU pasang penanda. Jangan masukkan tanda baca ke dalam penanda.
- Jika kata yang sama muncul dua kali, tandai hanya kemunculan yang menerjemahkan vocab.

FORMAT FIELD:
- vocab: salin persis dari input.
- part_of_speech: kelas kata.
- pronunciation_ipa: notasi IPA.
- translation: arti utama dalam Bahasa Indonesia, sekitar 1–4 kata.
- phrase_en: salin phrase input secara persis bila tidak kosong; jika kosong, buat contoh baru.
- phrase_id: terjemahan natural dari phrase_en dengan tepat satu pasang [[ ]].
- bold_word: isi penanda [[ ]] tanpa tanda kurung siku.
- needs_review: true jika ejaan, identitas kata, atau maknanya tidak cukup pasti; selain itu false.
- review_note: alasan singkat jika needs_review=true; selain itu string kosong.

Jangan sertakan HTML, Markdown, atau komentar di luar JSON.

INPUT JSON:
{batch}
"""


def _parse_json(text: str | None) -> Any:
    if not text:
        return None
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip(), flags=re.I)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start >= 0 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                return None
    return None


def _normal_key(value: Any) -> str:
    return str(value or "").strip().casefold()


def _as_bool(value: Any) -> bool:
    """Interpret JSON booleans safely; bool("false") must not become True."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "1", "yes", "ya"}
    return False


def _validate_batch(parsed: Any, batch: list[dict[str, str]]) -> tuple[list[dict], list[dict]]:
    """Validate each returned note independently; invalid notes remain New."""
    if not isinstance(parsed, list):
        raise ValueError("Respons Gemini bukan JSON array.")
    if len(parsed) != len(batch):
        raise ValueError(f"Jumlah hasil tidak sesuai (input {len(batch)}, hasil {len(parsed)}).")

    expected = {_normal_key(item["vocab"]): item for item in batch}
    if len(expected) != len(batch):
        raise ValueError("Daftar input berisi vocabulary duplikat.")

    received: set[str] = set()
    successful: list[dict] = []
    flagged: list[dict] = []

    def reject(source: dict[str, str], reason: str) -> None:
        flagged.append({"vocab": source["vocab"], "phrase": source["phrase"], "reason": reason})

    required = ["part_of_speech", "pronunciation_ipa", "translation", "phrase_en", "phrase_id"]
    for raw in parsed:
        if not isinstance(raw, dict):
            raise ValueError("Ada item hasil yang bukan objek JSON.")
        key = _normal_key(raw.get("vocab"))
        if key not in expected:
            raise ValueError(f"Gemini mengembalikan vocab yang tidak diminta: {raw.get('vocab')!r}.")
        if key in received:
            raise ValueError(f"Gemini menggandakan hasil untuk: {raw.get('vocab')}.")
        received.add(key)

        source = expected[key]
        item = dict(raw)
        item["vocab"] = source["vocab"]
        if _as_bool(item.get("needs_review", False)):
            reject(source, str(item.get("review_note") or "AI menandai kata ini perlu diperiksa."))
            continue

        missing = [field for field in required if not str(item.get(field, "")).strip()]
        if missing:
            reject(source, "Field wajib kosong: " + ", ".join(missing))
            continue

        phrase_en = str(item["phrase_en"]).strip()
        if source["phrase"]:
            phrase_en = source["phrase"]  # Preserve the user's exact example.
        if not _find_vocab_match(phrase_en, source["vocab"]):
            reject(source, "Vocabulary tidak ditemukan sebagai kata/frasa utuh di kalimat Inggris.")
            continue

        ipa = str(item["pronunciation_ipa"]).strip()
        if not re.fullmatch(r"/[^/\r\n]+/", ipa):
            reject(source, "Format IPA tidak valid; gunakan notasi di antara garis miring, misalnya /ˈwɜːd/.")
            continue

        phrase_id = str(item["phrase_id"]).strip()
        markers = list(re.finditer(r"\[\[(.+?)\]\]", phrase_id, flags=re.S))
        if phrase_id.count("[[") != 1 or phrase_id.count("]]" ) != 1 or len(markers) != 1:
            reject(source, "Terjemahan harus memiliki tepat satu pasang penanda [[ ]].")
            continue
        marked_word = markers[0].group(1).strip()
        if not marked_word.strip(_EDGE) or len(marked_word.split()) > 6:
            reject(source, "Penanda terjemahan kosong atau terlalu panjang.")
            continue

        item["bold_word"] = marked_word
        item["phrase_id"] = phrase_id
        item["phrase_en"] = phrase_en
        item["phrase"] = phrase_en
        item["part_of_speech"] = str(item["part_of_speech"]).strip()
        item["pronunciation_ipa"] = ipa
        item["translation"] = str(item["translation"]).strip()
        successful.append(item)

    if received != set(expected):
        missing = sorted(set(expected) - received)
        raise ValueError("Hasil tidak memuat semua vocab: " + ", ".join(missing))

    order = {_normal_key(item["vocab"]): index for index, item in enumerate(batch)}
    successful.sort(key=lambda item: order[_normal_key(item["vocab"])])
    flagged.sort(key=lambda item: order[_normal_key(item["vocab"])])
    return successful, flagged



def generate_cards(
    vocab_phrase_list: list[list[str]],
    ipa_accent: str,
    batch_size: int = BATCH_SIZE,
) -> dict[str, list[dict]]:
    """Generate only validated cards. Failed/review items remain New in the sheet."""
    result: dict[str, list[dict]] = {"success": [], "failed": []}
    batches = [
        vocab_phrase_list[index : index + batch_size]
        for index in range(0, len(vocab_phrase_list), batch_size)
    ]
    progress = st.progress(0.0)
    status = st.empty()

    for batch_index, batch_values in enumerate(batches):
        batch = [
            {"vocab": str(word).strip(), "phrase": str(phrase or "").strip()}
            for word, phrase in batch_values
        ]
        names = ", ".join(item["vocab"] for item in batch)
        status.info(f"⏳ Batch {batch_index + 1}/{len(batches)} — {names}")
        prompt = _PROMPT.format(
            accent=ipa_accent,
            batch=json.dumps(batch, ensure_ascii=False),
        )

        validated = False
        last_error = "Gemini tidak mengembalikan hasil yang valid."
        for attempt in range(MAX_RETRIES):
            try:
                response = gemini_client.models.generate_content(
                    model=MODEL_NAME,
                    contents=prompt,
                    config={
                        "response_mime_type": "application/json",
                        "max_output_tokens": 8192,
                    },
                )
                parsed = _parse_json(getattr(response, "text", None))
                good_items, flagged_items = _validate_batch(parsed, batch)
                result["success"].extend(good_items)
                result["failed"].extend(flagged_items)
                validated = True
                break
            except Exception as exc:
                last_error = str(exc).splitlines()[0][:240] or last_error
                error_text = str(exc).lower()
                is_rate_limit = any(token in error_text for token in ("429", "resource_exhausted", "quota"))
                if attempt < MAX_RETRIES - 1:
                    time.sleep((15 + attempt * 10) if is_rate_limit else 2)

        if not validated:
            for item in batch:
                result["failed"].append({
                    "vocab": item["vocab"],
                    "phrase": item["phrase"],
                    "reason": f"Gagal diproses setelah {MAX_RETRIES} percobaan. {last_error}",
                })

        progress.progress((batch_index + 1) / max(1, len(batches)))
        if batch_index < len(batches) - 1:
            time.sleep(1)

    progress.empty()
    status.empty()
    return result


# ─── Build safe Anki HTML ────────────────────────────────────────────────────
_MARK_RE = re.compile(r"\[\[(.+?)\]\]", re.S)
_EDGE = " \t\n.,;:!?\"'“”‘’()…—"


def _word_inflections(word: str) -> set[str]:
    """Return conservative common inflections of a single English word."""
    word = (word or "").strip()
    if not word:
        return set()
    forms = {word}
    forms.update(word + suffix for suffix in ("s", "es", "ed", "ing", "er", "est", "ly"))
    if len(word) > 1 and word.endswith("e"):
        stem = word[:-1]
        forms.update(stem + suffix for suffix in ("d", "r", "ing", "able"))
    if len(word) > 1 and word.endswith("y"):
        stem = word[:-1]
        forms.update(stem + suffix for suffix in ("ies", "ied", "ier", "iest"))
    if len(word) > 2 and word[-1].isalpha() and word[-1] not in "aeiouwxy" and word[-2] in "aeiou":
        doubled = word + word[-1]
        forms.update(doubled + suffix for suffix in ("ed", "ing", "er", "est"))
    return forms


def _find_vocab_match(text: str, vocab: str):
    """Find exact vocabulary or conservative inflection; never match inside a word."""
    text = text or ""
    vocab = (vocab or "").strip()
    if not text or not vocab:
        return None
    parts = vocab.split()
    exact_core = r"\s+".join(re.escape(part) for part in parts)
    exact = re.search(rf"(?<!\w){exact_core}(?!\w)", text, flags=re.I)
    if exact:
        return exact

    if len(parts) == 1:
        patterns = [re.escape(form) for form in _word_inflections(parts[0])]
    else:
        # For expressions, permit grammatical inflection of the first or last word.
        patterns = []
        for index in {0, len(parts) - 1}:
            for form in _word_inflections(parts[index]):
                changed = parts.copy()
                changed[index] = form
                patterns.append(r"\s+".join(re.escape(part) for part in changed))

    for pattern in sorted(set(patterns), key=len, reverse=True):
        match = re.search(rf"(?<!\w){pattern}(?!\w)", text, flags=re.I)
        if match:
            return match
    return None


def _highlight_html(text: str, start: int, end: int) -> str:
    safe_before = html.escape(text[:start])
    safe_word = html.escape(text[start:end])
    safe_after = html.escape(text[end:])
    return (
        f'{safe_before}<b><span style="color:{ORANGE};">{safe_word}</span></b>{safe_after}'
    )


def build_front(note: dict) -> str:
    vocab = str(note.get("vocab", "")).strip()
    phrase = str(note.get("phrase") or note.get("phrase_en") or "").strip()
    if not phrase:
        phrase = vocab
    match = _find_vocab_match(phrase, vocab)
    if match:
        return _highlight_html(phrase, match.start(), match.end())
    return html.escape(phrase)


def _bold_translation(phrase_id: str, bold_word: str = "") -> str:
    """Escape all AI text and bold only the single phrase marked with [[ ]]."""
    text = str(phrase_id or "").strip()
    if not text:
        return ""

    markers = list(_MARK_RE.finditer(text))
    if len(markers) == 1:
        marker = markers[0]
        inner = marker.group(1)
        core = inner.strip(_EDGE)
        if core:
            leading = inner[: len(inner) - len(inner.lstrip(_EDGE))]
            trailing = inner[len(leading) + len(core) :]
            before = html.escape(text[: marker.start()])
            middle = (
                html.escape(leading)
                + f'<b><span style="color:{ORANGE};">{html.escape(core)}</span></b>'
                + html.escape(trailing)
            )
            after = html.escape(text[marker.end() :])
            return before + middle + after

    # Fallback: exact phrase match only; safer to leave unbolded than guess.
    plain = text.replace("[[", "").replace("]]", "")
    word = str(bold_word or "").strip(_EDGE)
    if word:
        match = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", plain, flags=re.I)
        if match:
            return _highlight_html(plain, match.start(), match.end())
    return html.escape(plain)


def _back_sentence(note: dict) -> str:
    return _bold_translation(note.get("phrase_id", ""), note.get("bold_word", ""))


def _bold_missing(notes: list[dict]) -> list[str]:
    missing = []
    for note in notes:
        sentence = _back_sentence(note)
        if "<b><span" not in sentence:
            missing.append(str(note.get("vocab", "?")))
    return missing


def _front_missing(notes: list[dict]) -> list[str]:
    return [
        str(note.get("vocab", "?"))
        for note in notes
        if not _find_vocab_match(
            str(note.get("phrase") or note.get("phrase_en") or ""),
            str(note.get("vocab", "")),
        )
    ]


def build_back(note: dict) -> str:
    """Build the answer side without repeating the English sentence from Front.

    Block elements with margins create clear blank space on Anki Desktop and AnkiDroid.
    The dashed rule remains as a visual divider between the two sides of the card.
    """
    pos = str(note.get("part_of_speech", "")).strip()
    ipa = str(note.get("pronunciation_ipa", "")).strip()
    meaning = str(note.get("translation", "")).strip()
    translated_sentence = _back_sentence(note)

    parts: list[str] = [
        '<hr style="border:0;border-top:1px dashed #999;margin:0.35em 0 1.25em 0;">'
    ]

    meta = " · ".join(part for part in [pos, ipa] if part)
    if meta:
        parts.append(
            '<div style="margin:0 0 1.15em 0;line-height:1.5;">'
            f"<b>{html.escape(meta)}</b></div>"
        )
    if meaning:
        parts.append(
            '<div style="margin:0 0 1.35em 0;line-height:1.5;">'
            f"<b>Meaning:</b> {html.escape(meaning)}</div>"
        )
    if translated_sentence:
        parts.append(
            '<div style="margin:0.15em 0 0 0;line-height:1.65;">'
            f"{translated_sentence}</div>"
        )

    return "\n".join(parts)


def create_anki_tsv(notes: list[dict]) -> bytes:
    lines = ["#separator:tab", "#html:true", "#columns:Front\tBack"]
    for note in notes:
        front = build_front(note).replace("\r", " ").replace("\n", " ").replace("\t", " ")
        back = build_back(note).replace("\r", " ").replace("\n", " ").replace("\t", " ")
        lines.append(f"{front}\t{back}")
    return ("\n".join(lines) + "\n").encode("utf-8")


# ─── Session state ───────────────────────────────────────────────────────────
# Load from Sheets only once per session. External edits are fetched with the
# explicit Refresh button below; do not call load_vocab() inside setdefault,
# because Python evaluates setdefault's default argument on every rerun.
if "vocab_df" not in st.session_state:
    st.session_state.vocab_df = load_vocab().copy()
st.session_state.setdefault("csv_bytes", None)
st.session_state.setdefault("preview_notes", [])
st.session_state.setdefault("generation_failures", [])
st.session_state.setdefault("generation_accent", "British English (UK)")


# ─── Header and metrics ──────────────────────────────────────────────────────
header_col, refresh_col = st.columns([5, 2])
with header_col:
    st.title("📚 Vocab App")
with refresh_col:
    st.write("")
    if st.button("🔄 Refresh Sheets", use_container_width=True, help="Ambil ulang data terbaru dari Google Sheets."):
        try:
            load_vocab.clear()  # Bypass the 5-minute read cache.
            st.session_state.vocab_df = load_vocab().copy()
            st.toast("Data berhasil dimuat ulang dari Google Sheets.")
            st.rerun()
        except Exception as exc:
            st.error(f"Gagal memuat ulang Google Sheets: {exc}")

st.caption("Perubahan yang dibuat langsung di Google Sheets akan muncul setelah menekan **Refresh Sheets**.")

df = st.session_state.vocab_df
total = len(df)
new_count = int((df["status"] == "New").sum())
done_count = int((df["status"] == "Done").sum())

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Total", total)
metric2.metric("New ✨", new_count)
metric3.metric("Done ✅", done_count)

tab_add, tab_vocab, tab_generate = st.tabs(
    ["➕ Add", f"📖 Vocabulary ({total})", f"📇 Generate ({new_count} New)"]
)


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — ADD
# ═════════════════════════════════════════════════════════════════════════════
with tab_add:
    st.subheader("Add a word")
    word_input = st.text_input("Word", placeholder="e.g. submersible", key="add_word")
    phrase_input = st.text_input(
        "Example sentence (optional)",
        placeholder="A submersible can explore the deep ocean floor.",
        key="add_phrase",
    )

    if st.button("💾 Save", type="primary", use_container_width=True):
        word = word_input.strip().lower()
        phrase = phrase_input.strip()
        existing = {_normal_key(value) for value in st.session_state.vocab_df["vocab"]}
        if not word:
            st.error("Masukkan vocabulary terlebih dahulu.")
        elif _normal_key(word) in existing:
            st.warning(f"'{word}' sudah ada.")
        else:
            updated = pd.concat(
                [st.session_state.vocab_df, pd.DataFrame([{"vocab": word, "phrase": phrase, "status": "New"}])],
                ignore_index=True,
            )
            try:
                st.session_state.vocab_df = save_vocab(updated)
                st.success(f"'{word}' berhasil disimpan.")
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal menyimpan ke Google Sheets: {exc}")

    st.divider()
    st.subheader("Bulk add")
    st.caption("Satu kata per baris, atau gunakan format: `kata, kalimat contoh`.")
    bulk_text = st.text_area(
        "Words",
        height=150,
        placeholder="apple\nsubmersible, A submersible can explore the deep ocean floor.\nephemeral",
        key="bulk_words",
        label_visibility="collapsed",
    )

    if st.button("➕ Add All", use_container_width=True):
        existing = {_normal_key(value) for value in st.session_state.vocab_df["vocab"]}
        seen = set(existing)
        new_rows: list[dict[str, str]] = []
        skipped = 0
        for line in bulk_text.splitlines():
            parts = line.strip().split(",", 1)
            word = parts[0].strip().lower()
            phrase = parts[1].strip() if len(parts) > 1 else ""
            if not word:
                continue
            key = _normal_key(word)
            if key in seen:
                skipped += 1
                continue
            seen.add(key)
            new_rows.append({"vocab": word, "phrase": phrase, "status": "New"})

        if new_rows:
            updated = pd.concat(
                [st.session_state.vocab_df, pd.DataFrame(new_rows)], ignore_index=True
            )
            try:
                st.session_state.vocab_df = save_vocab(updated)
                message = f"Berhasil menambahkan {len(new_rows)} kata."
                if skipped:
                    message += f" {skipped} duplikat dilewati."
                st.success(message)
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal menyimpan ke Google Sheets: {exc}")
        elif skipped:
            st.warning(f"Semua {skipped} kata sudah ada.")
        else:
            st.warning("Tidak ada kata valid di input.")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — VOCABULARY
# ═════════════════════════════════════════════════════════════════════════════
with tab_vocab:
    st.subheader(f"Vocabulary ({total} words)")
    search = st.text_input("🔎 Search", "", key="vocab_search").strip()
    status_filter = st.radio(
        "Tampilkan", ["New", "Done", "All"], horizontal=True,
        index=2, key="vocab_filter"
    )

    show_df = st.session_state.vocab_df.copy()
    if status_filter != "All":
        show_df = show_df[show_df["status"] == status_filter]
    if search:
        show_df = show_df[show_df["vocab"].str.contains(search, case=False, na=False, regex=False)]

    st.caption(f"Menampilkan {len(show_df)} dari {total} kata.")
    show_df.insert(0, "delete", False)
    edited_df = st.data_editor(
        show_df,
        num_rows="fixed",
        height=600,
        use_container_width=True,
        hide_index=True,
        column_config={
            "delete": st.column_config.CheckboxColumn("🗑️", width="small"),
            "vocab": st.column_config.TextColumn("Word", required=True),
            "status": st.column_config.SelectboxColumn(
                "Status", options=["New", "Done"], required=True
            ),
        },
    )

    delete_count = int(edited_df["delete"].sum())
    if delete_count:
        st.warning(f"{delete_count} kata akan dihapus saat Save Changes.")

    save_col, reset_col = st.columns(2)
    if save_col.button("💾 Save Changes", type="primary", use_container_width=True):
        updated = st.session_state.vocab_df.copy()
        edited_indices = edited_df.index
        valid_indices = edited_indices.intersection(updated.index)
        updated.loc[valid_indices, ["vocab", "phrase", "status"]] = (
            edited_df.loc[valid_indices, ["vocab", "phrase", "status"]].fillna("").values
        )
        to_delete = edited_df.index[edited_df["delete"]].intersection(updated.index)
        updated = updated.drop(index=to_delete).reset_index(drop=True)

        normalized_words = updated["vocab"].fillna("").astype(str).str.strip().str.casefold()
        empty_words = int((normalized_words == "").sum())
        duplicate_words = sorted(normalized_words[normalized_words.duplicated(keep=False)].unique())
        if empty_words:
            st.error("Word tidak boleh kosong. Perbaiki atau hapus baris yang kosong.")
        elif duplicate_words:
            st.error("Ada vocabulary duplikat: " + ", ".join(duplicate_words))
        else:
            try:
                st.session_state.vocab_df = save_vocab(updated)
                st.toast("Perubahan tersimpan di Google Sheets.")
                st.rerun()
            except Exception as exc:
                st.error(f"Gagal menyimpan perubahan: {exc}")


    if reset_col.button("🔄 Reset All to New", use_container_width=True):
        updated = st.session_state.vocab_df.copy()
        updated["status"] = "New"
        try:
            st.session_state.vocab_df = save_vocab(updated)
            st.toast("Semua status dikembalikan ke New.")
            st.rerun()
        except Exception as exc:
            st.error(f"Gagal mereset status: {exc}")

    st.divider()
    st.download_button(
        "💾 Download backup CSV",
        data=st.session_state.vocab_df.to_csv(index=False).encode("utf-8-sig"),
        file_name=f"vocab_backup_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — GENERATE
# ═════════════════════════════════════════════════════════════════════════════
with tab_generate:
    has_results = st.session_state.csv_bytes is not None or bool(st.session_state.generation_failures)

    if has_results:
        if st.session_state.preview_notes:
            st.success(f"✅ {len(st.session_state.preview_notes)} kartu valid siap diunduh.")
            st.download_button(
                "📥 Download Anki TSV (.txt)",
                data=st.session_state.csv_bytes,
                file_name=f"vocab_anki_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
                mime="text/plain",
                use_container_width=True,
            )
            st.caption(
                "Impor ke Anki: File → Import → pilih file → separator Tab → aktifkan Allow HTML."
            )
        else:
            st.error("Tidak ada kartu yang lolos validasi. Semua kata tetap berstatus New.")

        if st.session_state.generation_failures:
            with st.expander(
                f"⚠️ {len(st.session_state.generation_failures)} kata perlu dicoba lagi / diperiksa",
                expanded=True,
            ):
                for failure in st.session_state.generation_failures:
                    st.markdown(
                        f"**{html.escape(failure['vocab'])}** — {html.escape(failure['reason'])}",
                        unsafe_allow_html=True,
                    )

        missing_front = _front_missing(st.session_state.preview_notes)
        if missing_front:
            st.warning(
                "Vocabulary tidak ditemukan secara utuh di kalimat Inggris untuk: "
                + ", ".join(missing_front)
            )

        missing_bold = _bold_missing(st.session_state.preview_notes)
        if missing_bold:
            st.warning("Penanda bold terjemahan tidak ditemukan untuk: " + ", ".join(missing_bold))

        if st.session_state.preview_notes:
            with st.expander("👁️ Preview kartu (5 pertama)", expanded=True):
                for note in st.session_state.preview_notes[:5]:
                    st.markdown(f"**Front:** {build_front(note)}", unsafe_allow_html=True)
                    st.markdown(f"**Back:** {build_back(note)}", unsafe_allow_html=True)
                    st.divider()

        if st.button("🔄 Generate lagi / coba kata yang gagal", use_container_width=True):
            st.session_state.csv_bytes = None
            st.session_state.preview_notes = []
            st.session_state.generation_failures = []
            st.rerun()

    else:
        new_df = st.session_state.vocab_df[
            st.session_state.vocab_df["status"] == "New"
        ].copy()

        if new_df.empty:
            st.warning(
                "Tidak ada kata berstatus New. Tab Generate hanya menampilkan kata dengan status New. "
                "Kata berstatus Done tetap terlihat di tab Vocabulary (pilih All). "
                "Tambahkan kata baru atau reset status jika ingin membuat ulang kartunya."
            )
        else:
            st.subheader("Generate Anki Cards")
            ipa_accent = st.selectbox(
                "IPA accent",
                ["British English (UK)", "American English (US)"],
                index=0,
                help="Pilih satu aksen agar notasi IPA konsisten dalam satu batch.",
            )
            st.write("**Pilih kata yang mau dibuatkan kartu:**")
            selection_df = new_df[["vocab", "phrase"]].copy()
            selection_df.insert(0, "Export", True)
            edited_selection = st.data_editor(
                selection_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Export": st.column_config.CheckboxColumn("Export?", required=True),
                    "vocab": st.column_config.TextColumn("Word", required=True),
                    "phrase": st.column_config.TextColumn("Phrase", disabled=True),
                },
            )

            selected = edited_selection[edited_selection["Export"] == True]
            selected_count = len(selected)
            batch_count = (selected_count + BATCH_SIZE - 1) // BATCH_SIZE
            if selected_count:
                st.info(f"📦 {selected_count} kata · {batch_count} batch")
                if st.button("🚀 Generate Cards", type="primary", use_container_width=True):
                    selected_items = selected[["vocab", "phrase"]].values.tolist()
                    generated = generate_cards(selected_items, ipa_accent, batch_size=BATCH_SIZE)
                    success_notes = generated["success"]
                    failed_items = generated["failed"]

                    st.session_state.preview_notes = success_notes
                    st.session_state.generation_failures = failed_items
                    st.session_state.csv_bytes = create_anki_tsv(success_notes) if success_notes else None

                    if success_notes:
                        updated = st.session_state.vocab_df.copy()
                        successful_words = {_normal_key(note["vocab"]) for note in success_notes}
                        for index, row in updated.iterrows():
                            if _normal_key(row["vocab"]) in successful_words:
                                # Save AI-created examples so they remain available after reset/reload.
                                matching_note = next(
                                    note for note in success_notes
                                    if _normal_key(note["vocab"]) == _normal_key(row["vocab"])
                                )
                                if not str(row["phrase"]).strip():
                                    updated.at[index, "phrase"] = matching_note["phrase"]
                                updated.at[index, "status"] = "Done"

                        try:
                            st.session_state.vocab_df = save_vocab(updated)
                        except Exception as exc:
                            # Keep cards downloadable, but do not claim status was saved.
                            st.error(
                                "Kartu berhasil dibuat, tetapi perubahan belum dipastikan tersimpan "
                                "ke Google Sheets. Status tetap New di aplikasi; periksa worksheet "
                                f"sebelum mencoba lagi. Detail: {exc}"
                            )
                    st.rerun()
            else:
                st.warning("Pilih minimal satu kata.")
