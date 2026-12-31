"""\
📚 Vocab App — Anki TSV Generator (Google Sheets edition)

Tabs: Add | Vocabulary | Generate | EPUB (cards from EPUB Enhancer, without Gemini)
Front: English example sentence with the target vocabulary highlighted in orange.
Back: dashed divider, POS, IPA, short meaning, and Indonesian translation (English sentence is not repeated).
Output: UTF-8 tab-separated .txt file for Anki Basic note type.

Quality control (generation + independent AI language review before export):
  * the orange Indonesian highlight must cover the WHOLE equivalent of the vocabulary (never half a phrase,
    never half a word) and must match the "Meaning" line;
  * POS labels and IPA are normalised to one house style (Title Case labels; /…/ without syllable dots,
    "e" not "ɛ", r-less British or rhotic American);
  * generation results pass structural checks and targeted repair rounds; a second AI reviewer then improves
    genuinely awkward language while preserving original cards if the reviewer fails.

Required Streamlit secrets:
  GEMINI_API_KEYS = ["key-1", "key-2", "key-3"]  # automatic fallback when one key is rate-limited
  SPREADSHEET_ID = "..."
  [gcp_service_account]
  ... service-account JSON fields ...

Optional secrets:
  APP_PASSWORD = "..."  # locks the app; keep it above every [section]
  GEMINI_API_KEY = "..."  # legacy single-key fallback; may be used together with GEMINI_API_KEYS
  GEMINI_MODEL = "gemini-3.5-flash-lite"
  [supabase]               # lets the EPUB tab list books saved by EPUB Enhancer
  url = "..."
  key = "sb_secret_..."
"""

from __future__ import annotations

import hashlib
import hmac
import html
import io
import json
import logging
import re
import time
import unicodedata
import zipfile
from datetime import datetime
from typing import Any
from xml.etree import ElementTree

import gspread
import pandas as pd
import requests
import streamlit as st
from google import genai
from google.oauth2.service_account import Credentials


# ─── Configuration ──────────────────────────────────────────────────────────
st.set_page_config(page_title="📚 Vocab App", layout="centered", page_icon="📚")


def app_password() -> str:
    try:
        return str(st.secrets.get("APP_PASSWORD", ""))
    except Exception:  # no secrets file
        return ""


def require_password() -> None:
    """Stop here, before any data is loaded, until the password is typed."""
    password = app_password()
    if not password or st.session_state.get("unlocked"):
        return
    st.title("📚 Vocab App")
    with st.form("login"):
        typed = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Open", type="primary")
    if submitted:
        if hmac.compare_digest(typed.encode(), password.encode()):
            st.session_state.unlocked = True
            st.rerun()
        time.sleep(2)  # slows down guessing
        st.error("Wrong password.")
    st.stop()


require_password()

COLUMNS = ["vocab", "phrase", "status", "note"]
STATUSES = ["New", "Done", "Check"]
BATCH_SIZE = 20
MAX_RETRIES = 3        # attempts per Gemini request (network / rate-limit / unreadable JSON)
REPAIR_ROUNDS = 2      # extra passes that re-ask Gemini only for cards that failed a structural check
REVIEW_MAX_RETRIES = 2  # reviewer retries; original cards are kept if review still fails
MAX_OUTPUT_TOKENS = 32768  # thinking models spend part of this budget, so 8192 could truncate the JSON
ORANGE = "#E67E22"
ACCENTS = ["British English (UK)", "American English (US)"]
DEFAULT_ACCENT = ACCENTS[0]
logger = logging.getLogger(__name__)

# Shared text helpers (defined up here so every function below can rely on them).
_MARK_RE = re.compile(r"\[\[(.+?)\]\]", re.S)
_EDGE = " \t\n.,;:!?\"'“”‘’()…—"


def _esc(text: Any) -> str:
    """HTML-escape text for an element body.

    Apostrophes stay readable (no &#x27; in the cards). A double quote becomes &quot;: Anki's text importer reads a
    field that STARTS with a raw " as a quoted CSV field, which swallows the tab and the following lines."""
    return html.escape(str(text), quote=False).replace('"', "&quot;")

try:
    # Accept either a TOML list or a newline/comma-separated string. The old single-key
    # secret remains supported and is appended as a fallback when it is not duplicated.
    raw_api_keys = st.secrets.get("GEMINI_API_KEYS", [])
    if isinstance(raw_api_keys, str):
        configured_keys = re.split(r"[,;\n]+", raw_api_keys)
    elif isinstance(raw_api_keys, (list, tuple)):
        configured_keys = list(raw_api_keys)
    else:
        configured_keys = []

    legacy_api_key = str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    GEMINI_API_KEYS = list(dict.fromkeys(
        str(key).strip() for key in [*configured_keys, legacy_api_key] if str(key).strip()
    ))
    if not GEMINI_API_KEYS:
        raise KeyError("Tambahkan GEMINI_API_KEYS atau GEMINI_API_KEY ke Streamlit Secrets.")

    SPREADSHEET_ID = st.secrets["SPREADSHEET_ID"]
    GCP_INFO = st.secrets["gcp_service_account"]
    MODEL_NAME = str(st.secrets.get("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    REVIEW_MODEL_NAME = str(st.secrets.get("GEMINI_REVIEW_MODEL", "gemini-3.5-flash"))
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
    clean.loc[~clean["status"].isin(STATUSES), "status"] = "New"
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
            if sheet.col_count < len(COLUMNS):
                sheet.resize(cols=len(COLUMNS))
            sheet.update([COLUMNS], "A1", value_input_option="RAW")
        elif headers[:3] != COLUMNS[:3] or headers[3:4] not in ([], [""], ["note"]):
            raise ValueError(
                "Header worksheet 'vocabulary' harus dimulai dengan kolom: "
                "vocab, phrase, status. Data di worksheet tidak diubah."
            )

        if headers and headers[3:4] != ["note"]:
            if sheet.col_count < 4:
                sheet.resize(cols=4)
            if any(sheet.col_values(4)):
                raise ValueError("Kolom D berisi data lain; kosongkan dulu untuk kolom 'note'.")
            sheet.update([["note"]], "D1", value_input_option="RAW")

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
    """Save only A:D; preserve unrelated columns and clear obsolete rows safely."""
    clean = _clean_vocab_df(df)
    sheet = get_sheet()
    old_last_row = len(sheet.get("A:D"))
    values = [COLUMNS] + clean.astype(str).values.tolist()
    target_rows = max(old_last_row, len(values))
    # Grow the worksheet if the vocabulary outgrows the default row capacity.
    if target_rows > sheet.row_count:
        sheet.resize(rows=target_rows)
    # Empty strings clear obsolete cells in the same API request.
    values.extend([[""] * len(COLUMNS) for _ in range(target_rows - len(values))])
    try:
        sheet.update(values, "A1", value_input_option="RAW")
    finally:
        # Avoid stale cached data if a write fails or partially reaches Google.
        load_vocab.clear()
    return clean


def latest_vocab() -> pd.DataFrame:
    """The sheet as it is right now, so that saving never drops words added somewhere else."""
    load_vocab.clear()
    return load_vocab().copy()


def merge_edits(latest: pd.DataFrame, shown: pd.DataFrame, edited: pd.DataFrame) -> pd.DataFrame:
    """Apply only what was changed in the table (cells and deletions) to the latest sheet.

    `shown` is the list the table was built from and `edited` is the table after editing (same index).
    """
    result = latest.copy()
    for index, row in edited.iterrows():
        if index not in shown.index:
            continue
        before = {c: str(shown.at[index, c]) for c in COLUMNS}
        after = {c: "" if pd.isna(row[c]) else str(row[c]) for c in COLUMNS}
        changed = [c for c in COLUMNS if after[c] != before[c]]
        if not changed and not row["delete"]:
            continue
        found = result.index[result["vocab"].map(_normal_key) == _normal_key(before["vocab"])]
        if row["delete"]:
            result = result.drop(index=found)
            continue
        if len(found):
            target = found[0]
            for column in changed:
                result.at[target, column] = after[column]
        else:  # removed somewhere else in the meantime: keep what was just edited here
            target = result.index.max() + 1 if len(result) else 0
            result.loc[target, COLUMNS] = [after[c] for c in COLUMNS]
        # An edited word or sentence gets another chance.
        if {"vocab", "phrase"} & set(changed) and result.at[target, "status"] == "Check":
            result.at[target, "status"] = "New"
    return result.reset_index(drop=True)


# ─── Gemini ──────────────────────────────────────────────────────────────────
@st.cache_resource
def get_gemini_client(api_key: str):
    """Cache one SDK client per API key without exposing the key in the UI/logs."""
    return genai.Client(api_key=api_key)


class GeminiKeysExhaustedError(RuntimeError):
    """Raised when every configured Gemini API key is rate-limited or rejected."""


def _is_key_limit_error(exc: Exception) -> bool:
    """Recognise quota/rate-limit errors and invalid-key/authentication errors."""
    message = f"{type(exc).__name__} {exc}".casefold()
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if str(status) == "429" or str(status) == "401":
        return True

    rate_limit_hints = ("429", "resource_exhausted", "quota", "rate limit", "ratelimit")
    invalid_key_hints = (
        "api key not valid", "invalid api key", "api_key_invalid",
        "unauthenticated", "authentication failed",
    )
    return any(hint in message for hint in rate_limit_hints + invalid_key_hints)


def _current_gemini_key_index() -> int:
    """Return the next key slot for this Streamlit session."""
    try:
        index = int(st.session_state.get("_gemini_api_key_index", 0))
    except (TypeError, ValueError):
        index = 0
    return index % len(GEMINI_API_KEYS)


def _generate_content_with_key_rotation(prompt: str, config: dict, model: str | None = None):
    """Try the current key first, then rotate through the remaining keys on quota/auth errors.

    A successful key becomes the first choice for the next request. Non-quota errors are
    returned to the normal retry handler so network/model errors keep their existing retry logic.
    """
    key_count = len(GEMINI_API_KEYS)
    first_index = _current_gemini_key_index()
    last_key_error: Exception | None = None

    for offset in range(key_count):
        key_index = (first_index + offset) % key_count
        st.session_state["_gemini_api_key_index"] = key_index
        try:
            client = get_gemini_client(GEMINI_API_KEYS[key_index])
            response = client.models.generate_content(
                model=model or MODEL_NAME,
                contents=prompt,
                config=config,
            )
            # Keep using the successful key for subsequent batches/review requests.
            st.session_state["_gemini_api_key_index"] = key_index
            return response
        except Exception as exc:
            if not _is_key_limit_error(exc):
                raise
            last_key_error = exc
            logger.warning(
                "Gemini API key slot %d/%d hit a quota/rate limit or auth error; switching to another key.",
                key_index + 1, key_count,
            )

    # Start from the next slot the next time the user tries again.
    st.session_state["_gemini_api_key_index"] = (first_index + 1) % key_count
    detail = _first_line(last_key_error) if last_key_error else "unknown key error"
    raise GeminiKeysExhaustedError(
        f"Semua {key_count} Gemini API key terkena limit atau ditolak. "
        f"Tambahkan key lain atau tunggu kuota pulih. Detail terakhir: {detail}"
    )


# ─── AI instructions ─────────────────────────────────────────────────────────
# Shared by the generator and the reviewer, so both judge Indonesian by the same rules.
_STYLE_RULES = """GAYA BAHASA INDONESIA (PRIORITAS UTAMA): SIMPEL, PADAT, UMUM
- Pakai kata yang memang biasa dipakai orang Indonesia sehari-hari dan langsung dimengerti anak SMP. Kalau ada
  beberapa pilihan, ambil yang paling umum dan paling pendek. Bahasanya wajar: tidak kaku, tidak gaul.
- Terjemahkan maksudnya, bukan kata per kata. Idiom dan phrasal verb: ambil maksud utuhnya.
- Jangan pakai kata sastra, kata kamus yang jarang dipakai, atau gabungan kata karangan sendiri.
- Jangan menyisakan kata Inggris, termasuk yang diberi imbuhan.
- Jangan menambah informasi yang tidak ada di kalimat Inggris, dan jangan mengulang frasa yang sama.
- Subjek dan kata kerja harus masuk akal dalam bahasa Indonesia ("tatapan" tidak bisa "menoleh").
- Samakan rasa bahasa aslinya; jangan jauh lebih formal daripada kalimat Inggrisnya.
- translation: 1–2 kata, maksimal 3. Satu arti saja, bukan definisi.
Contoh arti yang ANEH → yang BENAR:
- adjourned: "diskors" → "ditunda"
- bittersweet: "haru biru" → "sedih tapi manis"
- disowned: "didisown" → "tidak diakui keluarga"
- drag someone down: "menjatuhkan orang lain" → "jadi beban"
- leering: "penuh godaan bernafsu" → "mesum"
- lecherous: "genit" → "mesum" (jangan memperhalus kata bermakna negatif)
- spat a stream of abuse: "muntahkan deretan kata kasar" → "memaki-maki"
- squeeze out (pengakuan): "memeras keluar" → "susah payah mengucapkan"
- squirm: "liuk-liuk" → "gelisah"
- trailed off: "melemah" → "makin pelan"
"""


# Placeholders {accent}, {examples}, {batch} are filled with str.replace (not str.format),
# so JSON braces in the examples never need escaping.
_PROMPT = """Kamu adalah penyusun kartu kosakata Inggris–Indonesia yang teliti, untuk penutur asli Indonesia.
Balas HANYA dengan satu JSON array: tepat satu objek per item input, dalam urutan yang sama.
Jangan menambah, menghilangkan, atau menggabungkan item. Tanpa HTML, Markdown, atau komentar di luar JSON.

MAKNA
- Pakai phrase (jika ada) sebagai konteks untuk menentukan arti vocab.
- Jika phrase kosong, tulis SATU kalimat Inggris pendek yang natural dengan konteks cukup, memakai vocab
  persis seperti ditulis (bentuk -s/-ed/-ing boleh).
- Jangan mengarang arti untuk kata yang tidak dikenali, kemungkinan salah eja, nama diri, atau konteks yang
  kurang. Tandai needs_review=true dan jelaskan alasannya. Jangan menyimpulkan makna hanya dari kemiripan ejaan.

{style}
FIELD (semua wajib ada)
- vocab: salin persis dari input.
- part_of_speech: SATU label dari daftar ini, selalu berawalan kapital: Noun, Verb, Adjective, Adverb,
  Preposition, Conjunction, Pronoun, Interjection, Phrasal Verb, Idiom, Expression
  (boleh juga Noun Phrase, Verb Phrase, Adjective Phrase). Kelas kata harus sesuai fungsi vocab di kalimat itu.
  Phrasal Verb = verb + partikel (size up, wind up). Idiom = ungkapan kiasan yang artinya tidak bisa ditebak
  dari kata-katanya. Kolokasi atau frasa biasa BUKAN Idiom: pakai Expression atau Noun/Verb/Adjective Phrase.
- pronunciation_ipa: IPA fonemik untuk SELURUH vocab (setiap kata, bentuk persis seperti ditulis, termasuk
  -s/-ed/-ing), diapit garis miring. Aksen: {accent}.
  Gaya seragam untuk semua item: tanpa titik pemisah suku kata; pakai e (bukan ɛ), ɡ, tʃ, dʒ; tanda stres ˈ ˌ;
  tanda panjang ː; spasi antar kata; tulis akhiran lemah penuh (/ən/, /əl/), bukan /n̩/ atau /ʃn/.
  British (UK): non-rhotik. Jangan tulis r setelah vokal kalau tidak diikuti vokal (/ˈmʌstə/, bukan /ˈmʌstər/
  atau /ˈmʌstə(r)/); diftong /əʊ/ dan /eə/. American (US): rhotik; /oʊ/, /ɚ/, /ɝ/.
  Satu aksen saja per hasil; jangan mencampur simbol British dan American.
  Periksa bunyi akhiran: -s setelah konsonan tak bersuara = /s/ (wimps = /wɪmps/); -ed = /t/, /d/, atau /ɪd/;
  huruf g bisa dibaca /dʒ/ (wager).
- phrase_en: salin phrase input persis bila tidak kosong; jika kosong, kalimat contoh barumu.
- phrase_id: terjemahan natural dari phrase_en. Tulis kalimat Indonesia yang wajar DULU, lalu bungkus SELURUH
  padanan vocab di dalamnya dengan tepat SATU pasang [[ ]].
  • Bungkus semua kata padanannya, bukan sebagian: "Mereka [[terus berjalan]] menerjang hujan."
    (salah: "Mereka [[terus]] berjalan ..." bila padanannya "terus berjalan").
  • Kata berimbuhan dibungkus utuh: [[berpengaruh]], bukan ber[[pengaruh]].
  • Isi [[ ]] harus sama persis dengan translation (hanya boleh beda akhiran -nya/-mu/-ku/-lah/-kah).
    Hanya padanan vocab, bukan kata di sekitarnya: "borgol [[kokoh]]".
    Jangan memasukkan tanda baca atau kata lain di luar padanan.
- bold_word: isi [[ ]] tanpa kurung siku.
- translation: arti singkat dari bagian yang ditandai di phrase_id (sama persis, tanpa akhiran -nya/-mu/-ku), 1–2 kata,
  maksimal 3, tanpa tanda kurung atau garis miring.
- needs_review: true bila ejaan, identitas kata, atau maknanya tidak cukup pasti; selain itu false.
- review_note: alasan singkat bila needs_review=true; selain itu string kosong.
Tulis field sesuai urutan di contoh: susun phrase_id dulu, baru ambil translation dari bagian yang ditandai.

CONTOH FORMAT (pola saja, jangan disalin isinya)
Input contoh:
{example_input}
Jawaban contoh:
{example_output}

PERBAIKAN: bila sebuah item input punya field "problem", jawaban sebelumnya untuk item itu ditolak karena
alasan tersebut dan field "previous" berisi jawaban lama. Perbaiki masalahnya, tetap patuhi semua aturan di atas.

CEK AKHIR untuk setiap objek sebelum menjawab: (1) seluruh translation ada di dalam [[ ]]; (2) bold_word sama
dengan isi [[ ]]; (3) IPA seragam dan tanpa titik; (4) label POS dari daftar; (5) kalimat Indonesia terdengar natural;
(6) semua kata Indonesianya umum dipakai. Kalau ada yang terasa aneh, ganti.

INPUT JSON:
{batch}
"""


# Stage 2: a separate language editor reviews already-generated cards. The reviewer is instructed
# to make only worthwhile corrections and to prefer ordinary, easy Indonesian over literal wording.
_REVIEW_PROMPT = """Kamu adalah editor bahasa Inggris–Indonesia yang sangat peka terhadap kalimat yang terdengar kaku.
Tugasmu adalah MEMERIKSA dan, bila memang ada masalah, MEMPERBAIKI kartu yang sudah dibuat.
Balas HANYA dengan satu JSON array, tepat satu objek untuk setiap item input dan dalam urutan yang sama.
Jangan menambah, menghilangkan, atau menggabungkan kartu. Jangan beri komentar di luar JSON.

{style}
- Kata yang jarang dipakai, harfiah, kaku, atau masih bahasa Inggris adalah MASALAH NYATA: wajib diganti,
  meskipun maknanya benar.
- Jangan mengubah kalimat yang sudah bagus hanya demi variasi.

PERIKSA SETIAP KARTU:
1. Grammar dan kewajaran phrase_en; perbaiki bila benar-benar salah atau terdengar tidak natural.
2. Vocab tetap menjadi kata/ungkapan yang dipelajari dan harus muncul utuh di phrase_en (bentuk gramatikal seperti -s/-ed/-ing boleh).
3. Makna vocab harus cocok dengan konteks phrase_en; jangan memilih arti kamus yang tidak sesuai.
4. Part of speech harus cocok dengan fungsi vocab di phrase_en.
5. IPA harus konsisten dengan aksen {accent}. Perbaiki hanya bila yakin; bila ragu, pertahankan IPA yang sudah ada, jangan mengarang.
6. translation harus singkat, sederhana, dan mudah dimengerti.
7. phrase_id harus berupa kalimat Indonesia yang natural, bukan terjemahan literal. Boleh mengubah susunan kalimat.
8. phrase_id wajib memiliki tepat satu pasang [[...]] yang menandai padanan vocab secara utuh di dalam kalimat Indonesia.
9. bold_word harus sama persis dengan isi [[...]]. Penandaan tidak boleh memotong kata atau hanya menandai sebagian frasa.
10. translation harus sama persis dengan isi [[ ]] (hanya boleh beda -nya/-mu/-ku/-lah/-kah). [[ ]] hanya padanan vocab: "borgol [[kokoh]]".
11. Vocab tidak dikenali, salah eja, atau artinya dikarang: needs_review=true.
12. Item dengan field "problem" WAJIB diperbaiki sesuai masalahnya.

PENTING:
- Pertahankan semua bagian yang sudah benar. Jangan menulis ulang kalimat Inggris atau Indonesia yang sebenarnya sudah natural.
- Jangan mengubah target vocabulary menjadi sinonim lain.
- Jika phrase_en yang diberikan sudah benar dan natural, salin persis.
- Tidak perlu mengejar terjemahan akademis atau 100% harfiah. Utamakan makna yang jelas dan bahasa Indonesia yang enak dibaca.
- Jangan menulis catatan reviewer ke dalam field kartu.

FIELD OUTPUT untuk setiap objek:
- vocab: salin persis dari input.
- part_of_speech
- pronunciation_ipa
- phrase_en
- phrase_id
- bold_word
- translation
- needs_review: true hanya jika ada ketidakpastian yang nyata; selain itu false.
- review_note: alasan singkat bila needs_review=true; selain itu string kosong.

INPUT JSON:
{batch}
"""


def _is_uk(accent: str) -> bool:
    return not re.search(r"\b(us|american)\b", str(accent or "").casefold())


def _prompt_examples(accent: str) -> tuple[str, str]:
    """Format examples (as JSON text) whose IPA matches the requested accent."""
    tone = "/təʊn daʊn/" if _is_uk(accent) else "/toʊn daʊn/"
    example_in = [
        {"vocab": "meticulous", "phrase": ""},
        {"vocab": "tone down", "phrase": "The editor asked him to tone down the criticism."},
        {"vocab": "blorptic", "phrase": ""},
    ]
    example_out = [
        {
            "vocab": "meticulous", "part_of_speech": "Adjective", "pronunciation_ipa": "/məˈtɪkjələs/",
            "phrase_en": "She is meticulous about keeping her notes organized.",
            "phrase_id": "Dia [[sangat teliti]] dalam menjaga catatannya tetap rapi.",
            "bold_word": "sangat teliti", "translation": "sangat teliti", "needs_review": False, "review_note": "",
        },
        {
            "vocab": "tone down", "part_of_speech": "Phrasal Verb", "pronunciation_ipa": tone,
            "phrase_en": "The editor asked him to tone down the criticism.",
            "phrase_id": "Editor itu memintanya untuk [[melunakkan]] kritiknya.",
            "bold_word": "melunakkan", "translation": "melunakkan", "needs_review": False, "review_note": "",
        },
        {
            "vocab": "blorptic", "part_of_speech": "", "pronunciation_ipa": "",
            "phrase_en": "", "phrase_id": "", "bold_word": "", "translation": "", "needs_review": True,
            "review_note": "Kata tidak dikenali; periksa ejaan.",
        },
    ]
    return (
        json.dumps(example_in, ensure_ascii=False),
        json.dumps(example_out, ensure_ascii=False, indent=1),
    )


def build_prompt(batch: list[dict[str, str]], accent: str, feedback: dict[str, dict] | None = None) -> str:
    """Fill the prompt. `feedback` maps vocab key -> {"problem": ..., "previous": ...} for repair passes."""
    feedback = feedback or {}
    payload = [{**item, **feedback.get(_normal_key(item["vocab"]), {})} for item in batch]
    example_in, example_out = _prompt_examples(accent)
    return (
        _PROMPT.replace("{accent}", accent)
        .replace("{example_input}", example_in)
        .replace("{example_output}", example_out)
        .replace("{style}", _STYLE_RULES)
        .replace("{batch}", json.dumps(payload, ensure_ascii=False))  # user text goes in last
    )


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
    return " ".join(str(value or "").split()).casefold()


def _as_bool(value: Any) -> bool:
    """Interpret JSON booleans safely; bool("false") must not become True."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().casefold() in {"true", "1", "yes", "ya"}
    return False


# ─── Language normalisation: POS label, IPA, Indonesian highlight ────────────
_POS_ALIASES = {
    "n": "Noun", "noun": "Noun",
    "v": "Verb", "verb": "Verb",
    "adj": "Adjective", "adjective": "Adjective",
    "adv": "Adverb", "adverb": "Adverb",
    "prep": "Preposition", "preposition": "Preposition",
    "conj": "Conjunction", "conjunction": "Conjunction",
    "pron": "Pronoun", "pronoun": "Pronoun",
    "interj": "Interjection", "interjection": "Interjection", "exclamation": "Interjection",
    "phrasal verb": "Phrasal Verb",
    "idiom": "Idiom", "idiomatic expression": "Idiom",
    "expression": "Expression", "phrase": "Expression", "set phrase": "Expression",
    "fixed expression": "Expression", "collocation": "Expression",
}


def _normalize_pos(value: Any) -> str:
    """One spelling per label: 'phrasal verb' -> 'Phrasal Verb', 'adj.' -> 'Adjective'."""
    raw = re.sub(r"[\s_\-]+", " ", str(value or "").replace(".", " ")).strip().casefold()
    return _POS_ALIASES.get(raw) or " ".join(word.capitalize() for word in raw.split())


_IPA_VOWELS = set("aeiouyæɑɒɔəɜɪʊʌɐɚɝøœɯɤɵɘɞɶ")  # 'ɛ' is rewritten to 'e' before this is used


def _drop_silent_r(ipa: str) -> str:
    """Non-rhotic (British) citation form: delete an 'r' that follows a vowel and is not followed by one."""
    out: list[str] = []
    for index, char in enumerate(ipa):
        if char == "r" and out and (out[-1] in _IPA_VOWELS or out[-1] == "ː"):
            following = ipa[index + 1] if index + 1 < len(ipa) else ""
            if following not in _IPA_VOWELS:
                continue
        out.append(char)
    return "".join(out)


def _normalize_ipa(value: Any, accent: str = DEFAULT_ACCENT) -> str:
    """Return IPA in one house style, wrapped in /…/. Returns "" if it cannot be an IPA transcription.

    House style: no syllable dots, 'e' (not 'ɛ'), 'ɡ' (U+0261), affricates as tʃ/dʒ, ASCII ':' and "'" turned
    into ː and ˈ; British = non-rhotic without "(r)"/final r and with /əʊ/; American = rhotic with /oʊ/.
    """
    text = unicodedata.normalize("NFC", str(value or "")).strip().strip("/[]").strip()
    for old, new in (("\u0361", ""), ("\u035c", ""), ("ʧ", "tʃ"), ("ʤ", "dʒ"), ("ɹ", "r"), ("ɛ", "e"),
                     ("g", "ɡ"), ("'", "ˈ"), (":", "ː")):
        text = text.replace(old, new)
    text = text.replace(".", "").replace("·", "")
    uk = _is_uk(accent)
    text = text.replace("(r)", "" if uk else "r")
    text = text.replace("oʊ", "əʊ") if uk else text.replace("əʊ", "oʊ")
    if uk:
        text = text.replace("ɝː", "ɜː").replace("ɝ", "ɜː").replace("ɚ", "ə")
        text = _drop_silent_r(text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text or "/" in text or re.search(r"[A-Z0-9\[\]<>{}\\\"&#]", text):
        return ""  # nothing left, a second transcription, or characters that never occur in an IPA transcription
    return f"/{text}/"


def _split_marked(text: str) -> tuple[str, str, str] | None:
    """Split 'before [[core]] after'; punctuation inside the markers moves outside. None unless exactly one pair."""
    if text.count("[[") != 1 or text.count("]]") != 1:
        return None
    match = _MARK_RE.search(text)
    if not match:
        return None
    inner = match.group(1)
    core = inner.strip(_EDGE)
    if not core:  # only punctuation between the markers: nothing to highlight (the caller rejects the card)
        return text[: match.start()] + inner, "", text[match.end():]
    lead = inner[: len(inner) - len(inner.lstrip(_EDGE))]
    trail = inner[len(lead) + len(core):]
    return text[: match.start()] + lead, core, trail + text[match.end():]


def _extend_to_word(before: str, core: str, after: str) -> tuple[str, str, str, bool]:
    """Never leave a word cut by the highlight: ber[[prestise]] -> [[berprestise]], [[anak]]-anak -> [[anak-anak]]."""
    start = len(before)
    while start > 0 and (
        before[start - 1].isalnum() or (before[start - 1] == "-" and start > 1 and before[start - 2].isalnum())
    ):
        start -= 1
    end = 0
    while end < len(after) and (
        after[end].isalnum() or (after[end] == "-" and end + 1 < len(after) and after[end + 1].isalnum())
    ):
        end += 1
    if start == len(before) and end == 0:
        return before, core, after, False
    return before[:start], before[start:] + core + after[:end], after[end:], True


def _extend_to_gloss(before: str, core: str, after: str, gloss: str) -> tuple[str, str, str, bool]:
    """If the sentence contains the whole `translation` and the highlight covers only part of it, cover all of it."""
    words = gloss.split()
    if not words or core.casefold() == gloss.casefold():
        return before, core, after, False
    text = before + core + after
    pattern = r"(?<!\w)" + r"\s+".join(re.escape(word) for word in words) + r"(?!\w)"
    low, high = len(before), len(before) + len(core)
    for match in re.finditer(pattern, text, flags=re.I):
        if match.start() <= low and match.end() >= high and match.end() - match.start() > high - low:
            return text[: match.start()], text[match.start(): match.end()], text[match.end():], True
    return before, core, after, False


def _id_words(text: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", text.casefold())


def _keeps_english(vocab: str, indonesian: str) -> bool:
    """True when the Indonesian side still carries the English word itself, bare or prefixed ('didisown')."""
    english = {word for word in re.findall(r"[a-z]+", vocab.casefold()) if len(word) >= 4}
    for word in _id_words(indonesian):
        prefixes = ("di", "ter", "ber", "me", "nge", "ke", "se")
        stems = [word] + [word[len(prefix):] for prefix in prefixes if word.startswith(prefix)]
        for stem in stems:
            if len(stem) >= 4 and english & {form.casefold() for form in _word_inflections(stem)}:
                return True
    return False


# ─── Validation of Gemini's answer ───────────────────────────────────────────
def _previous_answer(data: dict) -> dict[str, str]:
    """The fields of an earlier answer, shown back to Gemini in a repair pass."""
    keys = ("part_of_speech", "pronunciation_ipa", "translation", "phrase_en", "phrase_id")
    return {key: str(data[key]) for key in keys if str(data.get(key, "")).strip()}


def _build_note(raw: dict, source: dict[str, str], accent: str) -> tuple[dict | None, str, bool]:
    """Validate and normalise ONE Gemini result.

    Returns (note, reason, retry). `note` is None when the card is rejected, and `retry` says whether asking Gemini
    again can help. An accepted note carries `fixes` (things repaired automatically) and `soft` (problems that
    deserve one more attempt but do not make the card unusable).
    """
    item = dict(raw)
    item["vocab"] = source["vocab"]
    if _as_bool(item.get("needs_review", False)):
        note = " ".join(str(item.get("review_note") or "").split())
        return None, note or "AI menandai kata ini perlu diperiksa.", False

    required = ["part_of_speech", "pronunciation_ipa", "translation", "phrase_en", "phrase_id"]
    missing = [field for field in required if not str(item.get(field, "")).strip()]
    if missing:
        return None, "Field wajib kosong: " + ", ".join(missing), True

    fixes: list[str] = []
    soft: list[str] = []

    phrase_en = str(item["phrase_en"]).strip()
    if source["phrase"]:
        phrase_en = source["phrase"]  # Preserve the user's exact example.
    if not _find_vocab_match(phrase_en, source["vocab"]):
        # A sentence written by the user cannot be repaired by asking Gemini again.
        return None, "Vocabulary tidak ditemukan sebagai kata/frasa utuh di kalimat Inggris.", not source["phrase"]

    old_pos = str(item["part_of_speech"]).strip()
    pos = _normalize_pos(old_pos)
    if pos != old_pos:
        fixes.append(f"POS {old_pos} → {pos}")

    old_ipa = str(item["pronunciation_ipa"]).strip()
    ipa = _normalize_ipa(old_ipa, accent)
    if not ipa:
        return None, "Format IPA tidak valid; gunakan notasi di antara garis miring, misalnya /ˈwɜːd/.", True
    if ipa != old_ipa:
        fixes.append(f"IPA {old_ipa} → {ipa}")

    translation = re.sub(r"\s+", " ", str(item["translation"])).strip().rstrip(".")
    parts = _split_marked(re.sub(r"\s+", " ", str(item["phrase_id"])).strip())
    if parts is None:
        return None, "Terjemahan harus memiliki tepat satu pasang penanda [[ ]].", True
    before, core, after = parts
    if not core:
        return None, "Penanda terjemahan kosong.", True
    before, core, after, cut = _extend_to_word(before, core, after)
    if cut:
        fixes.append(f"penanda tidak boleh memotong kata → [[{core}]]")
    before, core, after, widened = _extend_to_gloss(before, core, after, translation)
    if widened:
        fixes.append(f"penanda diperluas ke seluruh padanan → [[{core}]]")
    if len(core.split()) > 6:
        return None, "Penanda terjemahan terlalu panjang.", True

    mismatch = not re.fullmatch(re.escape(translation) + r"(?:nya|mu|ku|lah|kah)?", core, flags=re.I)
    if mismatch:
        soft.append(
            f"[[{core}]] tidak sama dengan translation “{translation}”. "
            "Tandai hanya padanan vocab dan pakai kata yang sama di translation."
        )

    if len(translation.split()) > 3:
        soft.append(
            f"translation “{translation}” terlalu panjang. Pakai 1–2 kata yang umum (maksimal 3) "
            "dan sesuaikan kalimatnya."
        )
    if _keeps_english(source["vocab"], f"{translation} {core}"):
        soft.append(
            f"Arti masih memakai kata Inggris ([[{core}]]). Ganti dengan kata Indonesia; "
            "pertahankan hanya bila itu kata serapan yang memang umum."
        )

    item.update(
        part_of_speech=pos,
        pronunciation_ipa=ipa,
        translation=translation,
        phrase=phrase_en,
        phrase_en=phrase_en,
        phrase_id=re.sub(r"\s+", " ", f"{before}[[{core}]]{after}").strip(),
        bold_word=core,
        mismatch=mismatch,
        fixes=fixes,
        soft=soft,
    )
    return item, "", False


def _validate_batch(
    parsed: Any, batch: list[dict[str, str]], accent: str = DEFAULT_ACCENT
) -> tuple[list[dict], list[dict]]:
    """Check every returned card on its own, so one bad card never costs the other nine.

    Returns (notes, flagged): `notes` are usable cards in input order; `flagged` are rejected cards shaped like
    {"vocab", "phrase", "reason", "retry", "previous"}. Only an answer that is not a usable JSON array at all raises,
    so the caller can repeat the request.
    """
    if not isinstance(parsed, list):
        raise ValueError("Respons Gemini bukan JSON array.")

    expected: dict[str, dict[str, str]] = {}
    for item in batch:
        expected.setdefault(_normal_key(item["vocab"]), item)

    received: dict[str, dict] = {}
    for raw in parsed:
        if isinstance(raw, dict):
            received.setdefault(_normal_key(raw.get("vocab")), raw)  # unknown or repeated rows are ignored
    if not set(received) & set(expected):
        raise ValueError("Respons Gemini tidak memuat satu pun vocab yang diminta.")

    notes: list[dict] = []
    flagged: list[dict] = []
    for key, source in expected.items():
        raw = received.get(key)
        if raw is None:
            note, reason, retry, previous = None, "Gemini tidak mengembalikan hasil untuk kata ini.", True, {}
        else:
            note, reason, retry = _build_note(raw, source, accent)
            previous = _previous_answer(raw)
        if note is None:
            flagged.append(
                {"vocab": source["vocab"], "phrase": source["phrase"], "reason": reason,
                 "retry": retry, "previous": previous}
            )
        else:
            notes.append(note)
    return notes, flagged


# ─── Calling Gemini ──────────────────────────────────────────────────────────
_RATE_LIMIT_HINTS = ("429", "resource_exhausted", "quota", "rate limit")
_TRANSIENT_HINTS = (
    "500", "502", "503", "504", "unavailable", "overloaded", "deadline", "timeout", "timed out",
    "internal", "connection", "reset by peer",
)


def _first_line(exc: Exception) -> str:
    """Short error text. Some exceptions (e.g. httpx timeouts) have an empty message, so never index blindly."""
    text = str(exc).strip()
    first = text.splitlines()[0] if text else ""
    return (f"{type(exc).__name__}: {first}" if first else type(exc).__name__)[:240]


def _retry_delay(exc: Exception, attempt: int) -> int:
    """Seconds to wait before the next attempt: long for quota limits, medium for overload, short otherwise."""
    text = f"{type(exc).__name__} {exc}".lower()
    if any(hint in text for hint in _RATE_LIMIT_HINTS):
        return 15 + attempt * 10
    if any(hint in text for hint in _TRANSIENT_HINTS):
        return 5 + attempt * 5
    return 2


def _request_batch(
    batch: list[dict[str, str]], accent: str, feedback: dict[str, dict] | None = None
) -> tuple[list[dict], list[dict]]:
    """Ask Gemini about one batch and validate the answer. Raises RuntimeError once all attempts are used."""
    prompt = build_prompt(batch, accent, feedback)
    last_error = "Gemini tidak mengembalikan hasil yang valid."
    for attempt in range(MAX_RETRIES):
        try:
            response = _generate_content_with_key_rotation(
                prompt,
                config={
                    "response_mime_type": "application/json",
                    "max_output_tokens": MAX_OUTPUT_TOKENS,
                },
            )
            parsed = _parse_json(getattr(response, "text", None))
            return _validate_batch(parsed, batch, accent)
        except GeminiKeysExhaustedError as exc:
            # Do not waste the remaining retries by immediately reusing every exhausted key.
            last_error = _first_line(exc)
            break
        except Exception as exc:  # network, unreadable JSON, and other retryable failures
            last_error = _first_line(exc)
            if attempt < MAX_RETRIES - 1:
                time.sleep(_retry_delay(exc, attempt))
    raise RuntimeError(last_error)


_REVIEW_FIELDS = (
    "part_of_speech", "pronunciation_ipa", "translation", "phrase_en", "phrase_id", "bold_word"
)


def _review_prompt(batch: list[dict], accent: str) -> str:
    payload = []
    for note in batch:
        payload.append({
            "vocab": str(note.get("vocab", "")),
            "part_of_speech": str(note.get("part_of_speech", "")),
            "pronunciation_ipa": str(note.get("pronunciation_ipa", "")),
            "phrase_en": str(note.get("phrase_en") or note.get("phrase") or ""),
            "phrase_id": str(note.get("phrase_id", "")),
            "bold_word": str(note.get("bold_word", "")),
            "translation": str(note.get("translation", "")),
        })
    for item, note in zip(payload, batch):
        if note.get("soft"):
            item["problem"] = " ".join(note["soft"])
    return _REVIEW_PROMPT.replace("{accent}", accent).replace("{style}", _STYLE_RULES).replace(
        "{batch}", json.dumps(payload, ensure_ascii=False)
    )


def _request_review_batch(batch: list[dict], accent: str) -> tuple[list[dict], list[dict]]:
    """Review one batch. Structural/JSON failures are retried; item-level failures are handled per card."""
    prompt = _review_prompt(batch, accent)
    review_sources = [{"vocab": str(note.get("vocab", "")), "phrase": ""} for note in batch]
    last_error = "Respons reviewer tidak valid."
    for attempt in range(REVIEW_MAX_RETRIES):
        try:
            response = _generate_content_with_key_rotation(
                prompt,
                config={"response_mime_type": "application/json", "max_output_tokens": MAX_OUTPUT_TOKENS},
                model=REVIEW_MODEL_NAME,
            )
            parsed = _parse_json(getattr(response, "text", None))
            return _validate_batch(parsed, review_sources, accent)
        except GeminiKeysExhaustedError as exc:
            # Keep the already-generated cards; review_cards() will preserve originals on failure.
            last_error = _first_line(exc)
            break
        except Exception as exc:
            last_error = _first_line(exc)
            if attempt < REVIEW_MAX_RETRIES - 1:
                time.sleep(_retry_delay(exc, attempt))
    raise RuntimeError(last_error)


def _review_changes(original: dict, revised: dict) -> list[str]:
    labels = {
        "part_of_speech": "kelas kata",
        "pronunciation_ipa": "IPA",
        "translation": "padanan singkat",
        "phrase_en": "kalimat Inggris",
        "phrase_id": "terjemahan Indonesia",
    }
    return [labels[key] for key in labels if str(original.get(key, "")).strip() != str(revised.get(key, "")).strip()]


def review_cards(
    notes: list[dict], accent: str, batch_size: int = BATCH_SIZE
) -> list[dict]:
    """Stage 2: review generated cards. Any failed/invalid review falls back to that original card.

    The input order and count are preserved. A reviewer failure is never allowed to remove a usable generated card.
    """
    if not notes:
        return []

    reviewed_by_key: dict[str, dict] = {}
    batches = [notes[i:i + max(1, batch_size)] for i in range(0, len(notes), max(1, batch_size))]
    progress = st.progress(0.0)
    status = st.empty()

    for batch_no, batch in enumerate(batches, start=1):
        names = ", ".join(str(note.get("vocab", "")) for note in batch)
        status.info(f"📝 AI language review {batch_no}/{len(batches)} — {names}")
        try:
            validated, flagged = _request_review_batch(batch, accent)
            valid_by_key = {_normal_key(note.get("vocab")): note for note in validated}
            flagged_by_key = {_normal_key(item.get("vocab")): item for item in flagged}

            for original in batch:
                key = _normal_key(original.get("vocab"))
                revised = valid_by_key.get(key)
                if revised is None:
                    issue = flagged_by_key.get(key, {}).get("reason", "Reviewer tidak mengembalikan kartu yang valid.")
                    fallback = dict(original)
                    fallback["review_status"] = "original_preserved"
                    if flagged_by_key.get(key, {}).get("retry") is False:
                        fallback["doubt"] = issue  # the reviewer doubts the word itself
                    fallback["review_warning"] = f"AI review tidak berhasil: {issue}. Kartu hasil generate tetap dipakai."
                    fallback["warnings"] = list(dict.fromkeys(
                        list(fallback.get("warnings", [])) + [fallback["review_warning"]]
                    ))
                    reviewed_by_key[key] = fallback
                    logger.warning("AI review skipped for %s: %s", original.get("vocab"), issue)
                    continue

                # _validate_batch uses the same safe checks as generation, but a blank source phrase
                # allows the reviewer to correct an unnatural/incorrect example sentence when needed.
                final_note = dict(original)
                for field in _REVIEW_FIELDS:
                    if field in revised:
                        final_note[field] = revised[field]
                final_note["phrase"] = revised.get("phrase_en") or revised.get("phrase") or original.get("phrase", "")
                changes = _review_changes(original, final_note)
                final_note["review_status"] = "reviewed"
                final_note["mismatch"] = revised.get("mismatch", False)
                final_note["review_changes"] = changes
                final_note["review_warning"] = ""
                final_note["fixes"] = list(dict.fromkeys(
                    list(original.get("fixes", [])) + (["AI review: " + ", ".join(changes)] if changes else [])
                ))
                final_note["soft"] = list(revised.get("soft", []))
                # Revalidation after review supersedes the generation-stage soft warnings.
                final_note["warnings"] = list(dict.fromkeys(final_note["soft"]))
                reviewed_by_key[key] = final_note

        except Exception as exc:
            message = _first_line(exc)
            for original in batch:
                key = _normal_key(original.get("vocab"))
                fallback = dict(original)
                fallback["review_status"] = "original_preserved"
                fallback["review_warning"] = f"AI review gagal ({message}); kartu hasil generate tetap dipakai."
                fallback["warnings"] = list(dict.fromkeys(
                    list(fallback.get("warnings", [])) + [fallback["review_warning"]]
                ))
                reviewed_by_key[key] = fallback
                logger.warning("AI review failed for %s; original card retained: %s", original.get("vocab"), message)

        progress.progress(batch_no / max(1, len(batches)))
        if batch_no < len(batches):
            time.sleep(0.5)

    progress.empty()
    status.empty()
    # Return exactly one card per original input, preserving its original order.
    return [reviewed_by_key.get(_normal_key(note.get("vocab")), dict(note)) for note in notes]


def generate_cards(
    vocab_phrase_list: list[list[str]],
    ipa_accent: str,
    batch_size: int = BATCH_SIZE,
) -> dict[str, list[dict]]:
    """Generate only validated cards. Failed/review items remain New in the sheet.

    Round 0 asks Gemini for everything. Each repair round re-asks ONLY the cards that failed a check, together with
    the exact problem. Cards that still fail are listed with a reason; cards whose only remaining problem is a soft
    one (for example an incomplete highlight) are kept, with a warning, so a repair can never cost a card.
    """
    sources = [{"vocab": str(word).strip(), "phrase": str(phrase or "").strip()} for word, phrase in vocab_phrase_list]
    by_key = {_normal_key(source["vocab"]): source for source in sources}
    order = {key: position for position, key in enumerate(by_key)}
    accepted: dict[str, dict] = {}
    failures: dict[str, dict] = {}
    feedback: dict[str, dict] = {}
    pending = list(by_key.values())
    progress = st.progress(0.0)
    status = st.empty()
    total_rounds = 1 + REPAIR_ROUNDS

    for round_no in range(total_rounds):
        if not pending:
            break
        last_round = round_no == total_rounds - 1
        retry_next: list[dict] = []
        batches = [pending[i : i + batch_size] for i in range(0, len(pending), batch_size)]

        for batch_no, batch in enumerate(batches):
            names = ", ".join(item["vocab"] for item in batch)
            if round_no == 0:
                status.info(f"⏳ Batch {batch_no + 1}/{len(batches)} — {names}")
            else:
                status.info(f"🔧 Perbaikan {round_no}/{REPAIR_ROUNDS} — {names}")

            try:
                notes, flagged = _request_batch(batch, ipa_accent, feedback)
            except Exception as exc:
                notes, flagged = [], []
                for item in batch:
                    # Keep an earlier, more specific validation reason if there is one.
                    failures.setdefault(
                        _normal_key(item["vocab"]),
                        {"vocab": item["vocab"], "phrase": item["phrase"],
                         "reason": f"Gagal diproses setelah {MAX_RETRIES} percobaan. {exc}"},
                    )

            for note in notes:
                key = _normal_key(note["vocab"])
                accepted[key] = note
                failures.pop(key, None)
                if note["soft"] and not last_round:
                    feedback[key] = {"problem": " ".join(note["soft"]), "previous": _previous_answer(note)}
                    retry_next.append(by_key[key])

            for item in flagged:
                key = _normal_key(item["vocab"])
                if key in accepted:
                    continue  # an earlier version of this card (with only a soft problem) is still usable
                failures[key] = {"vocab": item["vocab"], "phrase": item["phrase"], "reason": item["reason"], "check": True}
                if item["retry"] and not last_round:
                    feedback[key] = {"problem": item["reason"]}
                    if item.get("previous"):
                        feedback[key]["previous"] = item["previous"]
                    retry_next.append(by_key[key])

            if round_no == 0:
                progress.progress((batch_no + 1) / max(1, len(batches)))
            if batch_no < len(batches) - 1:
                time.sleep(1)

        pending = retry_next

    for note in accepted.values():
        note["warnings"] = list(note.get("soft") or [])

    progress.empty()
    status.empty()

    # Stage 2: an independent language reviewer improves awkward English/Indonesian only when needed.
    # review_cards() always returns the same number and order of generated cards, even on API failure.
    generated_notes = [accepted[key] for key in sorted(accepted, key=order.__getitem__)]
    reviewed = review_cards(generated_notes, ipa_accent, batch_size=batch_size)

    # One more repair pass, telling the reviewer exactly what is still wrong.
    bad = [n for n in reviewed if n.get("soft") and not n.get("doubt")]
    if bad:
        fixed = {_normal_key(n["vocab"]): n for n in review_cards(bad, ipa_accent, batch_size=batch_size)}
        reviewed = [fixed.get(_normal_key(n["vocab"]), n) for n in reviewed]

    failed = [failures[key] for key in sorted(failures, key=order.__getitem__) if key not in accepted]
    success = []
    for note in reviewed:
        if note.get("doubt") or note.get("mismatch"):
            reason = note.get("doubt") or " ".join(note.get("soft") or [])
            failed.append({"vocab": note["vocab"], "phrase": note["phrase"], "reason": reason, "check": True})
        else:
            success.append(note)
    return {"success": success, "failed": failed}


def mark_check(items: list[dict]) -> None:
    """Flag words that need a human look. Saved at once, without waiting for Download."""
    st.session_state.check_save_error = ""
    reasons = {_normal_key(i["vocab"]): i["reason"] for i in items if i.get("check")}
    if not reasons:
        return
    try:
        load_vocab.clear()
        updated = load_vocab().copy()
        for index, word in updated["vocab"].items():
            if _normal_key(word) in reasons:
                updated.at[index, "status"] = "Check"
                updated.at[index, "note"] = reasons[_normal_key(word)]
        st.session_state.vocab_df = save_vocab(updated)
    except Exception as exc:
        st.session_state.check_save_error = str(exc) or type(exc).__name__


def apply_generation(df: pd.DataFrame, notes: list[dict]) -> pd.DataFrame:
    """Mark generated words Done and keep AI-written examples so they survive a reset or reload."""
    by_key = {_normal_key(note["vocab"]): note for note in notes}
    updated = df.copy()
    for index, row in updated.iterrows():
        note = by_key.get(_normal_key(row["vocab"]))
        if note is None:
            continue
        reviewed_phrase = str(note.get("phrase_en") or note.get("phrase") or "").strip()
        if reviewed_phrase:
            # Keep a corrected natural example in Sheets so it survives refresh/reset/regeneration.
            updated.at[index, "phrase"] = reviewed_phrase
        updated.at[index, "status"] = "Done"
        updated.at[index, "note"] = ""
    return updated


def mark_exported_done() -> None:
    """Runs when Download is pressed: only then are the exported words marked Done.

    If the session is lost before that (phone switches apps, page refresh, app restart), the words are still New.
    """
    try:
        load_vocab.clear()  # Start from the latest sheet so outside edits are not overwritten.
        st.session_state.vocab_df = save_vocab(
            apply_generation(load_vocab(), st.session_state.preview_notes)
        )
        st.session_state.generation_save_error = ""
    except Exception as exc:
        st.session_state.generation_save_error = str(exc) or type(exc).__name__


# ─── Build safe Anki HTML ────────────────────────────────────────────────────


def _regular_forms(word: str) -> set[str]:
    """Conservative regular inflections of one English word.

    Covers -s/-es, -ed, -ing, -er/-est, -ly, silent e (scope -> scoped, nicer), consonant + y (happy -> happier,
    happily), final-consonant doubling (stop -> stopped), -c -> -ck (panicked), -f/-fe -> -ves and -man -> -men.
    Forms that are not real words are harmless: they are only ever searched for, never shown."""
    word = (word or "").strip()
    if not word:
        return set()
    low = word.lower()
    forms = {word}
    if low.endswith("e"):
        stem = word[:-1]
        forms.update(word + suffix for suffix in ("s", "d", "r", "rs", "st", "ly", "able"))
        forms.update((stem + "ing", stem + "able"))
        if low.endswith(("ee", "ye", "oe")):
            forms.add(word + "ing")  # freeing, dyeing, toeing (not "freing")
        elif low.endswith("ie"):
            forms.add(word[:-2] + "ying")  # dying, lying, tying
        if low.endswith("le") and len(low) > 3:
            forms.add(stem + "y")  # gentle -> gently, simple -> simply
        if low.endswith("fe"):
            forms.add(word[:-2] + "ves")  # knife -> knives, life -> lives
    else:
        forms.update(word + suffix for suffix in ("s", "es", "ed", "ing", "er", "est", "ly"))
        if low.endswith("f"):
            forms.add(word[:-1] + "ves")  # wolf -> wolves, shelf -> shelves
    if low.endswith("y") and len(low) > 1 and low[-2] not in "aeiou":
        stem = word[:-1]
        forms.update(stem + suffix for suffix in ("ies", "ied", "ier", "iest", "ily"))  # happy -> happier, happily
    if low.endswith("c"):
        forms.update(word + suffix for suffix in ("ked", "king", "ky"))  # panic -> panicked, panicking
    if low.endswith("ic"):
        forms.add(word + "ally")  # basic -> basically
    if len(low) > 2 and low[-1].isalpha() and low[-1] not in "aeiouwxy" and low[-2] in "aeiou":
        doubled = word + word[-1]
        forms.update(doubled + suffix for suffix in ("ed", "ing", "er", "est"))  # stop -> stopped, annul -> annulled
    if low.endswith("man"):
        forms.add(word[:-3] + "men")  # woman -> women, gentleman -> gentlemen
    return forms


# Irregular verbs: "base past [participle]". They matter for phrasal verbs (wring out -> wrung out) and for
# example sentences the user typed himself, which must still be recognised when the vocab is the base form.
_IRREGULAR_VERBS = """
arise arose arisen; awake awoke awoken; be am is are was were been being; bear bore borne; beat beat beaten; become became;
begin began begun; bend bent; bet bet; bind bound; bite bit bitten; bleed bled; blow blew blown; break broke broken;
breed bred; bring brought; build built; burn burnt; burst burst; buy bought; cast cast; catch caught;
choose chose chosen; cling clung; come came; cost cost; creep crept; cut cut; deal dealt; dig dug; do did done;
draw drew drawn; dream dreamt; drink drank drunk; drive drove driven; eat ate eaten; fall fell fallen; feed fed;
feel felt; fight fought; find found; flee fled; fling flung; fly flew flown; forbid forbade forbidden;
forget forgot forgotten; forgive forgave forgiven; freeze froze frozen; get got gotten; give gave given;
go went gone; grind ground; grow grew grown; hang hung; have has had having; hear heard; hide hid hidden; hit hit; hold held;
hurt hurt; keep kept; kneel knelt; know knew known; lay laid; lead led; lean leant; leave left; lend lent; let let;
lie lay lain; light lit; lose lost; make made; mean meant; meet met; mislead misled; overcome overcame; pay paid;
put put; quit quit; read read; ride rode ridden; ring rang rung; rise rose risen; run ran; say said; see saw seen;
seek sought; sell sold; send sent; set set; sew sewed sewn; shake shook shaken; shed shed; shine shone; shoot shot;
show showed shown; shrink shrank shrunk; shut shut; sing sang sung; sink sank sunk; sit sat; sleep slept;
slide slid; sling slung; speak spoke spoken; speed sped; spend spent; spin spun; spit spat; split split;
spread spread; spring sprang sprung; stand stood; steal stole stolen; stick stuck; sting stung; stink stank stunk;
stride strode; strike struck; strive strove striven; swear swore sworn; sweep swept; swell swelled swollen;
swim swam swum; swing swung; take took taken; teach taught; tear tore torn; tell told; think thought;
throw threw thrown; thrust thrust; tread trod trodden; undergo underwent undergone; understand understood;
undo undid undone; upset upset; wake woke woken; wear wore worn; weave wove woven; weep wept; wet wet; win won;
wind wound; withdraw withdrew withdrawn; wring wrung; write wrote written
"""


# Irregular noun plurals: "singular plural". (-man -> -men and -f/-fe -> -ves are handled by _regular_forms.)
_IRREGULAR_PLURALS = """
child children; person people; foot feet; tooth teeth; goose geese; mouse mice; louse lice; ox oxen;
criterion criteria; phenomenon phenomena; bacterium bacteria; datum data; medium media; memorandum memoranda;
curriculum curricula; stratum strata; millennium millennia; referendum referenda; addendum addenda; erratum errata;
analysis analyses; crisis crises; thesis theses; hypothesis hypotheses; basis bases; diagnosis diagnoses;
oasis oases; axis axes; synopsis synopses; emphasis emphases; synthesis syntheses; paralysis paralyses;
stimulus stimuli; radius radii; fungus fungi; cactus cacti; nucleus nuclei; alumnus alumni; syllabus syllabi;
larva larvae; vertebra vertebrae; alga algae; formula formulae; antenna antennae; index indices; matrix matrices;
appendix appendices; vertex vertices; apex apices; genus genera; corpus corpora; cherub cherubim
"""


def _verb_forms(base: str) -> set[str]:
    """Third-person and -ing forms of an irregular verb's base, spelled exactly (no 'beer' for 'be')."""
    if base == "be":
        return set()  # listed in full in the table
    if re.search(r"(s|x|z|ch|sh|o)$", base):
        forms = {base + "es"}
    elif re.search(r"[^aeiou]y$", base):
        forms = {base[:-1] + "ies"}
    else:
        forms = {base + "s"}
    if base.endswith("ie"):
        forms.add(base[:-2] + "ying")
    elif base.endswith("e") and not base.endswith(("ee", "ye", "oe")):
        forms.add(base[:-1] + "ing")
    else:
        forms.add(base + "ing")
        if len(base) > 2 and base[-1] not in "aeiouwxy" and base[-2] in "aeiou" and base[-3] not in "aeiou":
            forms.add(base + base[-1] + "ing")
    return forms


def _build_irregular_lookup() -> dict[str, set[str]]:
    """form -> every form of the irregular word(s) it belongs to (a form shared by two rows gets both groups)."""
    lookup: dict[str, set[str]] = {}
    for table, extra in ((_IRREGULAR_VERBS, _verb_forms), (_IRREGULAR_PLURALS, lambda base: set())):
        for row in table.split(";"):
            forms = row.split()
            if forms:
                group = set(forms) | extra(forms[0])
                for form in forms:
                    lookup.setdefault(form, set()).update(group)
    return lookup


_IRREGULAR_LOOKUP = _build_irregular_lookup()


def _word_inflections(word: str) -> set[str]:
    """Return conservative common inflections of a single English word, irregular verbs and plurals included."""
    word = (word or "").strip()
    if not word:
        return set()
    irregular = _IRREGULAR_LOOKUP.get(word.casefold(), set())
    if word.casefold() == "be":
        return {word} | irregular  # all of its forms are irregular; suffix rules would only give bed, best, beer
    return _regular_forms(word) | irregular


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
    safe_before = _esc(text[:start])
    safe_word = _esc(text[start:end])
    safe_after = _esc(text[end:])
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
    return _esc(phrase)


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
            before = _esc(text[: marker.start()])
            middle = (
                _esc(leading)
                + f'<b><span style="color:{ORANGE};">{_esc(core)}</span></b>'
                + _esc(trailing)
            )
            after = _esc(text[marker.end() :])
            return before + middle + after

    # Fallback: exact phrase match only; safer to leave unbolded than guess.
    plain = text.replace("[[", "").replace("]]", "")
    word = str(bold_word or "").strip(_EDGE)
    if word:
        match = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", plain, flags=re.I)
        if match:
            return _highlight_html(plain, match.start(), match.end())
    return _esc(plain)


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
            f"<b>{_esc(meta)}</b></div>"
        )
    if meaning:
        parts.append(
            '<div style="margin:0 0 1.35em 0;line-height:1.5;">'
            f"<b>Meaning:</b> {_esc(meaning)}</div>"
        )
    if translated_sentence:
        parts.append(
            '<div style="margin:0.15em 0 0 0;line-height:1.65;">'
            f"{translated_sentence}</div>"
        )

    return "\n".join(parts)


def create_anki_tsv(notes: list[dict], make_front=build_front, make_back=build_back) -> bytes:
    lines = ["#separator:tab", "#html:true", "#columns:Front\tBack"]
    for note in notes:
        front = make_front(note).replace("\r", " ").replace("\n", " ").replace("\t", " ")
        back = make_back(note).replace("\r", " ").replace("\n", " ").replace("\t", " ")
        if front.startswith("#"):
            front = "&#35;" + front[1:]  # a line starting with # is a comment to Anki's importer: the card would vanish
        lines.append(f"{front}\t{back}")
    return ("\n".join(lines) + "\n").encode("utf-8")


# ─── Import from EPUB Enhancer (no Gemini: its own explanations are reused) ──
EPUB_NOTE = "EPUB"  # written in the note column of imported rows
_XHTML = "{http://www.w3.org/1999/xhtml}"


def _has_supabase() -> bool:
    try:
        return bool(st.secrets["supabase"]["url"] and st.secrets["supabase"]["key"])
    except Exception:
        return False


def _supabase_rows(params: dict) -> list[dict]:
    """Read every matching row of the EPUB Enhancer table, page by page. Read only."""
    base = str(st.secrets["supabase"]["url"]).strip().rstrip("/").removesuffix("/rest/v1")
    key = str(st.secrets["supabase"]["key"]).strip()
    headers = {"apikey": key}
    if key.startswith("eyJ"):  # an old service_role key also needs this header
        headers["Authorization"] = f"Bearer {key}"
    wanted = params.get("limit")
    rows: list[dict] = []
    while True:
        response = requests.get(
            f"{base}/rest/v1/epub_checkpoints",
            params={**params, "limit": wanted or 500, "offset": len(rows)},
            headers=headers, timeout=30,
        )
        if not response.ok:
            raise RuntimeError(f"Supabase error {response.status_code}: {response.text[:200]}")
        page = response.json()
        rows += page
        if wanted or not page:
            return rows


def _epub_word(
    vocab: Any, text: Any, phrase: Any, phrase_id: Any, arti: Any, konteks: Any, catatan: Any, kalimat: Any = "",
) -> dict[str, str]:
    """`phrase` is the example sentence; `kalimat` is the sentence from the book itself."""
    values = (vocab, text, phrase, phrase_id, arti, konteks, catatan, kalimat)
    clean = [" ".join(str(value or "").split()) for value in values]
    word = dict(zip(("vocab", "text", "phrase", "phrase_id", "arti", "konteks", "catatan", "kalimat"), clean))
    word["vocab"] = word["vocab"] or word["text"]
    return word


@st.cache_data(ttl=120, show_spinner=False)
def list_epub_books() -> list[tuple[str, str]]:
    """(book_sha256, label) for every book in the database, newest first."""
    rows = _supabase_rows({"select": "book_sha256,updated_at,title:settings->>title", "order": "run_id,batch_key"})

    books: dict[str, dict] = {}
    for row in rows:
        book = books.setdefault(row["book_sha256"], {"title": "", "updated": "", "batches": 0})
        book["title"] = book["title"] or row.get("title") or ""
        book["updated"] = max(book["updated"], str(row.get("updated_at", "")))
        book["batches"] += 1

    labels = []
    for sha, book in sorted(books.items(), key=lambda item: item[1]["updated"], reverse=True):
        name = book["title"]
        if not name:  # no title stored: show a few of its words instead
            sample = _supabase_rows({"book_sha256": f"eq.{sha}", "select": "result", "order": "batch_key", "limit": 2})
            words = [w.get("base", "") for row in sample for w in row["result"].get("words", [])]
            name = "Buku dengan kata: " + ", ".join(words[:4])
        labels.append((sha, f"{name} · {book['updated'][:10]} · {book['batches']} batch"))
    return labels


@st.cache_data(ttl=120, show_spinner=False)
def load_epub_book(book_sha256: str) -> list[dict[str, str]]:
    """All vocabulary saved for one book; the newest run comes first."""
    rows = _supabase_rows({
        "book_sha256": f"eq.{book_sha256}", "select": "result",
        "order": "updated_at.desc,run_id,batch_key",
    })
    return [
        _epub_word(
            w.get("base"), w.get("text"), w.get("contoh"), w.get("contoh_arti"),
            w.get("arti"), w.get("konteks"), w.get("catatan"), w.get("kalimat"),
        )
        for row in rows for w in row["result"].get("words", [])
    ]


def read_glossary(data: bytes) -> list[dict[str, str]]:
    """Vocabulary from the glossary pages of an enhanced EPUB; [] for any other EPUB."""
    words = []
    with zipfile.ZipFile(io.BytesIO(data)) as book:
        pages = [n for n in book.namelist() if re.fullmatch(r"eg_glossary_\d+\.xhtml", n.rsplit("/", 1)[-1])]
        for name in sorted(pages, key=lambda n: int(re.findall(r"\d+", n.rsplit("/", 1)[-1])[0])):
            for box in ElementTree.fromstring(book.read(name)).iter(f"{_XHTML}div"):
                paragraphs = box.findall(f"{_XHTML}p")
                heading = paragraphs[0].find(f"{_XHTML}strong") if paragraphs else None
                if heading is None:
                    continue  # a difficult-sentence entry
                fields = {}
                for paragraph in paragraphs[1:]:
                    label = paragraph.find(f"{_XHTML}em")
                    if label is not None and label.text:
                        fields[label.text.strip().rstrip(":")] = label.tail or ""
                    elif "Contoh" in fields and len(paragraph) == 0:  # "(terjemahan)" under Contoh
                        fields["terjemahan"] = (paragraph.text or "").strip().removeprefix("(").removesuffix(")")
                words.append(_epub_word(
                    heading.text, "", fields.get("Contoh"), fields.get("terjemahan"),
                    fields.get("Arti"), fields.get("Dalam konteks ini"), fields.get("Catatan"),
                    heading.get("title"),
                ))
    return words


# ─── Duplicate check ─────────────────────────────────────────────────────────
def _dup_key(value: Any) -> str:
    """'A  Stupor' and 'stupor' are the same entry."""
    return re.sub(r"^(?:a|an|the|to) (?=\S)", "", _normal_key(value).replace("’", "'"))


def _dup_forms(value: Any) -> set[str]:
    """Grammatical forms only (-s, -ed, -ing, irregular), so 'hard' never hides 'hardly'."""
    words = _dup_key(value).split()
    if not words:
        return set()
    forms = {" ".join(words)}
    for index in {0, len(words) - 1}:
        word = words[index]
        variants = {word + "es"} if re.search(r"(s|x|z|ch|sh|o)$", word) else {word + "s"}
        cvc = re.search(r"[^aeiou][aeiou][^aeiouwxy]$", word)
        if cvc:  # stop -> stopped
            variants |= {word + word[-1] + "ed", word + word[-1] + "ing"}
        if word.endswith("e"):  # care -> cared, caring
            variants |= {word + "d", word[:-1] + "ing"}
        elif not cvc or len(re.findall(r"[aeiouy]+", word)) > 1:  # "car" must not give "cared"
            variants |= {word + "ed", word + "ing"}
        if re.search(r"[^aeiou]y$", word):
            variants |= {word[:-1] + "ies", word[:-1] + "ied"}
        variants |= _IRREGULAR_LOOKUP.get(word, set())
        forms |= {" ".join(words[:index] + [v] + words[index + 1:]) for v in variants}
    return forms


def split_epub_words(words: list[dict], existing: list[str]) -> tuple[list[dict], list[tuple[dict, str]]]:
    """Split into (not in the sheet, [(word, the sheet entry it duplicates)]). Repeats inside the book are dropped."""
    exact: dict[str, str] = {}
    by_form: dict[str, str] = {}

    def remember(vocab: str) -> None:
        exact.setdefault(_dup_key(vocab), vocab)
        for form in _dup_forms(vocab):
            by_form.setdefault(form, vocab)

    for vocab in existing:
        remember(str(vocab))
    in_sheet = set(exact.values())
    new, skipped = [], []
    seen: set[str] = set()  # the database repeats a word once per batch that had it
    for word in words:
        if not word["vocab"] or _dup_key(word["vocab"]) in seen:
            continue
        seen.add(_dup_key(word["vocab"]))
        match = next((by_form[k] for k in map(_dup_key, (word["vocab"], word["text"])) if k in by_form), None)
        if match is None:
            match = next((exact[f] for f in _dup_forms(word["vocab"]) if f in exact), None)
        if match is None:
            new.append(word)
            remember(word["vocab"])
        elif match in in_sheet:
            skipped.append((word, match))
    return new, skipped


# ─── Cards and saving ────────────────────────────────────────────────────────
def build_epub_front(word: dict) -> str:
    vocab, phrase = word["vocab"], word["phrase"]
    front = f'<div style="margin:0 0 0.8em 0;line-height:1.5;"><b>{_esc(vocab)}</b></div>'
    if phrase:
        match = _find_vocab_match(phrase, vocab) or _find_vocab_match(phrase, word["text"])
        sentence = _highlight_html(phrase, match.start(), match.end()) if match else _esc(phrase)
        front += f'<div style="line-height:1.65;">{sentence}</div>'
    book = word.get("kalimat", "")
    if book:  # the passage that "Dalam konteks ini" talks about
        match = _find_vocab_match(book, word["text"]) or _find_vocab_match(book, vocab)
        sentence = _highlight_html(book, match.start(), match.end()) if match else _esc(book)
        front += f'<div style="margin:0.9em 0 0 0;line-height:1.6;font-size:0.9em;">📖 <i>{sentence}</i></div>'
    return front


def build_epub_back(word: dict) -> str:
    parts = ['<hr style="border:0;border-top:1px dashed #999;margin:0.35em 0 1.25em 0;">']
    if word["phrase_id"]:  # Indonesian version of the sentence on the front
        parts.append(f'<div style="margin:0 0 1.35em 0;line-height:1.65;"><i>({_esc(word["phrase_id"])})</i></div>')
    for label, field in (("Arti", "arti"), ("Dalam konteks ini", "konteks"), ("Catatan", "catatan")):
        if word[field]:
            parts.append(
                '<div style="margin:0 0 1.15em 0;line-height:1.5;">'
                f"<b>{label}:</b> {_esc(word[field])}</div>"
            )
    return "\n".join(parts)


def prepare_epub_export(export_id: tuple, words: list[dict], include_imported: bool) -> dict:
    """Compare the book with the latest sheet and build the Anki file. Nothing is written yet."""
    load_vocab.clear()
    sheet = load_vocab()
    st.session_state.vocab_df = sheet.copy()
    new, skipped = split_epub_words(words, sheet["vocab"].tolist())
    imported = set(sheet.loc[sheet["note"] == EPUB_NOTE, "vocab"])
    again = [word for word, match in skipped if match in imported] if include_imported else []
    cards = sorted(new + again, key=lambda word: word["vocab"].casefold())
    return {
        "id": export_id, "new": new, "skipped": skipped, "cards": cards, "saved": None, "error": "",
        "tsv": create_anki_tsv(cards, build_epub_front, build_epub_back),
        "name": f"epub_anki_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
    }


def save_epub_words() -> None:
    """Runs when Download is pressed, so words are never marked Done without a card file."""
    export = st.session_state.epub_export
    try:
        load_vocab.clear()
        sheet = load_vocab()
        fresh, _ = split_epub_words(export["new"], sheet["vocab"].tolist())
        if fresh:
            rows = [
                {"vocab": w["vocab"], "phrase": w["phrase"], "status": "Done", "note": EPUB_NOTE}
                for w in fresh
            ]
            st.session_state.vocab_df = save_vocab(pd.concat([sheet, pd.DataFrame(rows)], ignore_index=True))
        export["saved"] = (export["saved"] or 0) + len(fresh)
        export["error"] = ""
    except Exception as exc:
        export["error"] = str(exc) or type(exc).__name__


def render_epub_tab() -> None:
    st.subheader("Kartu dari EPUB Enhancer")
    upload = st.file_uploader(
        "Upload EPUB (hasil enhanced, atau EPUB asli yang pernah diproses)", type="epub", key="epub_file"
    )
    words: list[dict] = []
    source_id = ""
    try:
        if upload:
            data = upload.getvalue()
            source_id = hashlib.sha256(data).hexdigest()
            words = read_glossary(data)
            if not words and _has_supabase():
                words = load_epub_book(source_id)
            if not words:
                st.warning("Kosakata untuk EPUB ini tidak ditemukan, baik di glosarium maupun di database.")
        elif _has_supabase():
            books = dict(list_epub_books())
            if not books:
                st.info("Belum ada buku di database.")
                return
            chosen = st.selectbox(
                "Atau pilih buku dari database", list(books), index=None,
                format_func=books.get, placeholder="Pilih buku...", key="epub_book",
            )
            if chosen:
                source_id = chosen
                words = load_epub_book(chosen)
                if not words:
                    st.warning("Belum ada kosakata tersimpan untuk buku ini.")
        else:
            st.info("Untuk memilih buku dari database, tambahkan [supabase] url dan key ke Secrets aplikasi ini.")
    except Exception as exc:
        st.error(f"Gagal membaca kosakata EPUB: {exc}")
        return
    if not words:
        return

    include_imported = st.checkbox(
        "Sertakan lagi kata yang sudah pernah diimpor dari EPUB",
        help="Pakai ini kalau file kartu sebelumnya hilang. Tidak menambah baris baru di Sheets.",
    )
    export_id = (source_id, include_imported)
    export = st.session_state.get("epub_export")
    if not export or export["id"] != export_id:
        export = st.session_state.epub_export = prepare_epub_export(export_id, words, include_imported)

    left, right = st.columns(2)
    left.metric("Kata baru", len(export["new"]))
    right.metric("Sudah ada (dilewati)", len(export["skipped"]))

    if export["error"]:
        st.error(f"Kata belum tersimpan ke Sheets. Tekan Download sekali lagi. Detail: {export['error']}")
    elif export["saved"] is not None:
        st.success(f"✅ {export['saved']} kata ditambahkan ke Sheets.")

    if export["cards"]:
        st.download_button(
            f"📥 Download {len(export['cards'])} kartu Anki",
            data=export["tsv"], file_name=export["name"], mime="text/plain",
            on_click=save_epub_words, type="primary", use_container_width=True,
        )
        st.caption("Kata baru masuk ke Sheets (status Done) saat tombol Download ditekan.")
        with st.expander("👁️ Preview kartu (3 pertama)"):
            for word in export["cards"][:3]:
                st.markdown(f"**Front:** {build_epub_front(word)}", unsafe_allow_html=True)
                st.markdown(f"**Back:** {build_epub_back(word)}", unsafe_allow_html=True)
                st.divider()
    else:
        st.info("Tidak ada kata baru untuk dibuatkan kartu.")

    if export["skipped"]:
        with st.expander(f"Kata yang dilewati ({len(export['skipped'])})"):
            st.dataframe(
                pd.DataFrame(
                    [{"Di EPUB": word["vocab"], "Sudah ada di Sheets": match} for word, match in export["skipped"]]
                ),
                hide_index=True, use_container_width=True,
            )


# ─── Session state ───────────────────────────────────────────────────────────
# Load from Sheets only once per session. External edits are fetched with the
# explicit Refresh button below; do not call load_vocab() inside setdefault,
# because Python evaluates setdefault's default argument on every rerun.
if "vocab_df" not in st.session_state:
    st.session_state.vocab_df = load_vocab().copy()
st.session_state.setdefault("csv_bytes", None)
st.session_state.setdefault("export_name", "")
st.session_state.setdefault("preview_notes", [])
st.session_state.setdefault("generation_failures", [])
st.session_state.setdefault("generation_save_error", "")
st.session_state.setdefault("retry_words", {})  # vocab key -> why it is offered again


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
            st.session_state.pop("epub_export", None)
            list_epub_books.clear()
            load_epub_book.clear()
            st.toast("Data berhasil dimuat ulang dari Google Sheets.")
            st.rerun()
        except Exception as exc:
            st.error(f"Gagal memuat ulang Google Sheets: {exc}")

st.caption("Perubahan yang dibuat langsung di Google Sheets akan muncul setelah menekan **Refresh Sheets**.")
if not app_password():
    st.warning("No APP_PASSWORD in Secrets: anyone with the link can use this app.")

df = st.session_state.vocab_df
total = len(df)
new_count = int((df["status"] == "New").sum())
done_count = int((df["status"] == "Done").sum())

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("Total", total)
metric2.metric("New ✨", new_count)
metric3.metric("Done ✅", done_count)
metric4.metric("Check 🚩", int((df["status"] == "Check").sum()))

tab_add, tab_vocab, tab_generate, tab_epub = st.tabs(
    ["➕ Add", "📖 Vocabulary", "📇 Generate", "📕 EPUB"]
)


with tab_epub:
    render_epub_tab()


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
        if not word:
            st.error("Masukkan vocabulary terlebih dahulu.")
        else:
            try:
                sheet = latest_vocab()
                if _normal_key(word) in {_normal_key(value) for value in sheet["vocab"]}:
                    st.warning(f"'{word}' sudah ada.")
                else:
                    updated = pd.concat(
                        [sheet, pd.DataFrame([{"vocab": word, "phrase": phrase, "status": "New"}])],
                        ignore_index=True,
                    )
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
        sheet = latest_vocab()
        seen = {_normal_key(value) for value in sheet["vocab"]}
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
            updated = pd.concat([sheet, pd.DataFrame(new_rows)], ignore_index=True)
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
        "Tampilkan", ["New", "Done", "Check", "All"], horizontal=True,
        index=3, key="vocab_filter"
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
                "Status", options=STATUSES, required=True
            ),
        },
    )

    delete_count = int(edited_df["delete"].sum())
    if delete_count:
        st.warning(f"{delete_count} kata akan dihapus saat Save Changes.")

    save_col, reset_col = st.columns(2)
    if save_col.button("💾 Save Changes", type="primary", use_container_width=True):
        updated = merge_edits(latest_vocab(), st.session_state.vocab_df, edited_df)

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
        st.session_state.confirm_reset = True

    if st.session_state.get("confirm_reset"):
        st.warning(f"Yakin? Status SEMUA kata ({total}) akan menjadi New, dan catatan Check dihapus.")
        yes_col, no_col = st.columns(2)
        if no_col.button("Batal", use_container_width=True):
            st.session_state.confirm_reset = False
            st.rerun()
        if yes_col.button("✅ Ya, reset semua", use_container_width=True):
            st.session_state.confirm_reset = False
            try:
                updated = latest_vocab()
                updated["status"] = "New"
                updated.loc[updated["note"] != EPUB_NOTE, "note"] = ""  # keep the EPUB mark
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
                file_name=st.session_state.export_name,
                mime="text/plain",
                on_click=mark_exported_done,
                use_container_width=True,
            )
            st.info("Status kata baru jadi Done setelah tombol Download ditekan.")
            st.caption(
                "Impor ke Anki: File → Import → pilih file → separator Tab → aktifkan Allow HTML."
            )
        else:
            st.error(
                f"{len(st.session_state.generation_failures)} kata yang diproses tidak lolos validasi "
                "dan statusnya tidak berubah. Kata lain juga tidak berubah."
            )

        if st.session_state.generation_save_error:
            st.error(
                "Kartu berhasil dibuat, tetapi perubahan belum dipastikan tersimpan ke Google Sheets. "
                "Tekan Download sekali lagi untuk mencoba menyimpan status. "
                f"Detail: {st.session_state.generation_save_error}"
            )

        if st.session_state.get("check_save_error"):
            st.error(f"Status Check gagal disimpan: {st.session_state.check_save_error}")

        auto_fixed = [note for note in st.session_state.preview_notes if note.get("fixes")]
        if auto_fixed:
            st.caption(f"🔧 {len(auto_fixed)} kartu mendapat perbaikan otomatis atau sentuhan dari AI reviewer.")

        reviewer_fallbacks = [note for note in st.session_state.preview_notes if note.get("review_status") == "original_preserved"]
        if reviewer_fallbacks:
            st.warning(f"AI review gagal untuk {len(reviewer_fallbacks)} kartu. Kartu hasil generate asli tetap dipakai dan tidak dihapus.")

        needs_look = [note for note in st.session_state.preview_notes if note.get("warnings")]
        if needs_look:
            with st.expander(f"👀 {len(needs_look)} kartu sebaiknya dicek manual", expanded=True):
                for note in needs_look:
                    st.markdown(
                        f"**{_esc(note['vocab'])}** — {_esc(' '.join(note['warnings']))}",
                        unsafe_allow_html=True,
                    )

        if st.session_state.generation_failures:
            with st.expander(
                f"⚠️ {len(st.session_state.generation_failures)} kata perlu dicoba lagi / diperiksa",
                expanded=True,
            ):
                for failure in st.session_state.generation_failures:
                    st.markdown(
                        f"**{_esc(failure['vocab'])}** — {_esc(failure['reason'])}",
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
            # Cards with warnings are exported and become Done on Download, so remember
            # them here; otherwise only the outright failures (still New) would come back.
            retry = {
                _normal_key(note["vocab"]):
                    "📝 Review gagal" if note.get("review_status") == "original_preserved" else "👀 Perlu dicek"
                for note in st.session_state.preview_notes if note.get("warnings")
            }
            retry.update({_normal_key(item["vocab"]): "❌ Gagal" for item in st.session_state.generation_failures if not item.get("check")})
            st.session_state.retry_words = retry
            st.session_state.csv_bytes = None
            st.session_state.preview_notes = []
            st.session_state.generation_failures = []
            st.session_state.generation_save_error = ""
            st.rerun()

    else:
        retry_words = st.session_state.retry_words
        all_df = st.session_state.vocab_df
        is_retry = all_df["vocab"].map(_normal_key).isin(list(retry_words))
        new_df = all_df[(all_df["status"] == "New") | is_retry].copy()

        if new_df.empty:
            st.warning(
                "Tidak ada kata berstatus New. Tab Generate hanya menampilkan kata dengan status New. "
                "Kata berstatus Done tetap terlihat di tab Vocabulary (pilih All). "
                "Tambahkan kata baru atau reset status jika ingin membuat ulang kartunya."
            )
        else:
            st.subheader("Generate Anki Cards")
            st.caption("Alur: AI generation → AI language review → validasi → Anki TSV. Terjemahan Indonesia diprioritaskan agar simpel dan natural.")
            ipa_accent = st.selectbox(
                "IPA accent",
                ACCENTS,
                index=0,
                help="Pilih satu aksen agar notasi IPA konsisten dalam satu batch.",
            )
            st.write("**Pilih kata yang mau dibuatkan kartu:**")
            selection_df = new_df[["vocab", "phrase"]].copy()
            selection_df.insert(0, "Export", True)
            if retry_words:
                notes_column = selection_df["vocab"].map(lambda word: retry_words.get(_normal_key(word), ""))
                selection_df.insert(2, "Catatan", notes_column)
                # Words that had trouble go to the top of the table.
                selection_df = selection_df.sort_values("Catatan", key=lambda col: col == "", kind="stable")
            edited_selection = st.data_editor(
                selection_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Export": st.column_config.CheckboxColumn("Export?", required=True),
                    "vocab": st.column_config.TextColumn("Word", required=True),
                    "Catatan": st.column_config.TextColumn("Catatan", disabled=True),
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

                    st.session_state.retry_words = {}
                    st.session_state.preview_notes = success_notes
                    st.session_state.generation_failures = failed_items
                    st.session_state.csv_bytes = create_anki_tsv(success_notes) if success_notes else None

                    st.session_state.export_name = f"vocab_anki_{datetime.now().strftime('%Y%m%d_%H%M')}.txt"
                    # Words are NOT marked Done here; see mark_exported_done().
                    st.session_state.generation_save_error = ""
                    mark_check(failed_items)
                    st.rerun()
            else:
                st.warning("Pilih minimal satu kata.")
