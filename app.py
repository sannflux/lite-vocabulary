"""
📚 Vocab App — Anki CSV Generator (Google Sheets edition)
Tabs: Add | Vocabulary | Generate
Card: Front = Phrase (vocab bolded orange)
      Back  = Phrase + dashed hr + POS + IPA + Indonesian sentence translation
Output: Tab-separated .txt for Anki basic import
"""

import streamlit as st
import pandas as pd
import json, re, time, io, math
import google.generativeai as genai
import gspread
from google.oauth2.service_account import Credentials
from datetime import datetime

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="📚 Vocab App", layout="centered", page_icon="📚")

# ─── Secrets ─────────────────────────────────────────────────────────────────
try:
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    SPREADSHEET_ID = st.secrets["SPREADSHEET_ID"]
    _GCP_INFO      = st.secrets["gcp_service_account"]
except KeyError as e:
    st.error(f"Missing secret: {e}. Check your .streamlit/secrets.toml")
    st.stop()

# ─── Google Sheets ────────────────────────────────────────────────────────────
@st.cache_resource
def get_sheet():
    creds = Credentials.from_service_account_info(
        dict(_GCP_INFO),
        scopes=[
            "https://www.googleapis.com/auth/spreadsheets",
            "https://www.googleapis.com/auth/drive",
        ],
    )
    client = gspread.authorize(creds)
    return client.open_by_key(SPREADSHEET_ID).worksheet("vocabulary")


@st.cache_data(ttl=300)
def load_vocab() -> pd.DataFrame:
    try:
        sheet = get_sheet()
        rows  = sheet.get_all_records(default_blank="")
    except Exception as e:
        st.error(f"Could not load sheet: {e}")
        st.stop()

    if not rows:
        return pd.DataFrame(columns=["vocab", "phrase", "status"])

    df = pd.DataFrame(rows).astype(str)
    for col, default in [("vocab", ""), ("phrase", ""), ("status", "New")]:
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].fillna(default).replace("nan", default)

    df = (
        df[["vocab", "phrase", "status"]]
        .pipe(lambda d: d[d["vocab"].str.strip().str.len() > 0])
        .sort_values("vocab", ignore_index=True)
    )
    return df


def save_vocab(df: pd.DataFrame):
    clean = (
        df[["vocab", "phrase", "status"]]
        .copy()
        .pipe(lambda d: d[d["vocab"].astype(str).str.strip().str.len() > 0])
        .drop_duplicates("vocab", keep="last")
        .fillna("")
    )
    sheet = get_sheet()
    sheet.clear()
    data = [clean.columns.tolist()] + clean.astype(str).values.tolist()
    sheet.update(data, value_input_option="RAW")
    load_vocab.clear()


# ─── Gemini ──────────────────────────────────────────────────────────────────
@st.cache_resource
def get_gemini():
    genai.configure(api_key=GEMINI_API_KEY)
    return genai.GenerativeModel(
        "gemini-3.5-flash-lite",
        generation_config={"response_mime_type": "application/json", "temperature": 0.1},
    )

gemini = get_gemini()

# ─── AI Prompt ───────────────────────────────────────────────────────────────
_PROMPT = """Kamu adalah kamus dwibahasa Inggris-Indonesia untuk penutur asli Indonesia. Untuk setiap item di bawah,
kembalikan JSON array (urutan & jumlah sama dengan input).

KONTEKS PENTING:
- Jika field "phrase" pada input TIDAK kosong, gunakan kalimat itu sebagai KONTEKS untuk menentukan arti vocab yang paling tepat.
- Jika field "phrase" pada input KOSONG, WAJIB buat sendiri 1 kalimat Inggris pendek yang jelas menunjukkan makna vocab.

GAYA TERJEMAHAN (SANGAT PENTING):
- Gunakan kata yang UMUM dan akrab di telinga orang Indonesia sehari-hari, seperti yang dipakai di percakapan, berita, atau media populer.
- HINDARI kata kuno, sastra, terlalu baku, atau jarang dipakai (contoh: "tatkala", "gerangan", "bersua", "dwiwarna", "jemala").
- HINDARI terjemahan kata per kata (harfiah) yang terdengar kaku atau seperti hasil mesin.
- Jika tidak ada padanan satu kata yang natural, pakai frasa pendek yang lazim diucapkan orang.
- Kata serapan yang sudah umum boleh dipakai (contoh: "efektif", "kritis"), tetapi jangan membuat kata serapan yang terdengar asing.
- Sebelum menjawab, tanyakan pada diri sendiri: "Apakah orang Indonesia biasa akan mengucapkan ini?" Jika tidak, ganti.

FORMAT OUTPUT:
[
  {{
    "vocab": "sama seperti input",
    "part_of_speech": "Noun / Verb / Adjective / Adverb",
    "pronunciation_ipa": "/notasi IPA/",
    "translation": "terjemahan vocab ke Bahasa Indonesia, 1-3 kata, paling umum dipakai dan sesuai konteks",
    "phrase_en": "WAJIB DIISI. Salin SAMA PERSIS dari field phrase di input jika ada. Jika kosong, buat 1 kalimat Inggris yang: (1) memberikan konteks situasi yang cukup sehingga pembaca bisa menebak arti vocab dari clue sekitarnya, (2) TIDAK menjelaskan arti vocab secara langsung, (3) gunakan kata-kata sederhana di luar vocab itu sendiri.",
    "phrase_id": "Terjemahan phrase_en ke Bahasa Indonesia yang NATURAL, seperti diucapkan penutur asli, bukan terjemahan harfiah. Gunakan kata yang sama dengan field translation. Bungkus terjemahan vocab dengan [[ ]] sesuai ATURAN PENANDA di bawah.",
    "bold_word": "Salin PERSIS isi [[ ]] dari phrase_id, tanpa tanda baca."
  }}
]

ATURAN PENANDA [[ ]] (SANGAT PENTING, bagian ini yang akan ditebalkan di kartu):
- Di phrase_id, bungkus dengan [[ ]] HANYA kata/frasa Indonesia yang menerjemahkan vocab itu sendiri, yaitu yang sejajar dengan vocab di kalimat Inggris. Tepat SATU pasang [[ ]].
- Kata Inggris lain yang BUKAN vocab (misalnya "a bit", "very", "so", "too", "not") TIDAK ikut dibungkus, walaupun terjemahannya menempel di sebelah vocab.
- JANGAN masukkan tanda baca (. , ! ?) ke dalam [[ ]].
- Jika kata yang sama muncul lebih dari sekali di phrase_id, taruh [[ ]] hanya pada kemunculan yang menerjemahkan vocab.
- Contoh 1:
  vocab=peckish
  phrase_en=I only had a small breakfast, so I am feeling a bit peckish now.
  phrase_id=Tadi sarapan saya cuma sedikit, jadi sekarang saya merasa sedikit [[lapar]].
  bold_word=lapar
- Contoh 2:
  vocab=disciples
  phrase_en=The master taught wisdom to his disciples.
  phrase_id=Sang guru mengajarkan kebijaksanaan kepada [[murid-muridnya]].
  bold_word=murid-muridnya

CONTOH TERJEMAHAN:
- vocab=ephemeral → BURUK: "fana" / BAIK: "sementara", "hanya sebentar"
- vocab=ubiquitous → BURUK: "serba hadir" / BAIK: "ada di mana-mana"
- vocab=mundane → BURUK: "keduniawian" / BAIK: "biasa saja", "membosankan"
- vocab=scrutinize → BURUK: "menelisik" / BAIK: "memeriksa dengan teliti"

ATURAN WAJIB:
- phrase_en  : WAJIB DIISI, tidak boleh kosong, tanpa [[ ]]
- phrase_id  : WAJIB mengandung tepat satu pasang [[ ]]
- bold_word  : sama persis dengan isi [[ ]] di phrase_id
- JANGAN tambahkan tag HTML apapun
- Output HANYA array JSON, tanpa teks tambahan apapun

INPUT:
{batch}"""



def _parse_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


def generate_cards(vocab_phrase_list: list, batch_size: int = 10) -> list:
    all_data = []
    batches  = [vocab_phrase_list[i : i + batch_size] for i in range(0, len(vocab_phrase_list), batch_size)]
    prog     = st.progress(0.0)
    status   = st.empty()

    for idx, batch in enumerate(batches):
        words = ", ".join(v[0] for v in batch)
        status.info(f"⏳ Batch {idx + 1} / {len(batches)} — {words}")

        batch_dicts = [{"vocab": v[0], "phrase": v[1]} for v in batch]
        prompt      = _PROMPT.format(batch=json.dumps(batch_dicts, ensure_ascii=False))
        success     = False

        for attempt in range(3):
            try:
                resp   = gemini.generate_content(prompt)
                parsed = _parse_json(resp.text)
                if isinstance(parsed, list) and parsed:
                    phrase_map = {item["vocab"]: item["phrase"] for item in batch_dicts}
                    for item in parsed:
                        original_phrase = phrase_map.get(item.get("vocab", ""), "")
                        # Pakai phrase dari input jika ada, fallback ke phrase_en buatan Gemini
                        item["phrase"] = original_phrase if original_phrase else _plain(item.get("phrase_en", ""))
                    all_data.extend(parsed)
                    success = True
                    break
            except Exception as exc:
                wait = 15 + attempt * 5 if "429" in str(exc) else 2
                time.sleep(wait)

        if not success:
            for item in batch_dicts:
                all_data.append({
                    "vocab": item["vocab"],
                    "phrase": item["phrase"],
                    "part_of_speech": "",
                    "pronunciation_ipa": "",
                    "phrase_id": "",
                })

        prog.progress((idx + 1) / len(batches))
        if idx < len(batches) - 1:
            time.sleep(1)

    prog.empty()
    status.empty()
    return all_data


# ─── Build HTML card sides ────────────────────────────────────────────────────
_MARK_RE = re.compile(r"\[\[(.+?)\]\]", re.DOTALL)   # [[kata]] dari Gemini
_EDGE    = " \t\n.,;:!?\"'“”‘’()…—"                    # spasi & tanda baca: jangan ikut di-bold


def _unmark(text: str) -> str:
    """Hapus penanda [[ ]] (spasi di sekitarnya tetap)."""
    return re.sub(r"\[\[|\]\]", "", text or "")


def _plain(text: str) -> str:
    """Teks polos: tanpa penanda [[ ]] dan tanpa tag <b>."""
    return _unmark(re.sub(r"</?b>", "", text or "")).strip()


def _bold_vocab(phrase: str, vocab: str) -> str:
    """Wrap vocab word in phrase with <b> tag. Tries exact match first,
    then falls back to prefix match to handle inflected forms (perish→perished)."""
    # 1) Exact word-boundary match
    result, count = re.subn(rf'(?i)\b({re.escape(vocab)})\b', r'<b>\1</b>', phrase, count=1)
    if count:
        return result
    # 2) Prefix match: vocab as prefix of a longer word (perish → perished/perishes)
    result, count = re.subn(rf'(?i)\b({re.escape(vocab)}\w*)', r'<b>\1</b>', phrase, count=1)
    if count:
        return result
    return phrase


def build_front(note: dict) -> str:
    vocab  = note.get("vocab", "").strip()
    phrase = note.get("phrase", "").strip()
    # Only bold the vocab word inside the sentence
    if phrase:
        return _bold_vocab(phrase, vocab)
    return f"<b>{vocab}</b>"


def _rel_pos(phrase: str, vocab: str):
    """Posisi relatif (0..1) vocab di kalimat Inggris. Dipakai untuk memilih
    kemunculan yang benar kalau sebuah kata muncul dua kali di kalimat Indonesia."""
    phrase, vocab = (phrase or "").strip(), (vocab or "").strip()
    if not phrase or not vocab:
        return None
    m = re.search(rf"(?i)\b{re.escape(vocab)}\w*", phrase)
    return m.start() / len(phrase) if m else None


def _bold_translation(phrase_id: str, bold_word: str = "", hint=None) -> str:
    """Kalimat Indonesia (HTML) dengan terjemahan vocab dibungkus <b>.

    1) Utama: Gemini menandai kata itu sendiri dengan [[ ]], jadi posisinya pasti
       (tidak ada tebak-tebakan kalau kata yang sama muncul dua kali).
    2) Cadangan (penanda tidak ada): cari bold_word sebagai KATA UTUH, tidak pernah
       di tengah kata lain. Kalau muncul >1 kali, ambil yang paling dekat dengan posisi
       vocab di kalimat Inggris (hint).
    Tanda baca & spasi tidak pernah ikut di-bold. Kalau tidak ketemu: tanpa bold
    (lebih baik tanpa bold daripada bold yang salah).
    """
    text = re.sub(r"</?b>", "", phrase_id or "").strip()
    if not text:
        return ""

    # 1) [[ ]] marker
    marks  = [m for m in _MARK_RE.finditer(text) if len(m.group(1).split()) <= 6]
    bolded = False
    if marks:
        out, last = [], 0
        for m in marks:
            inner = m.group(1)
            core  = inner.strip(_EDGE)
            out.append(_unmark(text[last:m.start()]))
            if core:
                lead  = inner[: len(inner) - len(inner.lstrip(_EDGE))]
                trail = inner[len(lead) + len(core):]
                out.append(f"{lead}<b>{core}</b>{trail}")
                bolded = True
            else:
                out.append(inner)
            last = m.end()
        out.append(_unmark(text[last:]))
        if bolded:
            return "".join(out)

    # 2) Fallback: bold_word sebagai kata utuh
    text = _unmark(text)
    word = _plain(bold_word).strip(_EDGE)
    if not word:
        return text
    esc  = re.escape(word)
    hits = []
    for pat in (rf"(?<!\w){esc}(?!\w)", rf"(?<!\w){esc}nya(?!\w)"):
        hits = list(re.finditer(pat, text, flags=re.I))
        if hits:
            break
    if not hits:
        return text
    best = hits[0]
    if len(hits) > 1 and hint is not None:
        best = min(hits, key=lambda h: abs(h.start() / len(text) - hint))
    return f"{text[:best.start()]}<b>{best.group(0)}</b>{text[best.end():]}"


def _back_sentence(note: dict) -> str:
    """Kalimat Indonesia untuk sisi belakang kartu, dengan bold yang benar."""
    return _bold_translation(
        note.get("phrase_id", ""),
        note.get("bold_word", ""),
        _rel_pos(note.get("phrase", ""), note.get("vocab", "")),
    )


def _bold_missing(notes: list) -> list:
    """Vocab yang kalimat Indonesia-nya TIDAK punya kata ter-bold sama sekali."""
    return [
        n.get("vocab", "?")
        for n in notes
        if n.get("phrase_id", "").strip() and "<b>" not in _back_sentence(n)
    ]


def _md(html: str) -> str:
    """<b>x</b> → **x** untuk preview di st.markdown."""
    return re.sub(r"</?b>", "**", html or "")


def build_back(note: dict) -> str:
    pos = note.get("part_of_speech", "").strip()
    ipa = note.get("pronunciation_ipa", "").strip()

    if pos and ipa:
        meta = f"<b>{pos}</b>. {ipa}"
    elif pos:
        meta = f"<b>{pos}</b>"
    else:
        meta = ipa

    phrase_id_html = _back_sentence(note)

    parts = []
    if meta:
        parts.append(meta)
    if phrase_id_html:
        parts.append(f"<br>{phrase_id_html}")

    return "<br>".join(parts)


# ─── Create Anki tab-separated CSV ───────────────────────────────────────────
def create_anki_csv(notes: list) -> bytes:
    lines = ["#separator:tab", "#html:true", "#columns:Front\tBack"]
    for note in notes:
        front = build_front(note).replace("\n", "").replace("\t", " ")
        back  = build_back(note).replace("\n", "").replace("\t", " ")
        lines.append(f"{front}\t{back}")
    return "\n".join(lines).encode("utf-8")


# ─── Session state ────────────────────────────────────────────────────────────
st.session_state.setdefault("vocab_df",      load_vocab().copy())
st.session_state.setdefault("csv_bytes",     None)
st.session_state.setdefault("preview_notes", [])

# ─── Header ───────────────────────────────────────────────────────────────────
st.title("📚 Vocab App")

df      = st.session_state.vocab_df
total   = len(df)
new_ct  = int((df["status"] == "New").sum())
done_ct = int((df["status"] == "Done").sum())

m1, m2, m3 = st.columns(3)
m1.metric("Total",  total)
m2.metric("New ✨",  new_ct)
m3.metric("Done ✅", done_ct)

# ─── Tabs ─────────────────────────────────────────────────────────────────────
tab_add, tab_vocab, tab_gen = st.tabs([
    "➕ Add",
    f"📖 Vocabulary ({total})",
    f"📇 Generate ({new_ct} New)",
])

# ══════════════════════════════════════════════════════════════
#  TAB 1 — ADD
# ══════════════════════════════════════════════════════════════
with tab_add:
    st.subheader("Add a word")

    v_in = st.text_input("Word", placeholder="e.g. submersible", key="t1_vocab")
    p_in = st.text_input(
        "Example sentence (optional)",
        placeholder="A submersible can explore the deep ocean floor.",
        key="t1_phrase",
    )

    if st.button("💾 Save", type="primary", use_container_width=True):
        v = v_in.strip().lower()
        p = p_in.strip()
        if not v:
            st.error("Please enter a word.")
        elif (st.session_state.vocab_df["vocab"] == v).any():
            st.warning(f"'{v}' already exists.")
        else:
            row = pd.DataFrame([{"vocab": v, "phrase": p, "status": "New"}])
            st.session_state.vocab_df = pd.concat(
                [st.session_state.vocab_df, row], ignore_index=True
            )
            save_vocab(st.session_state.vocab_df)
            st.success(f"✅ '{v}' saved!")
            st.rerun()

    st.divider()
    st.subheader("Bulk add")
    st.caption("Satu kata per baris. Atau: `kata, kalimat contoh`")

    bulk_text = st.text_area(
        "Words",
        height=150,
        placeholder="apple\nsubmersible, A submersible can explore the deep ocean floor.\nephemeral",
        key="t1_bulk",
        label_visibility="collapsed",
    )

    if st.button("➕ Add All", use_container_width=True):
        added, skipped, new_rows = 0, 0, []
        for line in bulk_text.strip().splitlines():
            parts = line.strip().split(",", 1)
            v = parts[0].strip().lower()
            p = parts[1].strip() if len(parts) > 1 else ""
            if not v:
                continue
            if (st.session_state.vocab_df["vocab"] == v).any():
                skipped += 1
                continue
            new_rows.append({"vocab": v, "phrase": p, "status": "New"})
            added += 1

        if added:
            st.session_state.vocab_df = pd.concat(
                [st.session_state.vocab_df, pd.DataFrame(new_rows)], ignore_index=True
            )
            save_vocab(st.session_state.vocab_df)
            msg = f"✅ Added {added} word(s)."
            if skipped:
                msg += f" Skipped {skipped} duplicate(s)."
            st.success(msg)
            st.rerun()
        elif skipped:
            st.warning(f"All {skipped} word(s) already exist.")
        else:
            st.warning("No valid words found in the input.")

# ══════════════════════════════════════════════════════════════
#  TAB 2 — VOCABULARY
# ══════════════════════════════════════════════════════════════
with tab_vocab:
    st.subheader(f"Vocabulary ({total} words)")

    search  = st.text_input("🔎 Search", "", key="t2_search").strip().lower()
    status_filter = st.radio("Tampilkan", ["New", "Done", "All"], horizontal=True, key="t2_status")
    show_df = st.session_state.vocab_df.copy()
    if status_filter != "All":
        show_df = show_df[show_df["status"] == status_filter]
    if search:
        show_df = show_df[show_df["vocab"].str.contains(search, case=False, na=False)]

    st.caption(f"{len(show_df)} dari {total} kata · scroll di dalam tabel untuk lihat semua")

    # A real checkbox column: ticks stay when you tap other cells
    show_df.insert(0, "delete", False)
    edited_df = st.data_editor(
        show_df,
        num_rows="fixed",
        height=600,
        use_container_width=True,
        hide_index=True,
        column_config={
            "delete": st.column_config.CheckboxColumn("🗑️", width="small"),
            "status": st.column_config.SelectboxColumn(
                "Status", options=["New", "Done"], required=True
            ),
        },
    )

    n_del = int(edited_df["delete"].sum())
    if n_del:
        st.warning(f"{n_del} kata akan dihapus saat Save Changes.")

    col_save, col_reset = st.columns(2)

    if col_save.button("💾 Save Changes", type="primary", use_container_width=True):
        full = st.session_state.vocab_df.copy()
        cols = ["vocab", "phrase", "status"]
        full.loc[edited_df.index, cols] = edited_df[cols].fillna("").values
        full = full.drop(index=edited_df.index[edited_df["delete"]]).reset_index(drop=True)

        st.session_state.vocab_df = full
        save_vocab(full)
        st.toast("✅ Saved to Google Sheets!")
        st.rerun()

    if col_reset.button("🔄 Reset All to New", use_container_width=True):
        st.session_state.vocab_df["status"] = "New"
        save_vocab(st.session_state.vocab_df)
        st.toast("🔄 All reset to New!")
        st.rerun()

    st.divider()
    st.download_button(
        "💾 Download backup CSV",
        data=st.session_state.vocab_df.to_csv(index=False).encode("utf-8"),
        file_name=f"vocab_backup_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

# ══════════════════════════════════════════════════════════════
#  TAB 3 — GENERATE
# ══════════════════════════════════════════════════════════════
with tab_gen:

    if st.session_state.csv_bytes is not None:
        st.success(f"✅ {len(st.session_state.preview_notes)} cards ready!")

        st.download_button(
            "📥 Download Anki CSV (.txt)",
            data=st.session_state.csv_bytes,
            file_name=f"vocab_anki_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True,
        )

        st.caption("Import di Anki: **File → Import** → pilih file ini → separator = **Tab**, centang **Allow HTML**")

        # Kartu yang kata terjemahannya gagal di-bold → beri tahu, jangan diam-diam salah
        missing = _bold_missing(st.session_state.preview_notes)
        if missing:
            st.warning("⚠️ Bold terjemahan tidak ketemu untuk: " + ", ".join(missing))

        if st.session_state.preview_notes:
            with st.expander("👁️ Preview kartu (5 pertama)", expanded=True):
                for note in st.session_state.preview_notes[:5]:
                    pos   = note.get("part_of_speech", "")
                    ipa   = note.get("pronunciation_ipa", "")
                    front = _md(build_front(note))
                    back  = _md(_back_sentence(note)) or "—"

                    st.markdown(f"**Front:** {front}")
                    st.markdown(f"**Back:** *(kalimat sama)* → `{pos}` {ipa}  \n🇮🇩 {back}")
                    st.divider()

        if st.button("🔄 Generate lagi", use_container_width=True):
            st.session_state.csv_bytes     = None
            st.session_state.preview_notes = []
            st.rerun()

    else:
        new_df = st.session_state.vocab_df[st.session_state.vocab_df["status"] == "New"].copy()

        if new_df.empty:
            st.warning(
                "Tidak ada kata 'New'. "
                "Tambah di tab **Add**, atau reset status di **Vocabulary**."
            )
        else:
            st.subheader("Generate Anki CSV")

            st.write("**Pilih kata yang mau di-export:**")
            sel_df = new_df[["vocab", "phrase"]].copy()
            sel_df.insert(0, "Export", True)

            edited_sel = st.data_editor(
                sel_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Export": st.column_config.CheckboxColumn("Export?", required=True),
                    "vocab":  st.column_config.TextColumn("Word",   disabled=True),
                    "phrase": st.column_config.TextColumn("Phrase", disabled=True),
                },
            )

            selected = edited_sel[edited_sel["Export"] == True]
            n        = len(selected)
            n_batch  = math.ceil(n / 10) if n > 0 else 0

            if n > 0:
                st.info(f"📦 **{n}** kata  ·  **{n_batch}** batch  ·  ~{n_batch * 5}–{n_batch * 8}s")

                if st.button("🚀 Generate Cards", type="primary", use_container_width=True):
                    vocab_list = selected[["vocab", "phrase"]].values.tolist()
                    notes = generate_cards(vocab_list, batch_size=10)

                    if notes:
                        csv_data = create_anki_csv(notes)

                        done_vocabs = {n["vocab"] for n in notes}
                        st.session_state.vocab_df.loc[
                            st.session_state.vocab_df["vocab"].isin(done_vocabs), "status"
                        ] = "Done"
                        save_vocab(st.session_state.vocab_df)

                        st.session_state.csv_bytes     = csv_data
                        st.session_state.preview_notes = notes
                        st.rerun()
                    else:
                        st.error("❌ Gagal generate. Cek Gemini API key dan quota.")
            else:
                st.warning("Pilih minimal satu kata.")
