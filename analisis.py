#!/usr/bin/env python3
"""Analisis sentimen layanan jalan tol di Threads (langkah 2–8 alur penelitian).

Pemakaian:
    python3 analisis.py semua              jalankan semua tahap berurutan; berhenti di titik yang menunggu anotasi
    python3 analisis.py <tahap> [opsi]     jalankan satu tahap

Tahap (urut):
    bersihkan     2 · penyaringan dan pembersihan           -> data/interim/threads_bersih.csv
    anotasi       3A · sampel, saran label IndoBERT, lembar anotasi A dan B
    kappa         3B · persentase kesepakatan, Cohen's kappa, daftar perbedaan label
    label         3C · label akhir                          -> data/processed/label_final.csv
    topik         4 · TF-IDF + NMF (K = 4, 6, 8, 10), NPMI, kandidat kata kunci aspek
    klasifikasi   5 · TF-IDF-LinearSVC, validasi silang berkelompok, label unggahan sisanya
    indobert      6 · fine-tune IndoBERT pembanding pada lipatan yang sama
    analisis      7 · pemetaan aspek dan ruas, RQ1 dan RQ2

Parameter ada di config.json. Data mentah dari `node crawl.js` dibaca dari data/raw/.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW, INTERIM, ANOTASI, PROCESSED = (ROOT / "data" / d for d in ("raw", "interim", "anotasi", "processed"))
TABLES, FIGURES = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
LABEL_SENTIMEN = ["negatif", "netral", "positif"]
NEGASI = {"tidak", "tak", "bukan", "belum", "jangan", "tanpa", "kurang"}
KATA_UMUM_TOPIK = {"jalan", "tol", "jasa", "marga", "jasamarga", "ptjasamarga"}
KAMUS_ALAY_URL = ("https://raw.githubusercontent.com/nasalsabila/kamus-alay/master/"
                  "colloquial-indonesian-lexicon.csv")
DTYPE_ID = {"post_id": str, "conversation_id": str}

CFG: dict = {}
A: dict = {}


class BerhentiDulu(Exception):
    """Titik berhenti yang menunggu pekerjaan manusia."""


def info(msg=""):
    print(msg, flush=True)


def judul(teks):
    info(f"\n=== {teks} ===")


def simpan_tabel(df, nama, index=False):
    df.to_csv(TABLES / nama, index=index)
    info(f"  tabel  -> outputs/tables/{nama}")


def simpan_gambar(fig, nama):
    fig.savefig(FIGURES / nama, dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    info(f"  grafik -> outputs/figures/{nama}")


def perangkat():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# =============================================================================
# Pembersihan teks, pencocokan ruas dan aspek
# =============================================================================

RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_MENTION = re.compile(r"@[\w.]+")
RE_HTML = re.compile(r"&\w+;")
RE_SPACE = re.compile(r"\s+")
RE_ELONGASI = re.compile(r"(\w)\1{2,}")


def teks_dasar(teks: str) -> str:
    """Huruf kecil; tanpa tautan, nama akun, simbol; tanda hubung jadi spasi; angka tetap (km 57)."""
    t = str(teks).lower()
    t = RE_URL.sub(" ", t)
    t = RE_MENTION.sub(" ", t)
    t = RE_HTML.sub(" ", t)
    t = re.sub(r"[#\-–—_/]", " ", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return RE_SPACE.sub(" ", t).strip()


def deteksi_bahasa(teks: str) -> str:
    """Kode bahasa ISO 639-1 (id, en, ms, ...) dari langdetect; string kosong jika tidak dapat ditentukan.

    Threads tidak menyertakan kode bahasa seperti X, jadi bahasa ditebak dari teks yang tautan dan nama akunnya
    sudah dibuang. Hasil untuk teks yang sangat pendek kurang andal.
    """
    from langdetect import DetectorFactory, LangDetectException, detect
    DetectorFactory.seed = 0
    t = RE_SPACE.sub(" ", RE_MENTION.sub(" ", RE_URL.sub(" ", str(teks)))).strip()
    if len(re.findall(r"[^\W\d_]", t)) < 3:
        return ""
    try:
        return detect(t)
    except LangDetectException:
        return ""


def bersihkan_teks(teks: str, kamus: dict) -> str:
    t = re.sub(r"\d+", " ", teks_dasar(teks))
    t = RE_ELONGASI.sub(r"\1\1", t)
    return RE_SPACE.sub(" ", " ".join(kamus.get(w, w) for w in t.split())).strip()


def teks_untuk_topik(teks_bersih: str, stopwords: set) -> str:
    return " ".join(w for w in str(teks_bersih).split()
                    if w not in stopwords and w not in KATA_UMUM_TOPIK and (len(w) >= 3 or w in NEGASI))


def load_normalisasi(pakai_kamus_alay: bool = True) -> dict:
    kamus = {}
    if pakai_kamus_alay:
        cache = INTERIM / "kamus_alay_cache.csv"
        try:
            if not cache.exists():
                pd.read_csv(KAMUS_ALAY_URL).to_csv(cache, index=False)
            alay = pd.read_csv(cache)
            kamus.update(dict(zip(alay["slang"].astype(str).str.lower(), alay["formal"].astype(str).str.lower())))
        except Exception as e:
            info(f"  [peringatan] kamus alay tidak dapat dimuat ({e}); memakai kamus slang di config.json saja")
    kamus.update({k.lower(): v.lower() for k, v in CFG["slang"].items()})
    return kamus


def load_stopwords() -> set:
    try:
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
        sw = set(StopWordRemoverFactory().get_stop_words())
    except ImportError:
        info("  [peringatan] Sastrawi belum terpasang (pip3 install Sastrawi); stopword minimal dipakai")
        sw = set()
    sw |= {"yg", "dgn", "nya", "sih", "deh", "dong", "kok", "nih", "aja", "ya", "yah", "kak", "min", "gan"}
    return sw - NEGASI


def _pola(frasa: str) -> str:
    return r"(?<![a-z0-9])" + r"\s+".join(map(re.escape, teks_dasar(frasa).split())) + r"(?![a-z0-9])"


class PencocokRuas:
    """Alias dicocokkan dari yang terpanjang; bagian yang cocok ditutup agar alias pendek tidak ikut cocok."""

    def __init__(self, ruas: dict):
        pasangan = sorted(((a, r) for r, aliases in ruas.items() for a in aliases if a.strip()),
                          key=lambda x: len(teks_dasar(x[0])), reverse=True)
        self.pola = [(re.compile(_pola(a)), r) for a, r in pasangan]

    def cari(self, teks: str) -> list:
        t, hasil = teks_dasar(teks), []
        for pola, ruas in self.pola:
            def tutup(m):
                if ruas not in hasil:
                    hasil.append(ruas)
                return " " * len(m.group(0))
            t = pola.sub(tutup, t)
        return hasil


class PencocokAspek:
    def __init__(self, aspek: dict):
        self.pola = {n: re.compile("|".join(_pola(k) for k in ks if k.strip())) for n, ks in aspek.items()}

    def cari(self, teks: str) -> list:
        t = teks_dasar(teks)
        return [n for n, p in self.pola.items() if p.search(t)]


def gabung(xs):
    return "|".join(xs) if xs else ""


def pecah(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return []
    return [x for x in str(v).split("|") if x]


def npmi_topik(top_idx, X_biner, eps=1e-12) -> float:
    n = X_biner.shape[0]
    sub = X_biner[:, top_idx]
    df_kata = np.asarray(sub.sum(axis=0)).ravel()
    bersama = (sub.T @ sub).toarray()
    skor = []
    for i in range(len(top_idx)):
        for j in range(i + 1, len(top_idx)):
            p_ij = bersama[i, j] / n
            if p_ij <= 0:
                skor.append(-1.0)
                continue
            pmi = math.log(p_ij / ((df_kata[i] / n) * (df_kata[j] / n) + eps))
            skor.append(pmi / (-math.log(p_ij) + eps))
    return float(np.mean(skor)) if skor else float("nan")


def keragaman_topik(kata_per_topik) -> float:
    semua = [w for ks in kata_per_topik for w in ks]
    return len(set(semua)) / len(semua) if semua else float("nan")


def wilson_ci(k, n, z=1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z ** 2 / n
    pusat = (p + z ** 2 / (2 * n)) / d
    lebar = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return (max(0.0, pusat - lebar), min(1.0, pusat + lebar))


# =============================================================================
# 2 · Penyaringan dan pembersihan
# =============================================================================

def tahap_bersihkan():
    judul("2 · Penyaringan dan pembersihan")
    files = [f for f in sorted(RAW.glob("*.csv")) if not f.name.startswith("log_") and not f.name.endswith(".old.csv")]
    if not files:
        raise SystemExit("Tidak ada data di data/raw/. Jalankan `node crawl.js` terlebih dahulu.")
    raw = pd.concat([pd.read_csv(f, dtype=str).assign(berkas_sumber=f.name) for f in files], ignore_index=True)
    for c in ("text", "post_id", "conversation_id", "username", "lang", "post_url", "created_at", "topic_tag",
              "reply_to_username", "reply_to_post_id", "reply_count", "repost_count", "quote_count", "like_count",
              "kata_kunci"):
        if c not in raw.columns:
            raw[c] = pd.NA
    ringkas = [("Rekaman hasil crawling", len(raw))]

    df = raw.copy()
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    sumber = df.groupby("post_id")["berkas_sumber"].agg(lambda s: "|".join(sorted(set(s))))
    df = df.drop_duplicates("post_id").copy()
    df["berkas_sumber"] = df["post_id"].map(sumber)
    ringkas.append(("Setelah duplikat dihapus", len(df)))
    df = df[df["text"].str.len() > 0]
    ringkas.append(("Setelah unggahan tanpa teks (hanya foto/video) dihapus", len(df)))
    bahasa = A.get("bahasa_dipertahankan")
    if bahasa:
        kosong = df["lang"].fillna("").astype(str).str.strip() == ""
        if kosong.any():
            try:
                df.loc[kosong, "lang"] = df.loc[kosong, "text"].map(deteksi_bahasa)
            except ImportError:
                raise SystemExit("langdetect belum terpasang. Jalankan `pip3 install -r requirements.txt`, atau "
                                 "kosongkan bahasa_dipertahankan di config.json untuk melewati filter bahasa.")
        lain = ~df["lang"].isin(bahasa)
        df[lain].to_csv(INTERIM / "unggahan_bahasa_lain.csv", index=False)
        info(f"  Bahasa terdeteksi: {df['lang'].replace('', 'tidak diketahui').value_counts().head(6).to_dict()}")
        info("  Unggahan yang dibuang karena bahasa -> data/interim/unggahan_bahasa_lain.csv (periksa sekilas).")
        df = df[~lain]
        ringkas.append(("Setelah filter bahasa Indonesia", len(df)))

    dikecualikan = {a.lower() for a in CFG["akun_dikecualikan"]}
    df["username"] = df["username"].fillna("").astype(str)
    mask = df["username"].str.lower().isin(dikecualikan)
    df[mask].to_csv(INTERIM / "unggahan_akun_dikecualikan.csv", index=False)
    df = df[~mask].copy()
    ringkas.append(("Setelah akun berita dan akun resmi dipisahkan", len(df)))
    akun_top = df["username"].value_counts().head(30).rename_axis("username").reset_index(name="jumlah_unggahan")
    simpan_tabel(akun_top, "akun_paling_aktif.csv")
    info("  Periksa akun_paling_aktif.csv; tambahkan akun berita/resmi lain ke config.json lalu jalankan ulang.")

    pencocok = PencocokRuas(CFG["ruas_tol"])
    df["ruas"] = df["text"].map(lambda t: gabung(pencocok.cari(t)))
    info(f"  Unggahan yang menyebut ruas: {(df['ruas'] != '').sum()} dari {len(df)}")

    kamus, sw = load_normalisasi(), load_stopwords()
    df["text_clean"] = df["text"].map(lambda t: bersihkan_teks(t, kamus))
    df["text_topik"] = df["text_clean"].map(lambda t: teks_untuk_topik(t, sw))
    df = df[df["text_clean"].str.len() > 0]
    df["conversation_id"] = df["conversation_id"].fillna(df["reply_to_post_id"]).fillna(df["post_id"])
    ringkas.append(("Data bersih", len(df)))

    kolom = ["post_id", "conversation_id", "created_at", "username", "post_url", "topic_tag", "reply_to_username",
             "reply_to_post_id", "reply_count", "repost_count", "quote_count", "like_count", "lang", "text",
             "text_clean", "text_topik", "ruas", "kata_kunci", "berkas_sumber"]
    df[kolom].to_csv(INTERIM / "threads_bersih.csv", index=False)
    tabel = pd.DataFrame(ringkas, columns=["tahap", "jumlah"])
    simpan_tabel(tabel, "ringkasan_penyaringan.csv")
    info(tabel.to_string(index=False))


# =============================================================================
# 3 · Pelabelan dan kesepakatan anotator
# =============================================================================

def tahap_anotasi():
    judul("3A · Sampel, saran label, dan lembar anotasi")
    path_a, path_b = ANOTASI / "anotasi_A.xlsx", ANOTASI / "anotasi_B.xlsx"
    if path_a.exists() and path_b.exists():
        info("  Lembar anotasi sudah ada; tidak dibuat ulang.")
        return
    path_sampel = ANOTASI / "sampel_anotasi.csv"
    if path_sampel.exists():
        sampel = pd.read_csv(path_sampel, dtype=DTYPE_ID)
    else:
        data = pd.read_csv(INTERIM / "threads_bersih.csv", dtype=DTYPE_ID)
        sampel = data.sample(min(A["n_anotasi"], len(data)), random_state=A["seed"]).reset_index(drop=True)
        sampel.to_csv(path_sampel, index=False)
    info(f"  {len(sampel)} unggahan untuk dilabeli")

    path_saran = ANOTASI / "saran_model.csv"
    if path_saran.exists():
        saran = pd.read_csv(path_saran, dtype=DTYPE_ID)
    else:
        from transformers import pipeline
        dev = perangkat()
        info(f"  Saran label dari {A['model_saran']} (perangkat: {dev})")
        clf = pipeline("text-classification", model=A["model_saran"], device=dev)
        peta = A["peta_label_saran"]
        uji = ["pelayanan petugas tol ramah dan cepat, terima kasih",
               "macet parah di tol cikampek, antrean gerbang tidak bergerak",
               "info lalu lintas tol jagorawi pagi ini"]
        info("  Uji pemetaan label (pastikan masuk akal):")
        for t, h in zip(uji, clf(uji, truncation=True, max_length=128)):
            info(f"    {peta.get(h['label'], h['label']):8s} {h['score']:.2f}  {t}")
        hasil = clf(sampel["text"].astype(str).map(teks_dasar).tolist(), batch_size=32,
                    truncation=True, max_length=128)
        saran = sampel[["post_id", "conversation_id"]].assign(
            saran_model=[peta.get(h["label"], h["label"]) for h in hasil],
            skor_saran=[round(h["score"], 3) for h in hasil])
        saran.to_csv(path_saran, index=False)
    sampel = sampel.drop(columns=["saran_model", "skor_saran"], errors="ignore").merge(
        saran[["post_id", "saran_model", "skor_saran"]], on="post_id", how="left")

    for path in (path_a, path_b):
        if not path.exists():
            tulis_lembar(sampel, path, A["tampilkan_saran"])
            info(f"  Dibuat: data/anotasi/{path.name}")
    info("\n  Isi kolom kuning (relevan, sentimen, catatan) di kedua lembar secara terpisah, simpan, lalu jalankan:")
    info("    python3 analisis.py semua")


def tulis_lembar(df, path, tampilkan_saran):
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    kolom = ["post_id", "post_url", "text"] + (["saran_model"] if tampilkan_saran else []) + \
            ["relevan", "sentimen", "catatan"]
    df.assign(relevan="", sentimen="", catatan="")[kolom].to_excel(path, index=False)
    wb = load_workbook(path)
    ws = wb.active
    n = len(df) + 1
    huruf = {c: chr(65 + i) for i, c in enumerate(kolom)}
    dv1 = DataValidation(type="list", formula1='"1,0"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"positif,negatif,netral"', allow_blank=True)
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add(f"{huruf['relevan']}2:{huruf['relevan']}{n}")
    dv2.add(f"{huruf['sentimen']}2:{huruf['sentimen']}{n}")
    lebar = {"post_id": 22, "post_url": 18, "text": 80, "saran_model": 12, "relevan": 9, "sentimen": 11,
             "catatan": 30}
    for c, h in huruf.items():
        ws.column_dimensions[h].width = lebar[c]
        ws[f"{h}1"].font = Font(bold=True)
    for (sel,) in ws.iter_rows(min_row=2, min_col=kolom.index("text") + 1, max_col=kolom.index("text") + 1):
        sel.alignment = Alignment(wrap_text=True, vertical="top")
    for c in ("relevan", "sentimen", "catatan"):
        ws[f"{huruf[c]}1"].fill = PatternFill("solid", fgColor="FFF2CC")
    ws.freeze_panes = "D2"
    wb.save(path)


def baca_anotasi(nama):
    df = pd.read_excel(ANOTASI / f"anotasi_{nama}.xlsx", dtype={"post_id": str})
    df["relevan"] = pd.to_numeric(df["relevan"], errors="coerce")
    df["sentimen"] = df["sentimen"].astype(str).str.strip().str.lower().replace({"nan": np.nan, "": np.nan})
    kosong = df["relevan"].isna() | ((df["relevan"] == 1) & df["sentimen"].isna())
    salah = df["sentimen"].notna() & ~df["sentimen"].isin(LABEL_SENTIMEN)
    df.loc[df["relevan"] == 0, "sentimen"] = np.nan
    return df[["post_id", "text", "relevan", "sentimen", "catatan"]], int(kosong.sum()), int(salah.sum())


def gabung_anotator():
    (a, ka, sa), (b, kb, sb) = baca_anotasi("A"), baca_anotasi("B")
    if ka or kb or sa or sb:
        raise BerhentiDulu(
            f"TITIK BERHENTI 1: lembar anotasi belum lengkap (A: {ka} kosong, {sa} label salah; "
            f"B: {kb} kosong, {sb} label salah). Lengkapi data/anotasi/anotasi_A.xlsx dan anotasi_B.xlsx, "
            "simpan, lalu jalankan `python3 analisis.py semua` lagi.")
    gab = a.merge(b[["post_id", "relevan", "sentimen", "catatan"]], on="post_id", suffixes=("_A", "_B"))
    beda = gab[(gab["relevan_A"] != gab["relevan_B"]) |
               (gab["sentimen_A"].fillna("-") != gab["sentimen_B"].fillna("-"))]
    return gab, beda


def tahap_kappa():
    judul("3B · Kesepakatan anotator")
    from sklearn.metrics import cohen_kappa_score
    gab, beda = gabung_anotator()

    def ringkas(x, y, nama):
        return {"label": nama, "n": len(x), "persentase_kesepakatan": round((x == y).mean() * 100, 1),
                "cohen_kappa": round(cohen_kappa_score(x, y), 3)}

    hasil = [ringkas(gab["relevan_A"], gab["relevan_B"], "relevansi")]
    kedua = gab[(gab["relevan_A"] == 1) & (gab["relevan_B"] == 1)].dropna(subset=["sentimen_A", "sentimen_B"])
    hasil.append(ringkas(kedua["sentimen_A"], kedua["sentimen_B"], "sentimen (keduanya relevan)"))
    tabel = pd.DataFrame(hasil)
    simpan_tabel(tabel, "kesepakatan_anotator.csv")
    info(tabel.to_string(index=False))

    path = ANOTASI / "perbedaan_label.xlsx"
    if path.exists():
        info("  perbedaan_label.xlsx sudah ada; tidak ditimpa.")
        return
    saran_path = ANOTASI / "saran_model.csv"
    if saran_path.exists():
        beda = beda.merge(pd.read_csv(saran_path, dtype=DTYPE_ID)[["post_id", "saran_model"]], on="post_id", how="left")
    beda.assign(relevan_akhir="", sentimen_akhir="").to_excel(path, index=False)
    info(f"  {len(beda)} unggahan berbeda label -> data/anotasi/perbedaan_label.xlsx")
    info("  Diskusikan, isi relevan_akhir (1/0) dan sentimen_akhir, simpan, lalu jalankan `python3 analisis.py semua`.")


def tahap_label():
    judul("3C · Label akhir")
    gab, beda = gabung_anotator()
    path = ANOTASI / "perbedaan_label.xlsx"
    if not path.exists():
        raise BerhentiDulu("perbedaan_label.xlsx belum dibuat. Jalankan tahap `kappa` dulu.")
    hd = pd.read_excel(path, dtype={"post_id": str})
    hd["relevan"] = pd.to_numeric(hd["relevan_akhir"], errors="coerce")
    hd["sentimen"] = hd["sentimen_akhir"].astype(str).str.strip().str.lower().replace({"nan": np.nan, "": np.nan})
    belum = hd["relevan"].isna() | ((hd["relevan"] == 1) & hd["sentimen"].isna())
    if belum.any():
        raise BerhentiDulu(
            f"TITIK BERHENTI 2: {int(belum.sum())} baris di data/anotasi/perbedaan_label.xlsx belum diputuskan. "
            "Isi relevan_akhir dan sentimen_akhir hasil diskusi, simpan, lalu jalankan `python3 analisis.py semua` lagi.")
    setuju = gab[~gab["post_id"].isin(beda["post_id"])].rename(columns={"relevan_A": "relevan", "sentimen_A": "sentimen"})
    final = pd.concat([setuju[["post_id", "relevan", "sentimen"]], hd[["post_id", "relevan", "sentimen"]]],
                      ignore_index=True)
    final["relevan"] = final["relevan"].astype(int)
    final.loc[final["relevan"] == 0, "sentimen"] = np.nan
    final.to_csv(PROCESSED / "label_final.csv", index=False)
    info(f"  {len(final)} label akhir -> data/processed/label_final.csv")
    info(final["sentimen"].fillna("tidak relevan").value_counts().to_string())


# =============================================================================
# 4 · Pengelompokan topik
# =============================================================================

def tahap_topik(k_manual=None):
    judul("4 · Pengelompokan topik (TF-IDF + NMF)")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer

    data = pd.read_csv(INTERIM / "threads_bersih.csv", dtype=DTYPE_ID)
    lab_path = PROCESSED / "label_final.csv"
    if lab_path.exists():
        lab = pd.read_csv(lab_path, dtype={"post_id": str})
        data = data[~data["post_id"].isin(set(lab.loc[lab["relevan"] == 0, "post_id"]))]
    data = data[data["text_topik"].fillna("").str.split().str.len() >= 2].reset_index(drop=True)
    info(f"  {len(data)} unggahan dipakai")

    vec = TfidfVectorizer(min_df=A["min_df_topik"], max_df=A["max_df_topik"], sublinear_tf=True)
    X = vec.fit_transform(data["text_topik"])
    vocab = np.array(vec.get_feature_names_out())
    X_biner = (X > 0).astype(np.int32).tocsc()
    model_k, evaluasi = {}, []
    for k in A["daftar_k"]:
        W = (nmf := NMF(n_components=k, init="nndsvda", random_state=A["seed"], max_iter=600)).fit_transform(X)
        top = [np.argsort(c)[::-1][:A["n_kata_utama"]] for c in nmf.components_]
        kata = [vocab[i].tolist() for i in top]
        npmi = [npmi_topik(ix, X_biner) for ix in top]
        model_k[k] = (W, kata, npmi)
        evaluasi.append({"K": k, "npmi_rata2": round(float(np.mean(npmi)), 4),
                         "keragaman_topik": round(keragaman_topik(kata), 3)})
    tabel_k = pd.DataFrame(evaluasi)
    simpan_tabel(tabel_k, "pemilihan_jumlah_topik.csv")
    info(tabel_k.to_string(index=False))

    fig, ax1 = plt.subplots(figsize=(6, 3.5))
    ax1.plot(tabel_k["K"], tabel_k["npmi_rata2"], marker="o", color="#1f3a93", label="NPMI")
    ax1.set_xlabel("Jumlah topik (K)"); ax1.set_ylabel("NPMI rata-rata"); ax1.set_xticks(A["daftar_k"])
    ax2 = ax1.twinx()
    ax2.plot(tabel_k["K"], tabel_k["keragaman_topik"], marker="s", color="#e8a33d", label="Keragaman")
    ax2.set_ylabel("Keragaman topik")
    fig.legend(loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.05))
    ax1.set_title("Koherensi dan keragaman topik per K")
    simpan_gambar(fig, "pemilihan_jumlah_topik.png")

    urut = tabel_k.sort_values(["npmi_rata2", "keragaman_topik"], ascending=False).reset_index(drop=True)
    k_pilih = int(urut.loc[0, "K"])
    if len(urut) > 1 and urut.loc[0, "npmi_rata2"] - urut.loc[1, "npmi_rata2"] < 0.01 \
            and urut.loc[1, "keragaman_topik"] > urut.loc[0, "keragaman_topik"]:
        k_pilih = int(urut.loc[1, "K"])
    if k_manual:
        k_pilih = k_manual
    info(f"  K terpilih: {k_pilih}")

    W, kata, npmi = model_k[k_pilih]
    total = W.sum(axis=1)
    porsi = np.divide(W.max(axis=1), total, out=np.zeros_like(total), where=total > 0)
    data["topik"] = np.where((total == 0) | (porsi < A["batas_t0"]), "T0", [f"T{i + 1}" for i in W.argmax(axis=1)])
    data["porsi_topik"] = porsi.round(3)
    tabel_topik = pd.DataFrame({
        "topik": [f"T{i + 1}" for i in range(k_pilih)],
        "kata_utama": [", ".join(k) for k in kata],
        "npmi": np.round(npmi, 4),
        "jumlah_unggahan": [int((data["topik"] == f"T{i + 1}").sum()) for i in range(k_pilih)],
        "nama_topik": "",
    })
    simpan_tabel(tabel_topik, f"kata_utama_topik_K{k_pilih}.csv")
    info(f"  Unggahan T0: {int((data['topik'] == 'T0').sum())}")
    contoh = (data[data["topik"] != "T0"].sort_values("porsi_topik", ascending=False)
              .groupby("topik").head(5)[["topik", "porsi_topik", "text"]].sort_values("topik"))
    simpan_tabel(contoh, f"contoh_unggahan_topik_K{k_pilih}.csv")
    data[["post_id", "topik", "porsi_topik"]].to_csv(PROCESSED / "topik_per_unggahan.csv", index=False)

    sudah = {w for ks in CFG["aspek_layanan"].values() for k in ks for w in k.split()}
    kandidat = pd.DataFrame([{"topik": f"T{i + 1}", "kata": w} for i, ks in enumerate(kata) for w in ks
                             if w not in sudah]).assign(aspek_usulan="")
    simpan_tabel(kandidat, "kandidat_kata_kunci_aspek.csv")
    info("  Tinjau kandidat_kata_kunci_aspek.csv; tambahkan kata yang tepat ke aspek_layanan di config.json.")


# =============================================================================
# 5 · Klasifikasi TF-IDF-LinearSVC
# =============================================================================

def tahap_klasifikasi():
    judul("5 · Klasifikasi TF-IDF-LinearSVC")
    import matplotlib.pyplot as plt
    from sklearn.dummy import DummyClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix,
                                 f1_score, precision_score, recall_score)
    from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    data = pd.read_csv(INTERIM / "threads_bersih.csv", dtype=DTYPE_ID)
    label = pd.read_csv(PROCESSED / "label_final.csv", dtype={"post_id": str})
    berlabel = data.merge(label, on="post_id")
    info(f"  {len(berlabel)} unggahan berlabel, {int(berlabel['relevan'].sum())} relevan")

    def pipa():
        return Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                         ("clf", LinearSVC(class_weight="balanced"))])

    def grid():
        return GridSearchCV(pipa(), {"clf__C": A["grid_c"]}, scoring="f1_macro", cv=GroupKFold(n_splits=3), n_jobs=-1)

    def evaluasi(teks, y, grup, tugas):
        teks, y, grup = np.asarray(teks), np.asarray(y), np.asarray(grup)
        sgkf = StratifiedGroupKFold(n_splits=A["n_fold"], shuffle=True, random_state=A["seed"])
        baris, oof, lip = [], np.empty(len(y), dtype=object), np.zeros(len(y), dtype=int)
        for f, (tr, te) in enumerate(sgkf.split(teks, y, grup), start=1):
            lip[te] = f
            gs = grid().fit(teks[tr], y[tr], groups=grup[tr])
            pred = gs.predict(teks[te])
            oof[te] = pred
            pred_d = DummyClassifier(strategy="most_frequent").fit(teks[tr], y[tr]).predict(teks[te])
            for model, p in (("TF-IDF-LinearSVC", pred), ("Pembanding kelas terbanyak", pred_d)):
                baris.append({"tugas": tugas, "fold": f, "model": model,
                              "C": gs.best_params_["clf__C"] if model.startswith("TF") else None,
                              "macro_f1": f1_score(y[te], p, average="macro"),
                              "akurasi": accuracy_score(y[te], p),
                              "precision_macro": precision_score(y[te], p, average="macro", zero_division=0),
                              "recall_macro": recall_score(y[te], p, average="macro", zero_division=0)})
        cv = pd.DataFrame(baris)
        info(cv.groupby("model")[["macro_f1", "akurasi"]].agg(["mean", "std"]).round(3).to_string())
        return cv, oof, lip

    info("  Relevansi:")
    cv_rel, _, _ = evaluasi(berlabel["text_clean"], berlabel["relevan"].astype(str), berlabel["conversation_id"],
                            "relevansi")
    simpan_tabel(cv_rel, "cv_relevansi_linearsvc.csv")

    info("  Sentimen:")
    rel = berlabel[berlabel["relevan"] == 1].reset_index(drop=True)
    cv_sen, oof, lip = evaluasi(rel["text_clean"], rel["sentimen"], rel["conversation_id"], "sentimen")
    simpan_tabel(cv_sen, "cv_sentimen_linearsvc.csv")
    pd.DataFrame({"post_id": rel["post_id"], "fold": lip}).to_csv(PROCESSED / "folds_sentimen.csv", index=False)
    info(classification_report(rel["sentimen"], oof, digits=3))
    simpan_tabel(pd.DataFrame(classification_report(rel["sentimen"], oof, output_dict=True)).T.round(3),
                 "laporan_klasifikasi_sentimen.csv", index=True)

    cm = confusion_matrix(rel["sentimen"], oof, labels=LABEL_SENTIMEN)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=LABEL_SENTIMEN).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Matriks kesalahan TF-IDF-LinearSVC\n(gabungan 5 lipatan uji)")
    ax.set_xlabel("Prediksi model"); ax.set_ylabel("Label manusia")
    simpan_gambar(fig, "matriks_kesalahan_linearsvc.png")

    info("  Model akhir dan label untuk unggahan yang belum dilabeli:")
    m_rel = grid().fit(np.asarray(berlabel["text_clean"]), berlabel["relevan"].astype(str).values,
                       groups=berlabel["conversation_id"].values).best_estimator_
    m_sen = grid().fit(np.asarray(rel["text_clean"]), rel["sentimen"].values,
                       groups=rel["conversation_id"].values).best_estimator_
    hasil = data.merge(label, on="post_id", how="left")
    hasil["sumber_label"] = np.where(hasil["relevan"].notna(), "manusia", "model")
    belum = hasil["relevan"].isna()
    if belum.any():
        hasil.loc[belum, "relevan"] = m_rel.predict(hasil.loc[belum, "text_clean"]).astype(int)
        perlu = belum & (hasil["relevan"] == 1)
        if perlu.any():
            hasil.loc[perlu, "sentimen"] = m_sen.predict(hasil.loc[perlu, "text_clean"])
    hasil["relevan"] = hasil["relevan"].astype(int)
    hasil.to_csv(PROCESSED / "sentimen_final.csv", index=False)
    info(pd.crosstab(hasil["sumber_label"], hasil["sentimen"].fillna("tidak relevan"), margins=True).to_string())


# =============================================================================
# 6 · IndoBERT pembanding
# =============================================================================

def tahap_indobert():
    judul("6 · IndoBERT pembanding")
    import gc
    import matplotlib.pyplot as plt
    import torch
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments,
                              set_seed)

    dev = perangkat()
    info(f"  Model {A['model_indobert']} | perangkat: {dev} | epoch {A['epoch']}")
    data = pd.read_csv(INTERIM / "threads_bersih.csv", dtype=DTYPE_ID)
    label = pd.read_csv(PROCESSED / "label_final.csv", dtype={"post_id": str})
    folds = pd.read_csv(PROCESSED / "folds_sentimen.csv", dtype={"post_id": str})
    rel = data.merge(label[label["relevan"] == 1], on="post_id").merge(folds, on="post_id").reset_index(drop=True)
    rel["teks"] = rel["text"].astype(str).map(teks_dasar)
    lab2id = {l: i for i, l in enumerate(LABEL_SENTIMEN)}
    rel["y"] = rel["sentimen"].map(lab2id)
    tok = AutoTokenizer.from_pretrained(A["model_indobert"])

    class DS(torch.utils.data.Dataset):
        def __init__(self, teks, y=None):
            self.enc = tok(list(teks), truncation=True, max_length=A["max_len"], padding="max_length")
            self.y = None if y is None else list(y)

        def __len__(self):
            return len(self.enc["input_ids"])

        def __getitem__(self, i):
            item = {k: torch.tensor(v[i]) for k, v in self.enc.items()}
            if self.y is not None:
                item["labels"] = torch.tensor(self.y[i])
            return item

    baris = []
    for f in sorted(rel["fold"].unique()):
        tr, te = rel[rel["fold"] != f], rel[rel["fold"] == f]
        set_seed(A["seed"])
        model = AutoModelForSequenceClassification.from_pretrained(
            A["model_indobert"], num_labels=len(lab2id), id2label={v: k for k, v in lab2id.items()}, label2id=lab2id)
        args = TrainingArguments(
            output_dir=str(ROOT / ".indobert_tmp"), num_train_epochs=A["epoch"], learning_rate=A["learning_rate"],
            per_device_train_batch_size=A["batch"], per_device_eval_batch_size=64, weight_decay=0.01,
            warmup_steps=int(0.1 * A["epoch"] * -(-len(tr) // A["batch"])), logging_steps=50,
            save_strategy="no", report_to="none", fp16=(dev == "cuda"), seed=A["seed"])
        trainer = Trainer(model=model, args=args, train_dataset=DS(tr["teks"], tr["y"]))
        trainer.train()
        pred = trainer.predict(DS(te["teks"])).predictions.argmax(axis=1)
        baris.append({"tugas": "sentimen", "fold": f, "model": "IndoBERT (fine-tune)",
                      "macro_f1": f1_score(te["y"], pred, average="macro"),
                      "akurasi": accuracy_score(te["y"], pred),
                      "precision_macro": precision_score(te["y"], pred, average="macro", zero_division=0),
                      "recall_macro": recall_score(te["y"], pred, average="macro", zero_division=0)})
        info(f"  Lipatan {f}: macro-F1 = {baris[-1]['macro_f1']:.3f}")
        del trainer, model
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()
        elif dev == "mps":
            torch.mps.empty_cache()
    cv_bert = pd.DataFrame(baris)
    simpan_tabel(cv_bert, "cv_sentimen_indobert.csv")

    semua = pd.concat([pd.read_csv(TABLES / "cv_sentimen_linearsvc.csv"), cv_bert], ignore_index=True)
    banding = (semua.groupby("model")[["macro_f1", "akurasi", "precision_macro", "recall_macro"]]
               .agg(["mean", "std"]).round(3).sort_values(("macro_f1", "mean"), ascending=False))
    simpan_tabel(banding, "perbandingan_model_sentimen.csv", index=True)
    info(banding.to_string())
    per_fold = semua.pivot_table(index="fold", columns="model", values="macro_f1").round(3)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    per_fold.plot(kind="bar", ax=ax, color=["#e8a33d", "#9aa5b1", "#1f3a93"][:per_fold.shape[1]])
    ax.set_ylabel("macro-F1"); ax.set_xlabel("Lipatan"); ax.set_ylim(0, 1)
    ax.set_title("macro-F1 per lipatan"); ax.legend(frameon=False, fontsize=8)
    simpan_gambar(fig, "perbandingan_model_per_lipatan.png")


# =============================================================================
# 7 · Pemetaan aspek dan ruas, RQ1 dan RQ2
# =============================================================================

def tahap_analisis():
    judul("7 · Pemetaan aspek dan ruas, RQ1 dan RQ2")
    import matplotlib.pyplot as plt

    hasil = pd.read_csv(PROCESSED / "sentimen_final.csv", dtype=DTYPE_ID)
    rel = hasil[hasil["relevan"] == 1].copy()
    info(f"  {len(rel)} unggahan relevan {rel['sumber_label'].value_counts().to_dict()}")
    pencocok = PencocokAspek(CFG["aspek_layanan"])
    rel["aspek"] = rel["text_clean"].fillna("").map(lambda t: gabung(pencocok.cari(t)))
    info(f"  Unggahan relevan tanpa aspek: {int((rel['aspek'] == '').sum())}")
    rel.sample(min(200, len(rel)), random_state=A["seed"])[["post_id", "text", "aspek"]] \
        .assign(aspek_koreksi="").to_excel(ANOTASI / "tinjau_pemetaan_aspek.xlsx", index=False)

    # ---- RQ1
    per_aspek = rel.assign(aspek=rel["aspek"].map(pecah)).explode("aspek").dropna(subset=["aspek"])
    jumlah = pd.crosstab(per_aspek["aspek"], per_aspek["sentimen"]).reindex(columns=LABEL_SENTIMEN, fill_value=0)
    proporsi = jumlah.div(jumlah.sum(axis=1), axis=0)
    rq1 = jumlah.add_prefix("n_").assign(total=jumlah.sum(axis=1)) \
        .join((proporsi * 100).round(1).add_prefix("persen_")).sort_values("persen_negatif", ascending=False)
    simpan_tabel(rq1, "rq1_sentimen_per_aspek.csv", index=True)
    info(rq1.to_string())
    cv = pd.read_csv(TABLES / "cv_sentimen_linearsvc.csv")
    f1 = cv[cv["model"] == "TF-IDF-LinearSVC"]["macro_f1"]
    info(f"  Keandalan model: macro-F1 TF-IDF-LinearSVC = {f1.mean():.3f} ± {f1.std():.3f}")

    warna = {"negatif": "#c0392b", "netral": "#b0b7c3", "positif": "#1f3a93"}
    urut = rq1.index[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    kiri = np.zeros(len(urut))
    for s in LABEL_SENTIMEN:
        nilai = proporsi.loc[urut, s].values * 100
        ax.barh(urut, nilai, left=kiri, color=warna[s], label=s)
        for y, (l, v) in enumerate(zip(kiri, nilai)):
            if v >= 6:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center", color="white", fontsize=8)
        kiri += nilai
    ax.set_xlim(0, 100); ax.set_xlabel("Persentase unggahan (%)")
    ax.set_title("Sebaran sentimen per aspek layanan (RQ1)")
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32))
    simpan_gambar(fig, "rq1_sentimen_per_aspek.png")

    prioritas = rq1.index[0]
    baca = per_aspek[(per_aspek["aspek"] == prioritas) & (per_aspek["sentimen"] == "negatif")]
    baca.sample(min(A["n_baca_ulang"], len(baca)), random_state=A["seed"])[
        ["post_id", "post_url", "text", "ruas", "sumber_label"]] \
        .assign(keluhan_layanan="", pokok_keluhan="").to_excel(ANOTASI / "baca_ulang_aspek_prioritas.xlsx", index=False)
    info(f"  Aspek dengan proporsi negatif tertinggi: {prioritas}")

    # ---- RQ2
    per_ruas = rel.assign(ruas=rel["ruas"].map(pecah)).explode("ruas").dropna(subset=["ruas"])
    j = pd.crosstab(per_ruas["ruas"], per_ruas["sentimen"]).reindex(columns=LABEL_SENTIMEN, fill_value=0)
    rq2 = j.add_prefix("n_")
    rq2["total"] = j.sum(axis=1)
    rq2["proporsi_negatif"] = (j["negatif"] / rq2["total"]).round(3)
    ci = [wilson_ci(k, n) for k, n in zip(j["negatif"], rq2["total"])]
    rq2["ci95_bawah"] = [round(a, 3) for a, _ in ci]
    rq2["ci95_atas"] = [round(b, 3) for _, b in ci]
    rq2["rasio_pos_neg"] = np.where(j["negatif"] > 0, (j["positif"] / j["negatif"].replace(0, np.nan)).round(2), np.inf)
    rq2["kategori"] = np.where(rq2["rasio_pos_neg"] < 1, "cenderung negatif", "tidak cenderung negatif")
    rq2["dibandingkan"] = rq2["total"] >= A["min_unggahan_ruas"]
    rq2 = rq2.sort_values(["dibandingkan", "proporsi_negatif"], ascending=[False, False])
    simpan_tabel(rq2, "rq2_sentimen_per_ruas.csv", index=True)
    info(rq2.to_string())

    banding = rq2[rq2["dibandingkan"]].sort_values("proporsi_negatif")
    if not len(banding):
        info(f"  Belum ada ruas dengan >= {A['min_unggahan_ruas']} unggahan; turunkan min_unggahan_ruas atau tambah data.")
        return
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(banding) + 1.2))
    p = banding["proporsi_negatif"] * 100
    err = np.vstack([p - banding["ci95_bawah"] * 100, banding["ci95_atas"] * 100 - p])
    ax.barh(banding.index, p, xerr=err, ecolor="#555", capsize=3,
            color=["#c0392b" if k == "cenderung negatif" else "#1f3a93" for k in banding["kategori"]])
    for y, (v, atas, n) in enumerate(zip(p, banding["ci95_atas"] * 100, banding["total"])):
        ax.text(atas + 1.5, y, f"{v:.0f}% (n={n})", va="center", fontsize=8)
    ax.set_xlim(0, 110)
    ax.set_xlabel("Proporsi sentimen negatif (%) dengan selang kepercayaan Wilson 95%")
    ax.set_title("Sentimen negatif per ruas jalan tol (RQ2)\nmerah = rasio positif/negatif < 1")
    simpan_gambar(fig, "rq2_negatif_per_ruas.png")

    teratas = banding.index[-1]
    sub = per_ruas[per_ruas["ruas"] == teratas].copy()
    sub["aspek"] = sub["text_clean"].fillna("").map(pencocok.cari)
    sub = sub.explode("aspek").dropna(subset=["aspek"])
    rinci = pd.crosstab(sub["aspek"], sub["sentimen"]).reindex(columns=LABEL_SENTIMEN, fill_value=0)
    rinci = rinci.assign(total=rinci.sum(axis=1)).sort_values("negatif", ascending=False)
    simpan_tabel(rinci, "rq2_aspek_di_ruas_teratas.csv", index=True)
    info(f"  Ruas dengan proporsi negatif tertinggi: {teratas}")
    info(rinci.to_string())
    br = per_ruas[(per_ruas["ruas"] == teratas) & (per_ruas["sentimen"] == "negatif")]
    br.sample(min(A["n_baca_ulang"], len(br)), random_state=A["seed"])[["post_id", "post_url", "text", "sumber_label"]] \
        .assign(keluhan_layanan="", aspek="").to_excel(ANOTASI / "baca_ulang_ruas_teratas.xlsx", index=False)
    info("  Unggahan negatif untuk dibaca ulang -> data/anotasi/baca_ulang_*.xlsx")


# =============================================================================
# CLI
# =============================================================================

TAHAP = {
    "bersihkan": tahap_bersihkan, "anotasi": tahap_anotasi, "kappa": tahap_kappa, "label": tahap_label,
    "topik": tahap_topik, "klasifikasi": tahap_klasifikasi, "indobert": tahap_indobert, "analisis": tahap_analisis,
}


def main(argv=None):
    global CFG, A
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tahap", choices=["semua", *TAHAP])
    p.add_argument("--tanpa-indobert", action="store_true", help="lewati tahap IndoBERT saat menjalankan `semua`")
    p.add_argument("--k", type=int, help="tetapkan jumlah topik secara manual")
    p.add_argument("--config", default=str(ROOT / "config.json"))
    p.add_argument("--set", nargs="*", default=[], metavar="KUNCI=NILAI",
                   help="timpa parameter analisis, mis. --set epoch=1 model_indobert=folder/model")
    args = p.parse_args(argv)

    CFG = json.loads(Path(args.config).read_text(encoding="utf-8"))
    A = dict(CFG["analisis"])
    for kv in args.set:
        k, v = kv.split("=", 1)
        try:
            A[k] = json.loads(v)
        except json.JSONDecodeError:
            A[k] = v
    for d in (RAW, INTERIM, ANOTASI, PROCESSED, TABLES, FIGURES):
        d.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")

    try:
        if args.tahap != "semua":
            TAHAP[args.tahap](*([args.k] if args.tahap == "topik" and args.k else []))
            return 0
        tahap_bersihkan()
        tahap_anotasi()
        tahap_kappa()
        tahap_label()
        tahap_topik(args.k)
        tahap_klasifikasi()
        if not args.tanpa_indobert:
            tahap_indobert()
        tahap_analisis()
        info("\nSelesai. Tabel di outputs/tables/, grafik di outputs/figures/.")
    except BerhentiDulu as e:
        info(f"\n>> {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
