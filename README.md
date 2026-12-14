# Proyek Analisis Sentimen Layanan Jalan Tol di Threads

Dua skrip yang dijalankan langsung dari Terminal dengan Node.js dan Python bawaan komputer:

| Skrip | Bahasa | Isi |
|---|---|---|
| `crawl.js` | Node.js | (1) crawling Threads per kata kunci dengan Playwright (Chromium) |
| `analisis.py` | Python | (2) penyaringan dan pembersihan, (3) pelabelan dan Cohen’s kappa, (4) topik NMF, (5) TF-IDF-LinearSVC, (6) IndoBERT pembanding, (7) RQ1 per aspek layanan dan RQ2 per ruas |

Semua parameter dan daftar (kata kunci, akun yang dikecualikan, kamus ruas, kata kunci aspek, kamus slang) ada di
`config.json`.

## Kebutuhan

- Node.js 20 atau lebih baru (disarankan 22, sesuai `.nvmrc`)
- Python 3.10 atau lebih baru
- Akun Threads (bisa login lewat akun Instagram; sebaiknya akun sekunder)

## Persiapan (sekali)

```bash
cd proyek-sentimen-tol-x
nvm use                            # Node 22
npm install                        # Playwright
npx playwright install chromium    # browser untuk crawling
pip3 install -r requirements.txt   # paket Python
```

Lalu login ke Threads dengan salah satu cara berikut.

**Cara A: login di jendela crawler.** Jalankan `node crawl.js --login`. Jendela Google Chrome terbuka; login di sana
(bisa lewat akun Instagram). Sesi disimpan di folder `.threads-profile/`.

**Cara B: salin cookie dari browser biasa** (pakai cara ini jika captcha di cara A sulit diakses):

1. Buka https://www.threads.com di Chrome/Safari yang biasa kamu pakai dan login seperti biasa.
2. Buka *DevTools → Application → Cookies → https://www.threads.com* (di Safari: *Develop → Show Web Inspector →
   Storage → Cookies*).
3. Salin nilai cookie `sessionid`.
4. `cp .env.example .env`, lalu isi `THREADS_SESSIONID=<nilai tadi>`.

Jangan logout dari browser biasa selama crawling, karena logout membuat `sessionid` tidak berlaku. Folder
`.threads-profile/` dan berkas `.env` berisi sesi akun, jadi jangan dibagikan. Jika crawling melapor sesi habis,
ulangi cara A atau salin ulang cookie-nya.

## Menjalankan

```bash
node crawl.js                 # crawling semua kata kunci; ulangi jika terkena rate limit
node crawl.js --balasan       # (opsional) ambil balasan dari percakapan yang paling ramai
python3 analisis.py semua     # jalankan tahap 2–7
```

`analisis.py semua` berhenti dengan sengaja di dua titik yang menunggu pekerjaan manusia:

1. Setelah `data/anotasi/anotasi_A.xlsx` dan `anotasi_B.xlsx` dibuat: dua anotator mengisi kolom `relevan` dan
   `sentimen` secara terpisah.
2. Setelah `data/anotasi/perbedaan_label.xlsx` dibuat: isi `relevan_akhir` dan `sentimen_akhir` hasil diskusi.

Setelah berkas diisi dan disimpan, jalankan `python3 analisis.py semua` lagi. Tahap yang sudah selesai tidak
mengulang pekerjaan berat (sampel dan saran label disimpan).

### Opsi yang sering dipakai

```bash
node crawl.js --dari 01-06-2026 --sampai 30-11-2026 --limit 300
node crawl.js --tab TOP                          # tab "Teratas" alih-alih "Terbaru"
node crawl.js --verbose                          # tampilkan jumlah unggahan per guliran
python3 analisis.py semua --tanpa-indobert       # lewati fine-tune IndoBERT
python3 analisis.py topik --k 6                  # tetapkan jumlah topik secara manual
python3 analisis.py analisis                     # ulang RQ1/RQ2 setelah config.json diubah
python3 analisis.py semua --set epoch=2 min_unggahan_ruas=20
```

## Cara crawling bekerja

- `crawl.js` membuka `threads.com/search?q=<kata kunci>` di Chromium, lalu menggulir halaman. Data unggahan diambil
  dari JSON yang dikirim server ke halaman, sehingga teks, waktu unggah, tag topik, dan jumlah interaksi tetap utuh.
- Pencarian Threads tidak punya filter tanggal atau bahasa seperti operator `since:`/`lang:` di X:
  - rentang `tanggal_mulai`–`tanggal_selesai` disaring setelah data diambil. Di tab `RECENT`, guliran berhenti
    setelah dua ronde berturut-turut hanya berisi unggahan yang lebih lama dari `tanggal_mulai`;
  - bahasa ditebak dengan `langdetect` di tahap `bersihkan` (`bahasa_dipertahankan: ["id"]`). Unggahan yang dibuang
    disimpan di `data/interim/unggahan_bahasa_lain.csv` untuk diperiksa.
- Pencarian Threads juga mengembalikan unggahan yang hanya mirip. Dengan `wajib_memuat_kata_kunci: true`, hanya
  unggahan yang teks atau tag topiknya memuat semua kata dari kata kunci yang disimpan.
- Threads baru diluncurkan 5 Juli 2023; tidak ada data sebelum tanggal itu.

## Keluaran

| Lokasi | Isi |
|---|---|
| `data/raw/` | CSV hasil crawling (`<kata_kunci>.csv`, `thread_<id>.csv`) dan `log_crawling.csv` |
| `data/interim/threads_bersih.csv` | Data setelah penyaringan dan pembersihan |
| `data/anotasi/` | Lembar anotasi, perbedaan label, sampel untuk dibaca ulang |
| `data/processed/` | `label_final.csv`, `sentimen_final.csv`, pembagian lipatan |
| `outputs/tables/` | Ringkasan penyaringan, kappa, pemilihan K, hasil validasi silang, RQ1, RQ2 |
| `outputs/figures/` | Grafik pemilihan K, matriks kesalahan, perbandingan model, RQ1, RQ2 |

Kolom CSV mentah: `post_id`, `conversation_id` (id unggahan induk percakapan, dipakai untuk validasi silang
berkelompok), `created_at` (UTC), `username`, `post_url`, `text`, `topic_tag`, `reply_to_username`,
`reply_to_post_id`, `reply_count`, `repost_count`, `quote_count`, `like_count`, `media_type`, `kata_kunci`.

## Catatan

- Crawling dengan scraping tidak memakai API resmi Meta dan bertentangan dengan ketentuan layanan Threads.
  Pakai akun sekunder, jangan perkecil `jeda_detik`, dan sebutkan cara pengumpulan data ini beserta
  keterbatasannya di bagian metode paper.
- Tampilan dan format data Threads bisa berubah sewaktu-waktu. Jika semua kata kunci menghasilkan 0 unggahan
  padahal sudah login, jalankan `node crawl.js --verbose` dan periksa apakah halaman pencarian masih termuat.
- `ruas_tol` dan `akun_dikecualikan` di `config.json` adalah daftar awal. Nama akun di Threads berbeda dengan di X
  (mis. `official.jasamarga`); lengkapi dari `outputs/tables/akun_paling_aktif.csv`.
- Saran label IndoBERT ditampilkan ke anotator (`tampilkan_saran: true`). Ini bisa membuat Cohen’s kappa lebih
  tinggi daripada kesepakatan yang benar-benar independen; set ke `false` jika perlu.
- Klasifikasi relevansi (tahap 5) dan IndoBERT (tahap 3A dan 6) belum tertulis di bagian metode paper.
- IndoBERT memakai GPU Apple Silicon (MPS) jika tersedia; di CPU prosesnya lama.
- `analisis_sentimen_tol_x.ipynb` adalah versi Colab lama untuk X dan belum disesuaikan ke Threads.
# threads-jm
