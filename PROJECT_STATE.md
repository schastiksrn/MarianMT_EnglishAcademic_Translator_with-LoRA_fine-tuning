# Project State: UAS Pemrosesan Teks — Korpus Paralel EN–ID dan Fine-tuning LoRA MarianMT

**Schema version:** 1.1
**Last updated:** 2026-12-01
**Status:** In Progress
**Current phase:** Tahap 2 — pembangunan korpus paralel tingkat kalimat
**Project type:** MIXED
**Decision owner:** Kelompok UAS Pemrosesan Teks (keputusan teknis diambil bersama pemilik repo)
**Primary notebook:** NONE (pipeline berbasis script di `src/`)
**Last completed cell:** NONE
**Data snapshot:** `data/raw/abstracts.csv`, 488 baris, hasil scraping 2026-11-18/19
**Code version:** 1be9df9 (2026-11-19)

## Objective and Success Criteria

**Problem or decision:** Apakah fine-tuning LoRA pada MarianMT dengan korpus paralel yang dibangun dari abstrak jurnal Indonesia meningkatkan kualitas terjemahan abstrak EN→ID dan konsistensi padanan istilah teknis, dibandingkan model yang sama tanpa penyempurnaan.

**Unit of analysis:** Satu pasangan kalimat sejajar (bahasa Inggris, bahasa Indonesia); grain = `paper_id` + indeks kalimat.

**Outcome or target:** Tidak ada label kelas. Yang diukur adalah kualitas terjemahan (BLEU, chrF, COMET) dan akurasi konsistensi istilah.

**Primary success metric:** chrF++ pada `test.csv` (holdout per `paper_id`), dilaporkan bersama BLEU dan COMET; selisih baseline vs fine-tuned diuji dengan paired bootstrap.

**Constraints:** Komputasi GPU terbatas (Colab/Kaggle, tanpa GPU lokal); waktu pengerjaan terikat deadline UAS; sumber data saat ini hanya satu jurnal sehingga gaya penulisan homogen; data harus berbahasa Indonesia dan Inggris dari sumber legal.

## Data Inventory

| Source | Metadata / Grain | Time Coverage | Sensitivity | Exploration Status |
|---|---|---|---|---|
| `data/raw/abstracts.csv` | 488 baris; satu baris = satu paper (judul, abstrak EN, abstrak ID, doi, url, status, catatan) | Terbitan jurnal target, rentang tahun belum diinventaris | Public (artikel terbuka) | Sudah dibuka dan diaudit (E-001, E-002, E-003) |
| `data/raw/articles.jsonl` | Cache hasil scraping; satu record = satu paper beserta teks halaman | Sama dengan di atas | Public | Sudah dibuka; jangan diedit manual |
| `data/processed/test_dummy.csv` | 5 baris sintetis untuk uji pipeline evaluasi | Tidak berlaku | Sintetis | Sudah dibuat, isi bukan data nyata |
| `data/processed/parallel.csv` | 3.460 baris; satu baris = satu pasangan kalimat sejajar, grain `paper_id` + `sent_idx` | Terbitan jurnal target | Public | Sudah dibangun dan diperiksa (E-009, E-010, E-011) |

## Progress

| Stage | Status | Evidence / Cell | Notes |
|---|---|---|---|
| Planning | Done | Proposal Bab I 1.1–1.4; `docs/flow_2col.png` | Abstrak sengaja dikosongkan; Bab II–III belum ditulis |
| Data quality and preparation | In Progress | E-001, E-002, E-003, E-007, E-009 | Korpus paralel sudah jadi (3.460 pasangan); `split_data.py` belum ada |
| EDA or statistical analysis | Not started | NONE | Distribusi panjang kalimat dan cakupan istilah belum diukur |
| Feature engineering | N/A | NONE | Bukan tugas tabular |
| Modeling and validation | Not started | `src/evaluate.py` (E-005) | Baseline belum dijalankan; `train.py` belum ada |
| Explanation and error analysis | Not started | NONE | Analisis kesalahan terjemahan dan istilah belum dimulai |
| Methodology design | In Progress | D-001 s.d. D-006 | Desain dua kondisi (baseline vs LoRA) sudah disepakati, spec tertulis belum |
| Delivery and export QA | Not started | NONE | `results/` masih kosong |
| Operational monitoring | N/A | NONE | Proyek akademik, tidak ada deployment |

## Assumptions Register

| ID | Assumption | Category | Confidence | Impact if Wrong | Validation Plan | Status |
|---|---|---|---|---|---|---|
| A-001 | Abstrak bahasa Indonesia pada jurnal target ditulis manusia, bukan hasil terjemahan mesin | Data | Medium | High — data latih terkontaminasi keluaran MT | Bandingkan setiap abstrak ID dengan terjemahan Google Translate; buang jika similaritas > 0.9 | Open |
| A-002 | 440 abstrak dari satu jurnal cukup merepresentasikan sub-bidang informatika | Data | Low | High — kesimpulan hanya berlaku untuk gaya satu penerbit | Tambah 1–2 jurnal lain, bandingkan distribusi panjang kalimat dan istilah | Open |
| A-003 | Penyelarasan monotonik (Gale-Church atau embedding LaBSE) cukup akurat untuk abstrak satu paragraf | Statistical | Medium | Medium — pasangan kalimat salah align merusak data latih | Audit manual 50 pasangan acak; ukur presisi | Open |
| A-004 | LoRA pada MarianMT (~75 juta parameter) menghasilkan peningkatan terukur dibanding baseline | Model | Low | High — hasil utama penelitian bisa nol atau negatif | Bandingkan chrF++ baseline vs fine-tuned pada `test.csv` yang sama | Open |
| A-005 | Checkpoint `opus-mt-en-id` tidak mengandung data uji secara signifikan | Model | Medium | Medium — baseline tampak lebih baik dari seharusnya | Tidak dapat diuji langsung; laporkan sebagai limitation | Open |

## Decisions Log

### D-001 — Sumber korpus: abstrak dua bahasa dari jurnal Indonesia

- **Chosen:** Ekstraksi abstrak EN dan ID dari jurnal terindeks SINTA, bukan korpus publik (OPUS, FLORES, NusaX).
- **Alternatives considered:** OPUS/FLORES-200, NusaX, abstrak dari DOAJ.
- **Why:** Jurnal Indonesia hampir selalu menerbitkan abstrak dalam dua bahasa, sehingga pasangan paralel tersedia legal, gratis, dan sesuai domain yang diteliti.
- **Evidence:** E-001, E-002.
- **Revisit when:** Hasil penyaringan kualitas menyisakan kurang dari 300 pasangan abstrak.

### D-002 — Model: MarianMT, bukan NLLB-200

- **Chosen:** `Helsinki-NLP/opus-mt-en-id` sebagai model dasar untuk baseline dan fine-tuning.
- **Alternatives considered:** NLLB-200 distilled 600M, mBART, model komersial.
- **Why:** Ukuran ~75 juta parameter memungkinkan pelatihan pada satu GPU, checkpoint siap pakai untuk pasangan EN–ID, dan arsitektur yang sama dipakai baseline maupun model hasil fine-tuning sehingga pengaruh fine-tuning terisolasi.
- **Evidence:** Keputusan pengguna 2026-11-21; proposal 1.1 paragraf 5.
- **Revisit when:** Baseline MarianMT jauh di bawah tolok ukur yang wajar dan waktu pengerjaan masih memungkinkan model lebih besar.

### D-003 — Metode adaptasi: LoRA

- **Chosen:** LoRA (Low-Rank Adaptation) pada MarianMT.
- **Alternatives considered:** Full fine-tuning seluruh bobot.
- **Why:** Keputusan kelompok; menekan kebutuhan komputasi dan ukuran checkpoint, sekaligus menjadi bagian kontribusi (adaptasi murah untuk domain baru).
- **Evidence:** Keputusan pengguna 2026-11-22; Hu dkk. (2022).
- **Revisit when:** LoRA tidak konvergen atau hasilnya di bawah baseline setelah dua konfigurasi dicoba.

### D-004 — Pembagian data per `paper_id`, bukan per baris

- **Chosen:** Split 80/10/10 berdasarkan `paper_id`.
- **Alternatives considered:** Split acak per baris kalimat.
- **Why:** Kalimat dari paper yang sama memiliki istilah dan gaya identik; split per baris membuat data uji bocor ke data latih dan metrik menjadi terlalu optimistis.
- **Evidence:** Desain metodologi, belum divalidasi empiris.
- **Revisit when:** Jumlah paper terlalu kecil sehingga salah satu split kosong.

### D-005 — Metrik evaluasi: BLEU, chrF, COMET

- **Chosen:** BLEU, chrF (chrF++), COMET opsional, ditambah akurasi konsistensi istilah dan penilaian manusia skala kecil.
- **Alternatives considered:** Macro-F1, MAE, QWK.
- **Why:** Macro-F1/MAE/QWK adalah metrik klasifikasi dan regresi yang ditujukan untuk proyek ulasan rating bintang, bukan untuk terjemahan.
- **Evidence:** Instruksi pengguna; proposal 1.4 butir 4.
- **Revisit when:** Pembimbing meminta metrik tambahan.

### D-006 — Pipeline dalam `.py`, notebook hanya untuk eksplorasi dan laporan

- **Chosen:** Seluruh tahap pipeline ditulis sebagai modul Python di `src/`; notebook dipakai untuk EDA, error analysis, dan grafik laporan.
- **Alternatives considered:** Semua kode dalam satu notebook `.ipynb` mulai dari scraping.
- **Why:** Scraping berjalan puluhan menit dengan cache dan resume, sehingga kehilangan state kernel berarti kehilangan progres; script dapat dijalankan ulang identik, mudah di-review, dan diff Git-nya terbaca.
- **Evidence:** Struktur repo saat ini (`src/`, `tests/`, `.vscode/launch.json`) dan commit 1be9df9.
- **Revisit when:** Pembimbing mewajibkan penyerahan berbentuk notebook tunggal; dalam hal itu notebook dibuat tipis yang mengimpor `src/`.

### D-007 — Ambang skor alignment 0,70

- **Chosen:** `--min-score 0.7` saat membangun korpus; pasangan di bawahnya dibuang.
- **Alternatives considered:** Membiarkan semua pasangan (0,3% derau) atau memakai aligner LaBSE.
- **Why:** 9 pasangan berskor rendah terbukti tidak sejajar saat dibaca manual, sedangkan median korpus 0,96 sehingga ambang ini memisahkan keduanya tanpa memotong data yang baik.
- **Evidence:** E-009, E-010.
- **Revisit when:** Jumlah pasangan turun di bawah 3.000 atau `test.csv` kehilangan terlalu banyak segmen.

## Evidence Ledger

| ID | Claim or Result | Value | Evidence Source | Evaluation Context | Status |
|---|---|---|---|---|---|
| E-001 | Abstrak berhasil diambil dari jurnal target | 488 baris, 440 berstatus ok | `data/raw/abstracts.csv` | Descriptive | Observed |
| E-002 | Panjang abstrak rata-rata | 198 kata (EN) dan 176 kata (ID) per abstrak | `data/raw/abstracts.csv` | Descriptive | Observed |
| E-003 | Penanda akhir abstrak selalu ditemukan | 0 kasus `end_marker_missing` | `data/raw/abstracts.csv` | Descriptive | Observed |
| E-004 | Audit scraper menemukan 9 masalah; satu di antaranya dapat memangkas CSV secara diam-diam | Sudah diperbaiki dan di-push | `src/scrape_sinta.py`, riwayat commit | Descriptive | Validated |
| E-005 | `evaluate.py` dapat dijalankan sebagai modul | Lolos `py_compile`; belum dieksekusi end-to-end | `src/evaluate.py` | Descriptive | Observed |
| E-006 | Model belum dapat dijalankan di mesin lokal | `transformers` belum terpasang | Lingkungan lokal | Descriptive | Observed |
| E-007 | Aligner monotonik dan penyaring QC berperilaku benar | 6 pemeriksaan lulus: urutan kalimat terjaga, jumlah kalimat tidak seimbang tertangani, QC menolak pasangan pendek/panjang/miring, CSV ditulis atomik tanpa duplikat | `tests/test_build_corpus.py` | Synthetic | Validated |
| E-008 | `build_corpus.py` belum dijalankan pada abstrak nyata | `pysbd` dan `spacy` belum terpasang di mesin lokal | Lingkungan lokal | Descriptive | Superseded oleh E-009 |
| E-009 | Korpus paralel terbentuk dari seluruh abstrak valid | 3.460 pasangan dari 440 paper; 18 pasangan dibuang karena skor < 0,70 dan 32 oleh QC; skor alignment min 0,704 / median 0,960 / rata-rata 0,949 | `data/processed/parallel.csv` | Descriptive | Observed |
| E-010 | Sebagian kecil pasangan tidak sejajar secara semantik | 27 pasangan berskor di bawah 0,70 sebelum QC; 9 di antaranya sempat lolos dan hasil baca manual menunjukkan isi kalimat berbeda; 122 dari 440 paper punya jumlah kalimat EN dan ID tidak sama | `data/processed/parallel.csv` | Descriptive | Validated |
| E-011 | Pemecah kalimat Inggris salah memotong singkatan `Tbk.` | 1 pasangan berupa fragmen "Midi Utama Indonesia Tbk." pada kedua sisi; sekarang ditolak `keep_pair` karena kedua sisi identik | `data/processed/parallel.csv` | Descriptive | Validated |
| E-012 | spaCy tidak merilis model bahasa Indonesia | `id_core_news_sm` tidak ada di daftar resmi; pemecahan kalimat ID memakai `spacy.blank("id")` + sentencizer | `compatibility.json` spaCy, `src/build_corpus.py` | Descriptive | Validated |

## Methodology Design

**Method ID and version:** M-001 v0.1

**Maturity:** PROPOSAL

**Method spec:** Belum ditulis; ringkasan ada di proposal Bab I dan `docs/flow_2col.png`.

**Case signature and baseline gap:** Domain akademik dengan kepadatan istilah teknis, akronim, dan kalimat bertingkat; data berupa satu paragraf per abstrak sehingga konteks lintas kalimat tidak dimodelkan. Selisih baseline MarianMT zero-shot terhadap model hasil fine-tuning belum diukur (E-006).

**Exact next experiment:** Bangun `data/processed/parallel.csv`, lalu jalankan baseline pada `test.csv` untuk memperoleh angka chrF++ acuan.

## Model Drivers and Error Analysis

N/A — model belum dilatih dan belum ada prediksi yang dapat dianalisis.

## Artifacts

| Artifact | Purpose | Validation Status |
|---|---|---|
| `data/raw/abstracts.csv` | Data mentah abstrak dua bahasa | Passed (audit E-004) |
| `data/raw/articles.jsonl` | Cache scraping untuk resume | Passed (jangan diedit manual) |
| `src/scrape_sinta.py` | Scraper SINTA | Passed (audit + patch) |
| `src/translator.py` | Pembungkus model MarianMT untuk inference | Not validated (belum dieksekusi) |
| `src/evaluate.py` | Evaluasi BLEU/chrF/COMET berbasis CLI | Not validated (py_compile saja) |
| `src/build_corpus.py` | Pecah kalimat, selaraskan EN–ID, saring QC, tulis `parallel.csv` | Passed (unit test E-007; dijalankan pada 440 abstrak, E-009) |
| `data/processed/parallel.csv` | Korpus paralel tingkat kalimat, 3.460 pasangan | Passed (E-009; pasangan berskor rendah sudah dibuang lewat D-007) |
| `notebooks/01_build_corpus.ipynb` | Inspeksi hasil alignment sebelum dipakai | Not validated (belum dieksekusi) |
| `tests/test_extract.py` | Uji ekstraksi abstrak | Not validated |
| `data/processed/test_dummy.csv` | Uji pipeline evaluasi tanpa model | Passed (dibuat manual) |
| `docs/flow_2col.png` | Diagram alur Tahap 1–5 untuk laporan | Passed (render) |
| `.vscode/launch.json` | Konfigurasi run untuk evaluasi dan scraper | Not validated |

## Operational Monitoring

**Status:** NOT APPLICABLE

**Owner and cadence:** N/A

**Signals and intervention thresholds:** N/A

**Fallback or rollback:** N/A

## Limitations and Risks

- Seluruh 488 abstrak berasal dari satu jurnal, sehingga gaya penulisan homogen dan klaim generalisasi untuk sub-bidang informatika lemah (A-002).
- Satuan data adalah kalimat, sehingga kohesi dan rujukan antar-kalimat tidak dimodelkan padahal itu kelemahan yang dikutip di latar belakang.
- Abstrak ID berpotensi hasil terjemahan mesin; bila tidak tersaring, model belajar meniru keluaran MT lain (A-001).
- LoRA pada model 75 juta parameter berisiko tidak melampaui baseline; hasil negatif harus dilaporkan apa adanya, bukan ditutupi (A-004).
- Kemungkinan kontaminasi pretraining pada `opus-mt-en-id` tidak dapat dieliminasi, hanya dilaporkan (A-005).
- `transformers` belum terpasang di mesin lokal, sehingga semua eksekusi model bergantung pada Colab/Kaggle (E-006).
- Deteksi abstrak hasil terjemahan mesin (batasan butir 5) belum diimplementasikan di `build_corpus.py`; modul hanya menyaring panjang, rasio, dan duplikat.

## Open Questions

- [ ] Tambah 1–2 jurnal lain sebelum `build_corpus.py` dijalankan, atau tetap satu jurnal?
- [ ] Aligner `length` sudah memadai (median skor 0,96); apakah `labse` masih perlu dicoba?
- [ ] Ambang QC belum ditetapkan: rasio panjang kalimat, similaritas LaBSE minimum, batas panjang kalimat.
- [ ] chrF atau chrF++ yang dilaporkan sebagai metrik utama?
- [ ] Ukuran `test.csv` minimal agar BLEU stabil (umumnya 500–1.000 segmen)?
- [ ] Siapa yang mengerjakan penilaian manusia skala kecil, dan berapa banyak sampel?

## Exact Next Action

Buat `src/split_data.py` yang membagi `data/processed/parallel.csv` menjadi `train.csv`, `valid.csv`, dan `test.csv` dengan perbandingan 80/10/10 berdasarkan `paper_id`, memakai seed tetap, lalu mencetak jumlah pasangan dan jumlah paper di tiap split. Keluaran yang diharapkan: ketiga file berisi total 3.460 pasangan, tidak ada `paper_id` yang muncul di lebih dari satu split, dan `test.csv` memuat sekitar 346 pasangan dari 44 paper.
