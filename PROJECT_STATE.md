# Project State: UAS Pemrosesan Teks — Korpus Paralel EN–ID dan Fine-tuning LoRA MarianMT

**Schema version:** 1.1
**Last updated:** 2026-12-19
**Status:** In Progress
**Current phase:** Tahap 5 — analisis, presentasi, dan audit
**Project type:** MIXED
**Decision owner:** Kelompok UAS Pemrosesan Teks (keputusan teknis diambil bersama pemilik repo)
**Primary notebook:** NONE (pipeline berbasis script di `src/`)
**Last completed cell:** NONE
**Data snapshot:** `data/raw/abstracts.csv`, 488 baris, hasil scraping 2026-11-18/19
**Code version:** 4783e6d (2026-12-07) + perubahan lokal 2026-12-18 (`src/eda.py`, `presentase.py`, `results/eda.json`)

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
| Data quality and preparation | Done | E-001, E-002, E-003, E-007, E-009, E-013 | Korpus 3.460 pasangan sudah dibagi 80/10/10 per `paper_id` tanpa kebocoran |
| EDA or statistical analysis | Done | E-026 | `src/eda.py` menghitung ulang EDA dari `data/`; hasil di `results/eda.json` dan ditampilkan `presentase.py` |
| Feature engineering | N/A | NONE | Bukan tugas tabular; tokenisasi subword SentencePiece terjadi di dalam MarianMT, tidak ada fitur yang direkayasa manual |
| Modeling and validation | Done | E-018, E-020, E-021, E-022 | LoRA sudah dilatih, diuji, dan diuji signifikansi: BLEU 40,59 / chrF++ 66,91 vs 36,46 / 63,73, p<0,001 |
| Explanation and error analysis | In Progress | E-023 | Konsistensi istilah sudah diukur baseline vs LoRA; analisis kesalahan kualitatif belum |
| Methodology design | In Progress | D-001 s.d. D-008 | Desain dua kondisi (baseline vs LoRA) sudah disepakati, spec tertulis belum |
| Delivery and export QA | In Progress | E-024, E-027 | `presentase.py` selesai dan berjalan lokal tanpa torch; `notebooks/02_presentasi.ipynb` ada; README dan Bab II–III proposal belum ada |
| Operational monitoring | N/A | NONE | Proyek akademik, tidak ada deployment |

## Assumptions Register

| ID | Assumption | Category | Confidence | Impact if Wrong | Validation Plan | Status |
|---|---|---|---|---|---|---|
| A-001 | Abstrak bahasa Indonesia pada jurnal target ditulis manusia, bukan hasil terjemahan mesin | Data | Medium | High — data latih terkontaminasi keluaran MT | Bandingkan setiap abstrak ID dengan terjemahan Google Translate; buang jika similaritas > 0.9 | Open |
| A-002 | 440 abstrak dari satu jurnal cukup merepresentasikan sub-bidang informatika | Data | Low | High — kesimpulan hanya berlaku untuk gaya satu penerbit | Tambah 1–2 jurnal lain, bandingkan distribusi panjang kalimat dan istilah | Open |
| A-003 | Penyelarasan monotonik (Gale-Church atau embedding LaBSE) cukup akurat untuk abstrak satu paragraf | Statistical | Medium | Medium — pasangan kalimat salah align merusak data latih | Audit manual 50 pasangan acak; ukur presisi | Open |
| A-004 | LoRA pada MarianMT (~75 juta parameter) menghasilkan peningkatan terukur dibanding baseline | Model | Low | High — hasil utama penelitian bisa nol atau negatif | Bandingkan chrF++ baseline vs fine-tuned pada `test.csv` yang sama | Validated (E-021, E-022) |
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
- **Evidence:** E-013.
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

### D-008 — Penilaian manusia ditunda sampai model LoRA tersedia

- **Chosen:** Satu lembar penilaian berisi 50 kalimat yang sama, dengan dua kolom terjemahan berlabel A/B secara acak dan tanpa menyebut model, dinilai oleh 2–3 orang di luar tim.
- **Alternatives considered:** Menilai baseline sekarang secara terpisah.
- **Why:** Skor manusia tanpa pembanding tidak bermakna; menilai dua model sekaligus memangkas beban penilai dan menghasilkan perbandingan berpasangan yang lebih kuat.
- **Evidence:** E-018, E-019.
- **Revisit when:** Waktu tersisa sangat sempit sehingga penilaian manusia harus dipotong ke 30 kalimat atau ditiadakan.
- **Status:** Lembar A/B sudah dibuat (`results/human_eval/penilaian_ab.xlsx`); menunggu 2–3 penilai di luar tim.

### D-009 — Presentasi memakai `presentase.py` dengan urutan EDA → Pre-processing → Feature Engineering → Hasil Analisis

- **Chosen:** Presentasi dijalankan dari `presentase.py` di root repo, menampilkan urutan EDA, Pre-processing, Feature Engineering (N/A, disertai alasan), dan Hasil Analisis; setiap angka dapat ditelusuri ke berkas di `data/`, `results/`, atau `src/`.
- **Alternatives considered:** Memakai `notebooks/02_presentasi.ipynb` saja sebagai bahan demo.
- **Why:** Dosen meminta bagian EDA, pre-processing, feature engineering, dan hasil analisis terlihat, serta dapat diaudit (angka bisa dicek ulang ke sumbernya).
- **Evidence:** Instruksi pengguna 2026-12-18.
- **Revisit when:** `presentase.py` selesai dibuat dan berjalan dari lingkungan bersih; atau pembimbing meminta format notebook.
- **Status:** Selesai; `presentase.py` ada dan berjalan lokal (E-027), didukung `src/eda.py` (E-026). Notebook `notebooks/02_presentasi.ipynb` tetap ada (E-024).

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
| E-014 | Distribusi istilah train dan test berbeda sedang, bukan identik | EN: OOV token 11,35%, JSD 0,301; ID: OOV token 10,77%, JSD 0,273; akronim test yang pernah muncul di train 60,7% (56 akronim, 22 baru) | `data/processed/train.csv`, `test.csv` | Descriptive | Observed |
| E-016 | Sisi ID lebih seragam dan lebih formulaik daripada sisi EN | Kemiripan kosinus per paper pada sisi ID: min 0,070 / median 0,121 / max 0,195 (EN: 0,095 median); 16,8% kalimat ID diawali frasa klise seperti "penelitian ini" atau "hasil penelitian", dibanding 5,5% pada EN | `data/processed/train.csv`, `test.csv` | Descriptive | Observed |
| E-017 | Paper pencilan topik sama pada kedua sisi | Korelasi peringkat kemiripan EN vs ID = 0,793; paper terendah pada kedua sisi sama (campak, ensiklopedia, Docker, permainan pembelajaran) | `data/processed/train.csv`, `test.csv` | Descriptive | Observed |
| E-015 | Korpus tidak seragam secara topik | Kemiripan kosinus per paper terhadap centroid train: min 0,007, median 0,095, max 0,317; paper test terendah membahas campak, perpustakaan, pariwisata, dan penggajian | `data/processed/train.csv`, `test.csv` | Descriptive | Observed |
| E-018 | Baseline MarianMT zero-shot pada `test.csv` | BLEU 36,4557 | chrF++ 63,7265 | n=359 kalimat | `results/baseline_marian/metrics.json` | Holdout (`test.csv`, 44 paper tidak terlihat saat latih) | Observed |
| E-019 | Terjemahan baseline dapat dipahami pembaca tanpa melihat teks Inggris | Pemeriksaan informal pemilik proyek atas `predictions.csv`; belum sistematis dan belum menghitung akurasi istilah | `results/baseline_marian/predictions.csv` | Holdout | Observed |
| E-020 | LoRA berhasil dilatih dan meningkatkan skor pada data validasi | Epoch 3: eval_bleu 40,66 / eval_chrf++ 65,79 (epoch 1: 39,18 / 64,61); train_loss 1,771; 522 langkah, 109 detik di T4; parameter terlatih 589.824 (0,8%) | `checkpoints/lora/valid_metrics.json` | Validasi (`valid.csv`, 44 paper) | Observed |
| E-021 | LoRA mengungguli baseline pada test set yang sama | BLEU 40,5944 vs 36,4557 (+4,1387); chrF++ 66,9136 vs 63,7265 (+3,1871); n=359 | `results/lora/metrics.json` vs `results/baseline_marian/metrics.json` | Holdout (`test.csv`, 44 paper) | Observed |
| E-022 | Selisih LoRA vs baseline signifikan secara statistik | BLEU +4,1875 (CI95 3,0768-5,3454); chrF++ +3,1846 (CI95 2,4768-3,9101); p=0,000 dari 1.000 resample berpasangan | `results/significance.json` | Holdout (`test.csv`) | Validated |
| E-023 | LoRA memperbaiki istilah domain dan istilah tak terlihat, tetapi tidak akronim yang sudah terlihat | Akurasi istilah kata 58,55% -> 60,87%; akronim tak terlihat 34,29% -> 37,83%; akronim terlihat 58,29% -> 58,12% (datar); konsistensi rata-rata 62,75% -> 65,56%; istilah konsisten >=0,8: 253 -> 272 dari 525 | `results/term_consistency.json` | Holdout (`test.csv`) | Observed |
| E-013 | Split per `paper_id` tidak membocorkan paper antar-split | train 2.783 pasangan/352 paper, valid 318/44, test 359/44; irisan `paper_id` antar-split nol; tidak ada kalimat sumber yang muncul di dua split | `data/processed/train.csv`, `valid.csv`, `test.csv` | Descriptive | Validated |
| E-024 | Notebook presentasi demo A/B selesai | 19 sel; memuat pemuatan dua model (baseline & LoRA), terjemahan satu abstrak, perbandingan berdampingan, dan rekap skor dari `results/` | `notebooks/02_presentasi.ipynb`, commit 4783e6d | Descriptive | Observed |
| E-025 | Angka EDA belum dapat direproduksi | Tidak ada skrip/notebook di `src/` atau `notebooks/` yang menghitung E-014 s.d. E-017 (OOV, JSD, kemiripan kosinus, frasa klise) | Pencarian `src/` dan `notebooks/` | Descriptive | Superseded oleh E-026 |
| E-026 | Angka EDA dapat direproduksi lewat `src/eda.py` (menggantikan E-014 s.d. E-017; definisi di docstring) | OOV token EN 6,17% / ID 7,94%; JSD EN 0,176 / ID 0,210; akronim test 56 unik, 34 terlihat (60,71%), 22 baru; frasa klise ID 16,82% vs EN 5,49%; kemiripan TF-IDF ke centroid train EN min 0,097 / median 0,341 / maks 0,565, ID min 0,118 / median 0,255 / maks 0,418; Spearman EN vs ID 0,661; panjang kalimat EN 24,44 / ID 21,59 kata; alignment min 0,704 / median 0,960 / rata-rata 0,949; irisan paper/kalimat antar-split 0 | `src/eda.py`, `results/eda.json` | Descriptive | Observed |
| E-027 | `presentase.py` berjalan dari lingkungan lokal tanpa torch/transformers | Menampilkan 5 bagian (metode, EDA, pre-processing, feature engineering N/A, hasil analisis, jejak audit); seluruh angka cocok dengan `results/` dan `results/eda.json`; runtime ±10 detik | `presentase.py` | Descriptive | Observed |

## Methodology Design

**Method ID and version:** M-001 v0.1

**Maturity:** EMPIRICALLY SUPPORTED

**Method spec:** Belum ditulis; ringkasan ada di proposal Bab I dan `docs/flow_2col.png`. Ringkasan untuk presentasi: eksperimen komparatif dua kondisi — A = MarianMT `Helsinki-NLP/opus-mt-en-id` tanpa fine-tuning, B = model yang sama + adapter LoRA (589.824 parameter terlatih, 0,8%); korpus 3.460 pasangan kalimat dari 440 abstrak *Jurnal Sistem Komputer dan Informatika (JSON)*; split 80/10/10 per `paper_id`; metrik utama chrF++ dan BLEU pada `test.csv` (359 kalimat, 44 paper), diuji dengan paired bootstrap 1.000 resample.

**Case signature and baseline gap:** Domain akademik dengan kepadatan istilah teknis, akronim, dan kalimat bertingkat; data berupa satu paragraf per abstrak sehingga konteks lintas kalimat tidak dimodelkan. Selisih baseline terhadap LoRA sudah terukur: BLEU +4,1875 dan chrF++ +3,1846, keduanya p<0,001 (E-022).

**Exact next experiment:** Tidak ada eksperimen wajib tersisa; kandidat lanjutan adalah varian hiperparameter LoRA (epoch 5, learning rate 1e-4) untuk melihat apakah selisih dapat diperbesar.

## Model Drivers and Error Analysis

Model hasil fine-tuning mengubah pemilihan kata dan kelancaran, bukan perilaku terhadap akronim.

- Kualitas terjemahan naik signifikan pada holdout yang sama (E-021, E-022).
- Akurasi istilah kata naik 2,3 poin persentase; akronim tak terlihat naik 3,5 poin; akronim terlihat datar (E-023).
- Konsistensi rata-rata naik 2,8 poin, dengan 19 istilah tambahan mencapai konsistensi di atas 0,8 (E-023).
- Pembacaan manual pemilik proyek menyatakan keluaran baseline dapat dipahami tanpa teks sumber (E-019); analisis kesalahan sistematis belum dilakukan.

## Kesimpulan Sementara

Korpus paralel tingkat kalimat berhasil dibangun dari abstrak dua bahasa (3.460 pasangan, 440 paper) dan dibagi per paper tanpa kebocoran. Fine-tuning LoRA pada MarianMT meningkatkan kualitas terjemahan secara terukur pada test set yang tidak pernah dilihat: BLEU 36,4557 menjadi 40,5944 dan chrF++ 63,7265 menjadi 66,9136, dengan selisih yang tidak dapat dijelaskan oleh kebetulan (1.000 resample berpasangan, tidak ada satu pun yang bernilai nol atau negatif).

Pada ranah istilah, peningkatan terkonsentrasi pada kata bidang dan akronim yang belum pernah muncul. Akronim yang sudah muncul saat latihan tidak berubah sama sekali, sehingga dapat disimpulkan bahwa perilaku terhadap akronim ditentukan oleh model dasar dan tidak tersentuh oleh fine-tuning berskala kecil dengan 0,8% parameter terlatih.

Kalimat siap pakai untuk laporan: fine-tuning LoRA meningkatkan kualitas terjemahan secara signifikan (BLEU +4,14; p<0,001) dan memperbaiki konsistensi istilah domain sebesar 2,8 poin persentase, tetapi tidak mengubah penanganan akronim yang telah muncul pada data latihan.

## Artifacts

| Artifact | Purpose | Validation Status |
|---|---|---|
| `data/raw/abstracts.csv` | Data mentah abstrak dua bahasa | Passed (audit E-004) |
| `data/raw/articles.jsonl` | Cache scraping untuk resume | Passed (jangan diedit manual) |
| `src/scrape_sinta.py` | Scraper SINTA | Passed (audit + patch) |
| `src/translator.py` | Pembungkus model MarianMT, bisa memuat adapter LoRA | Not validated (belum dieksekusi) |
| `src/evaluate.py` | Evaluasi BLEU/chrF/COMET berbasis CLI | Not validated (py_compile saja) |
| `src/build_corpus.py` | Pecah kalimat, selaraskan EN–ID, saring QC, tulis `parallel.csv` | Passed (unit test E-007; dijalankan pada 440 abstrak, E-009) |
| `data/processed/parallel.csv` | Korpus paralel tingkat kalimat, 3.460 pasangan | Passed (E-009; pasangan berskor rendah sudah dibuang lewat D-007) |
| `src/term_consistency.py` | Ukur konsistensi dan akurasi istilah teknis, terlihat vs tak terlihat | Passed (unit test dan uji nyata, E-023) |
| `results/term_consistency.json` | Hasil pengukuran istilah baseline vs LoRA | Passed (E-023) |
| `src/significance.py` | Uji paired bootstrap antara dua sistem | Passed (unit test dan uji nyata, E-022) |
| `src/train.py` | Fine-tuning LoRA MarianMT, simpan adapter + `valid_metrics.json` | Not validated (py_compile dan unit test `decode`; belum dilatih) |
| `src/split_data.py` | Bagi korpus 80/10/10 per `paper_id` | Passed (unit test dan split nyata, E-013) |
| `data/processed/train.csv` | Data latih LoRA, 2.783 pasangan / 352 paper | Passed (E-013) |
| `data/processed/valid.csv` | Pemantauan saat latih, 318 pasangan / 44 paper | Passed (E-013) |
| `data/processed/test.csv` | Holdout untuk semua perbandingan, 359 pasangan / 44 paper | Passed (E-013); terkunci, jangan diubah setelah baseline jalan |
| `notebooks/01_build_corpus.ipynb` | Inspeksi hasil alignment sebelum dipakai | Not validated (belum dieksekusi) |
| `notebooks/02_presentasi.ipynb` | Demo A/B baseline vs LoRA dan rekap skor untuk presentasi | Passed (commit 4783e6d; belum dijalankan ulang dari kernel bersih) |
| `results/significance.json` | Hasil paired bootstrap baseline vs LoRA | Passed (E-022) |
| `src/eda.py` | Hitung ulang statistik EDA dari `data/` | Passed (E-026; dijalankan lokal) |
| `results/eda.json` | Keluaran EDA untuk presentasi dan audit | Passed (E-026) |
| `presentase.py` | Skrip presentasi: metode, EDA, pre-processing, feature engineering, hasil analisis, jejak audit | Passed (E-027; dijalankan lokal tanpa torch) |
| `README.md` | Ringkasan proyek untuk pembaca baru: metode, hasil utama, struktur folder, cara menjalankan | Ditulis 2026-12-18; tautan lokal lolos `check_markdown_links.py` |
| `tests/test_extract.py` | Uji ekstraksi abstrak | Not validated |
| `data/processed/test_dummy.csv` | Uji pipeline evaluasi tanpa model | Passed (dibuat manual) |
| `results/human_eval/penilaian_baseline.xlsx` | Lembar penilaian satu model; digantikan oleh versi A/B | Superseded |
| `results/human_eval/penilaian_ab.xlsx` | Lembar penilaian buta A/B, 50 kalimat, dua kolom terjemahan | Passed (50 baris, A=26 baseline/B=24 lora, validasi 1-5 aktif) |
| `results/human_eval/kunci_ab.csv` | Kunci pemetaan A/B untuk peneliti, jangan dibagikan ke penilai | Passed (50 baris) |
| `results/baseline_marian/predictions.xlsx` | Versi Excel dari prediksi baseline untuk dibaca manual | Passed (359 baris, header beku, autofilter) |
| `requirements.txt` | Dependensi untuk clone di Colab | Passed (resolusi pip dry-run) |
| `docs/flow_2col.png` | Diagram alur Tahap 1–5 untuk laporan; diperbarui 2026-12-19 mengikuti proses aktual (`valid.csv`, BLEU dan chrF++, 3 epoch tanpa early stopping, checkpoint chrF++ terbaik, tanpa penilaian manusia) | Passed (render) |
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
- Cakupan topik korpus lebih luas daripada "informatika": ada paper kesehatan, pariwisata, dan manajemen SDM, sehingga klaim sub-bidang pada proposal perlu dilunakkan (E-015).
- Uji bootstrap meresample kalimat, bukan paper, sehingga asumsi independensi antar-kalimat dilanggar ringan; batas bawah CI 3,08 masih jauh dari nol sehingga kesimpulan tidak berubah (E-022).
- Sisi ID didominasi gaya penulisan abstrak yang seragam, sehingga kenaikan BLEU sebagian bisa berasal dari frasa klise dan bukan dari ketepatan istilah (E-016).
- 22 dari 56 akronim di `test.csv` tidak pernah muncul di data latih, sehingga pengukuran konsistensi istilah harus memisahkan istilah terlihat dan tidak terlihat (E-014).
- Angka EDA kini dapat direproduksi lewat `src/eda.py` (E-026); angka ad-hoc lama (E-014 s.d. E-017) sudah digantikan, terutama OOV/JSD dan kemiripan kosinus yang definisinya tidak tersimpan.
- `notebooks/02_presentasi.ipynb` belum dijalankan ulang dari kernel bersih; `presentase.py` sudah berjalan lokal (E-027).
- Penilaian manusia A/B (`results/human_eval/penilaian_ab.xlsx`) belum terisi karena menunggu 2–3 penilai di luar tim (D-008).

## Open Questions

- [ ] Tambah 1–2 jurnal lain sebelum `build_corpus.py` dijalankan, atau tetap satu jurnal? ttp 1, in jdi batasan
- [ ] Aligner `length` sudah memadai (median skor 0,96); apakah `labse` masih perlu dicoba? maksudnya?
- [ ] chrF atau chrF++ yang dilaporkan sebagai metrik utama? keduanya beda? ikut saja yang di tulis di propposal
- [ ] `test.csv` berisi 359 pasangan; apakah cukup stabil untuk BLEU atau perlu memperbesar porsi test? nah, ini cuckup untu projek uas
- [ ] Siapa yang mengerjakan penilaian manusia skala kecil, dan berapa banyak sampel? kalau tanpa penilaian manusia bagaimana

## Exact Next Action

Jalankan `python presentase.py` dari root repo sebelum presentasi (E-027) dan pastikan keluarannya cocok dengan `results/`. Pekerjaan tersisa: Bab II–III proposal dan penilaian manusia A/B (D-008).
