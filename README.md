<div align="center">
  <h1>UAS Pemrosesan Teks</h1>
  <p><strong>Terjemahan abstrak jurnal Inggris ke Indonesia dengan MarianMT + LoRA</strong></p>

  <p align="center">
    <img src="https://img.shields.io/badge/Tugas-UAS_Pemrosesan_Teks-blue?style=flat-square" alt="Tugas">
    <img src="https://img.shields.io/badge/Bahasa-Python_3-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
    <img src="https://img.shields.io/badge/Model-MarianMT-orange?style=flat-square" alt="Model">
    <img src="https://img.shields.io/badge/Status-Selesai-success?style=flat-square" alt="Status">
  </p>

  <p align="center">
    Proyek UAS Pemrosesan Teks: membangun korpus paralel kalimat Inggris-Indonesia dari abstrak jurnal, lalu membandingkan terjemahan MarianMT biasa dengan MarianMT yang di-fine-tuning memakai LoRA.
  </p>
</div>

## Tentang Proyek

Penelitian ini mengecek satu pertanyaan: kalau MarianMT (`Helsinki-NLP/opus-mt-en-id`) di-fine-tuning pakai LoRA dengan korpus paralel hasil bangun sendiri, apakah kualitas terjemahan abstrak EN ke ID naik dibanding model yang sama tanpa fine-tuning?

Ada dua kondisi yang dibandingkan di test set yang sama:

- **A (baseline):** MarianMT tanpa fine-tuning.
- **B (LoRA):** MarianMT yang sama + adapter LoRA (589.824 parameter dilatih, 0,8% dari total parameter, 3 epoch).

## Hasil Utama

Diuji pada `data/processed/test.csv` (359 kalimat dari 44 paper yang tidak pernah dilihat saat latih):

| Model | BLEU | chrF++ |
|---|---|---|
| A - baseline | 36,4557 | 63,7265 |
| B - baseline + LoRA | 40,5944 | 66,9136 |
| Selisih (B - A) | +4,1387 | +3,1871 |

Uji signifikansi pakai paired bootstrap (1.000 kali resample kalimat):

- BLEU: delta +4,1875, CI95 [3,0768; 5,3454], p = 0,0000
- chrF++: delta +3,1846, CI95 [2,4768; 3,9101], p = 0,0000

Konsistensi istilah teknis juga ikut diukur:

| Ukuran | Baseline | LoRA |
|---|---|---|
| Akurasi istilah kata | 58,55% | 60,87% |
| Akronim unseen | 34,29% | 37,83% |
| Akronim seen | 58,29% | 58,12% |
| Konsistensi rata-rata | 62,75% | 65,56% |

Singkatnya: LoRA menaikkan kualitas terjemahan dan konsistensi istilah, tapi akronim yang sudah pernah muncul di data latih praktis tidak berubah.

## Datanya dari Mana

- Sumber: abstrak dua bahasa dari *Jurnal Sistem Komputer dan Informatika (JSON)*, Universitas Budi Darma, lewat SINTA (profil jurnal 8054). Artikelnya open access.
- Hasil scraping: 488 baris (`data/raw/abstracts.csv`), 440 di antaranya berstatus `ok`.
- Setelah dipecah per kalimat, diselaraskan, dan disaring QC: 3.460 pasangan kalimat EN-ID (`data/processed/parallel.csv`).
- Split 80/10/10 per `paper_id` supaya paper yang sama tidak bocor ke split lain:

| Split | Pasangan kalimat | Paper |
|---|---|---|
| train | 2.783 | 352 |
| valid | 318 | 44 |
| test | 359 | 44 |

## Alur Proyek

1. **Scraping** abstrak EN dan ID dari PDF artikel jurnal (`src/scrape_sinta.py`).
2. **Bangun korpus**: pecah kalimat (pysbd untuk EN, spaCy sentencizer untuk ID), selaraskan EN-ID secara monotonik, saring QC, buang pasangan dengan skor alignment di bawah 0,70 (`src/build_corpus.py`).
3. **Split** data per `paper_id` 80/10/10 (`src/split_data.py`).
4. **Evaluasi baseline**: terjemahkan `test.csv` pakai MarianMT (`src/translator.py`, `src/evaluate.py`).
5. **Fine-tuning LoRA** pada MarianMT (`src/train.py`), adapter disimpan di `checkpoints/lora/`.
6. **Evaluasi akhir**: metrik BLEU dan chrF++, uji paired bootstrap (`src/significance.py`), konsistensi istilah (`src/term_consistency.py`).
7. **EDA dan presentasi**: statistik korpus dihitung ulang oleh `src/eda.py`, lalu ditampilkan oleh `presentase.py`.

Catatan: di proyek ini tidak ada feature engineering manual. Modelnya end-to-end seq2seq, jadi teks langsung diubah jadi subword token SentencePiece di dalam MarianMT.

## Struktur Folder

```text
uas_pt/
├── data/
│   ├── raw/                 # abstracts.csv, articles.jsonl (hasil scraping)
│   └── processed/           # parallel.csv, train.csv, valid.csv, test.csv, test_dummy.csv
├── src/                     # kode utama: scraper, build_corpus, split, train, evaluate, eda, dll
├── tests/                   # tes otomatis (24 tes)
├── notebooks/               # 01_build_corpus.ipynb, 02_presentasi.ipynb
├── checkpoints/lora/        # adapter LoRA + valid_metrics.json
├── results/                 # metrik, prediksi, bootstrap, konsistensi istilah, eda.json
├── docs/                    # diagram alur (flow.png, flow_2col.png)
├── logs/                    # log scraping
├── presentase.py            # skrip presentasi dari metode sampai jejak audit
├── PROJECT_STATE.md         # catatan status, keputusan, dan bukti angka
└── requirements.txt
```

## Cara Menjalankan

### 1. Clone dan install dependensi

```bash
git clone https://github.com/schastiksrn/uas-pt.git
cd uas-pt
pip install -r requirements.txt
```

### 2. Jalankan presentasi

```bash
python presentase.py
```

Skrip ini menampilkan 5 bagian: metode, EDA, pre-processing, feature engineering (N/A), hasil analisis, dan jejak audit. Semua angka dihitung ulang dari `data/` atau dibaca dari `results/`, lalu `results/eda.json` ditulis ulang. Cukup butuh pandas, numpy, scikit-learn, dan scipy, jadi jalan tanpa GPU dan tanpa torch.

### 3. Hitung EDA saja

```bash
python -m src.eda
```

### 4. Jalankan tes

```bash
python -m pytest -q
```

Hasil terakhir: 24 passed. Tiap file tes juga bisa dijalankan sendiri, misalnya `python tests/test_split_data.py`.

### 5. Latih dan evaluasi model (butuh GPU, disarankan di Colab)

```bash
python -m src.train --train data/processed/train.csv --valid data/processed/valid.csv --out checkpoints/lora
python -m src.evaluate --test data/processed/test.csv --model Helsinki-NLP/opus-mt-en-id --out results/baseline_marian
python -m src.evaluate --test data/processed/test.csv --model Helsinki-NLP/opus-mt-en-id --adapter checkpoints/lora --out results/lora
python -m src.significance
python -m src.term_consistency
```

Untuk demo A/B tanpa melatih ulang, buka `notebooks/02_presentasi.ipynb` di Colab. Notebook itu mengunduh model dan membaca adapter dari `checkpoints/lora`.

## Tech Stack

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-%23F37626.svg?style=for-the-badge&logo=Jupyter&logoColor=white)
![Git](https://img.shields.io/badge/git-%23F05033.svg?style=for-the-badge&logo=git&logoColor=white)

## Catatan dan Batasan

- Semua abstrak berasal dari satu jurnal, jadi gaya penulisannya homogen dan generalisasinya terbatas.
- Satuan datanya kalimat, sehingga kohesi antar-kalimat dalam satu abstrak tidak dimodelkan.
- Abstrak bahasa Indonesia berpotensi hasil terjemahan mesin, dan penyaringnya belum diimplementasikan.
- Penilaian manusia A/B (`results/human_eval/penilaian_ab.xlsx`) sudah disiapkan tapi belum diisi penilai.
- Ada kemungkinan data uji mirip dengan data pretraining MarianMT; ini tidak bisa dihilangkan, hanya dilaporkan sebagai batasan.

## Dokumentasi Lain

- [PROJECT_STATE.md](PROJECT_STATE.md) - status proyek, daftar keputusan, dan bukti tiap angka.
- [notebooks/02_presentasi.ipynb](notebooks/02_presentasi.ipynb) - demo A/B baseline vs LoRA untuk Colab.
- [docs/flow_2col.png](docs/flow_2col.png) - diagram alur Tahap 1 sampai 5.
- [results/eda.json](results/eda.json) - hasil EDA yang dihitung `src/eda.py`.
- [results/significance.json](results/significance.json) - hasil paired bootstrap.
- [results/term_consistency.json](results/term_consistency.json) - hasil konsistensi istilah.
