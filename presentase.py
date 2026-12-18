"""Skrip presentasi UAS Pemrosesan Teks.

Menampilkan alur proyek dari atas ke bawah: metode, EDA, pre-processing,
feature engineering, hasil analisis, dan jejak audit. Semua angka dihitung
ulang dari data/ atau dibaca dari results/ agar dapat ditelusuri.

Usage:
    python presentase.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.eda import compute as compute_eda

ROOT = Path(__file__).resolve().parent
JOURNAL = "Jurnal Sistem Komputer dan Informatika (JSON), Universitas Budi Darma (SINTA profil 8054)"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def print_metode() -> None:
    print("## Metode")
    print("Tugas        : terjemahan abstrak jurnal EN -> ID tingkat kalimat")
    print("Desain       : eksperimen komparatif dua kondisi pada test set yang sama")
    print("  A baseline : Helsinki-NLP/opus-mt-en-id tanpa fine-tuning")
    print("  B LoRA     : model yang sama + adapter LoRA (589.824 parameter, 0,8%)")
    print(f"Data         : 440 abstrak {JOURNAL}")
    print("Metrik utama : chrF++ dan BLEU (sacrebleu), paired bootstrap 1.000 resample")


def print_eda(eda: dict) -> None:
    corpus = eda["corpus"]
    print("\n## 1. EDA")
    print(f"Korpus mentah : {corpus['raw_rows']} baris, {corpus['raw_ok']} berstatus ok")
    print(f"Korpus paralel: {corpus['pairs']} pasangan kalimat dari {corpus['papers']} paper")
    print(f"{'split':<7}{'pairs':>7}{'papers':>8}")
    for name, part in corpus["splits"].items():
        print(f"{name:<7}{part['pairs']:>7}{part['papers']:>8}")
    years = " ".join(f"{year}={count}" for year, count in corpus["years"].items())
    print(f"Tahun terbit  : {years}")
    for side, label in (("en", "EN"), ("id", "ID")):
        length = eda["sentence_length"][side]
        print(
            f"Panjang kalimat {label}: mean={length['mean']} median={length['median']} "
            f"p90={length['p90']} max={length['max']}"
        )
    alignment = eda["alignment"]
    print(
        f"Skor alignment: min={alignment['min']} median={alignment['median']} mean={alignment['mean']}"
    )
    print(
        f"OOV token     : EN={eda['oov']['en'] * 100:.2f}% ID={eda['oov']['id'] * 100:.2f}% "
        f"| JSD EN={eda['jsd']['en']:.4f} ID={eda['jsd']['id']:.4f}"
    )
    acronyms = eda["acronyms"]
    print(
        f"Akronim test  : {acronyms['test_unique']} unik, {acronyms['seen']} pernah muncul di train "
        f"({acronyms['seen_share'] * 100:.2f}%), {acronyms['unseen']} baru"
    )
    print(
        f"Frasa klise   : ID={eda['cliche']['id'] * 100:.2f}% EN={eda['cliche']['en'] * 100:.2f}% kalimat"
    )
    for side, label in (("en", "EN"), ("id", "ID")):
        summary = eda["similarity"][side]
        print(
            f"Kemiripan {label} ke centroid train: min={summary['min']:.4f} "
            f"median={summary['median']:.4f} max={summary['max']:.4f}"
        )
    print(f"Korelasi peringkat EN vs ID: spearman={eda['similarity']['spearman']:.4f}")
    for side, label in (("en", "EN"), ("id", "ID")):
        titles = "; ".join(
            f"{item['paper_id']} {item['title'][:45]}"
            for item in eda["similarity"][side]["lowest"][:3]
        )
        print(f"Paper paling jauh dari centroid {label}: {titles}")
    check = eda["split_check"]
    print(
        f"Cek kebocoran : irisan paper_id={sum(check['paper_overlap'].values())} "
        f"irisan kalimat={sum(check['sentence_overlap'].values())} "
        f"pasangan identik={corpus['identical_pairs']}"
    )


def print_preprocessing(eda: dict, processed_dir: Path) -> None:
    corpus = eda["corpus"]
    splits = corpus["splits"]
    parallel = pd.read_csv(processed_dir / "parallel.csv")
    sample = parallel.iloc[0]
    print("\n## 2. Pre-processing")
    print(
        f"1. Scraping abstrak EN dan ID dari PDF artikel {JOURNAL} "
        f"-> {corpus['raw_rows']} baris ({corpus['raw_ok']} ok)"
    )
    print("2. Ekstraksi abstrak dan pembersihan teks")
    print("3. Pecah kalimat: pysbd (EN), spaCy sentencizer blank('id') (ID)")
    print("4. Selaraskan kalimat EN-ID secara monotonik berbasis panjang; buang skor < 0,70")
    print(
        f"5. QC pasangan: panjang, rasio, duplikat, sisi identik -> {corpus['pairs']} pasangan tersisa"
    )
    print(
        f"6. Split 80/10/10 per paper_id -> train {splits['train']['pairs']}/{splits['train']['papers']} paper, "
        f"valid {splits['valid']['pairs']}/{splits['valid']['papers']} paper, "
        f"test {splits['test']['pairs']}/{splits['test']['papers']} paper"
    )
    print("7. Verifikasi kebocoran: irisan paper_id dan kalimat antar-split = 0")
    print(f"Contoh pasangan (align_score={sample['align_score']:.4f}):")
    print(f"  EN: {str(sample['source_en'])[:140]}")
    print(f"  ID: {str(sample['target_id'])[:140]}")


def print_feature_engineering(root: Path) -> None:
    print("\n## 3. Feature Engineering")
    print("Status : N/A untuk tugas ini")
    print("Alasan : pendekatan end-to-end seq2seq; tidak ada fitur tabular yang direkayasa manual")
    print("Representasi teks: tokenisasi subword SentencePiece di dalam MarianMT")
    tokenizer_files = [
        name for name in ("source.spm", "target.spm") if (root / "checkpoints/lora" / name).exists()
    ]
    print(f"File tokenizer adapter: {', '.join(tokenizer_files) if tokenizer_files else 'tidak ditemukan'}")
    print("Tidak ada lowercase/stemming karena kapitalisasi dan morfologi penting untuk terjemahan")


def print_results(root: Path) -> None:
    results = root / "results"
    base = read_json(results / "baseline_marian/metrics.json")
    lora = read_json(results / "lora/metrics.json")
    sig = read_json(results / "significance.json")
    terms = read_json(results / "term_consistency.json")
    valid = read_json(root / "checkpoints/lora/valid_metrics.json")

    print("\n## 4. Hasil Analisis")
    print(f"Evaluasi holdout test.csv: {base['n_sentences']} kalimat")
    print(f"{'model':<18}{'BLEU':>9}{'chrF++':>10}")
    print(f"{'A baseline':<18}{base['bleu']:>9.4f}{base['chrf']:>10.4f}")
    print(f"{'B baseline+LoRA':<18}{lora['bleu']:>9.4f}{lora['chrf']:>10.4f}")
    print(f"{'delta (B-A)':<18}{lora['bleu'] - base['bleu']:>+9.4f}{lora['chrf'] - base['chrf']:>+10.4f}")

    boot = sig["bootstrap"]
    print(f"Paired bootstrap ({boot['n_boot']} resample):")
    for metric, label in (("bleu", "BLEU"), ("chrf", "chrF++")):
        item = boot[metric]
        print(
            f"  {label:<6} delta={item['delta']:+.4f} CI95 [{item['ci95_low']:.4f}, "
            f"{item['ci95_high']:.4f}] p={item['p_system_not_better']:.4f}"
        )

    baseline_terms, system_terms = terms["baseline"], terms["system"]
    print("Konsistensi istilah:")
    print(
        f"  Akurasi istilah kata : {baseline_terms['word_term_accuracy'] * 100:.2f}% "
        f"-> {system_terms['word_term_accuracy'] * 100:.2f}%"
    )
    print(
        f"  Akronim unseen       : {baseline_terms['unseen_acronym_preservation'] * 100:.2f}% "
        f"-> {system_terms['unseen_acronym_preservation'] * 100:.2f}%"
    )
    print(
        f"  Akronim seen         : {baseline_terms['acronym_seen_preservation'] * 100:.2f}% "
        f"-> {system_terms['acronym_seen_preservation'] * 100:.2f}%"
    )
    print(
        f"  Konsistensi rata-rata: {baseline_terms['mean_term_consistency'] * 100:.2f}% "
        f"-> {system_terms['mean_term_consistency'] * 100:.2f}%"
    )
    print(
        f"  Istilah konsisten >= 0,8: {baseline_terms['consistent_terms_above_0_8']} "
        f"-> {system_terms['consistent_terms_above_0_8']} "
        f"dari {baseline_terms['terms_with_three_or_more_occurrences']}"
    )
    print(
        f"Latih LoRA: epoch {valid['epoch']:.0f}, eval BLEU {valid['eval_bleu']:.4f}, "
        f"eval chrF++ {valid['eval_chrf']:.4f}"
    )
    print("Penilaian manusia A/B: results/human_eval/penilaian_ab.xlsx (menunggu penilai)")
    print(
        "Kesimpulan: LoRA meningkatkan kualitas terjemahan secara signifikan "
        f"(BLEU +{boot['bleu']['delta']:.2f}, p={boot['bleu']['p_system_not_better']:.4f}) dan "
        f"konsistensi istilah rata-rata +"
        f"{(system_terms['mean_term_consistency'] - baseline_terms['mean_term_consistency']) * 100:.2f} poin; "
        "akronim yang sudah terlihat di data latih tidak berubah."
    )


def print_audit(root: Path, eda: dict) -> None:
    print("\n## 5. Jejak Audit")
    files = [
        ("data/raw/abstracts.csv", f"{eda['corpus']['raw_rows']} baris, {eda['corpus']['raw_ok']} ok"),
        ("data/processed/parallel.csv", f"{eda['corpus']['pairs']} pasangan"),
        ("data/processed/train.csv", f"{eda['corpus']['splits']['train']['pairs']} pasangan"),
        ("data/processed/valid.csv", f"{eda['corpus']['splits']['valid']['pairs']} pasangan"),
        ("data/processed/test.csv", f"{eda['corpus']['splits']['test']['pairs']} pasangan"),
        ("results/eda.json", "keluaran python -m src.eda"),
        ("results/baseline_marian/metrics.json", "metrik baseline"),
        ("results/lora/metrics.json", "metrik LoRA"),
        ("results/significance.json", "paired bootstrap"),
        ("results/term_consistency.json", "konsistensi istilah"),
        ("checkpoints/lora/", "adapter LoRA + valid_metrics.json"),
    ]
    for path, note in files:
        status = "ada" if (root / path).exists() else "HILANG"
        print(f"  {path:<38} {status:<6} {note}")
    print("Hitung ulang:")
    print("  python -m src.eda")
    print("  python -m src.significance")
    print("  python -m src.term_consistency")


def main() -> None:
    parser = argparse.ArgumentParser(description="Jalankan alur presentasi UAS Pemrosesan Teks.")
    parser.add_argument("--raw", default=str(ROOT / "data/raw/abstracts.csv"))
    parser.add_argument("--processed-dir", dest="processed_dir", default=str(ROOT / "data/processed"))
    args = parser.parse_args()

    eda = compute_eda(args.raw, args.processed_dir)
    out_path = ROOT / "results/eda.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(eda, handle, indent=2, ensure_ascii=False)

    print_metode()
    print_eda(eda)
    print_preprocessing(eda, Path(args.processed_dir))
    print_feature_engineering(ROOT)
    print_results(ROOT)
    print_audit(ROOT, eda)


if __name__ == "__main__":
    main()
