# Dari PPT ke kode · Panduan latihan presentasi

**Pertanyaan utama** — Apakah MarianMT yang disesuaikan dengan LoRA menghasilkan terjemahan abstrak informatika yang lebih dekat dengan referensi jurnal dan lebih konsisten dalam memakai istilah?

**Kalimat transisi setelah PPT**

> Untuk memperlihatkan proses di balik angka tadi, saya akan menunjukkan satu contoh dari artikel 9572. Kita bisa melihat bagaimana dua abstrak dipasangkan, bagaimana model menerima teks, lalu apa yang berubah setelah pelatihan.

## 1. Navigasi cepat saat diminta membuka kode

Buka [notebook](../notebooks/02_notebookf.ipynb) di VS Code. Gunakan **Ctrl+F** untuk mencari potongan kode di kolom kedua. Untuk pindah ke skrip, tekan **Ctrl+P**, ketik misalnya `src/train.py:92`, lalu Enter. Nomor sel di bawah menghitung Markdown dan kode dari atas, bukan nomor eksekusi kernel.

| Pertanyaan dosen | Cari di notebook | Buka di VS Code |
|---|---|---|
| Dari mana abstraknya? | `raw = pd.read_csv` | `src/scrape_sinta.py:72` dan `:227` |
| Bagaimana mendeteksi data kosong? | `missing =` | Sel 6 dan 8 langsung memakai pandas |
| Mengapa jumlah kalimat berbeda? | `paper = ok.loc` | `src/build_corpus.py:29` |
| Bagaimana mencari pasangan? | `rebuilt, stats` | `src/build_corpus.py:76`, lalu `:131` |
| Di mana pembagian datanya? | `splits =` | `src/split_data.py:21` |
| Apa yang menjadi label? | `pieces =` | `src/train.py:53` |
| Di mana LoRA dipasang dan dilatih? | `adapter_config.json` | `src/train.py:92`, lalu cari `trainer.train()` |
| Bagaimana memilih model terbaik? | `trainer_state.json` | `src/train.py:121` |
| Bagaimana menghasilkan terjemahan? | `translate_abstract` | `src/translator.py:38` dan `:58` |
| Apakah referensi ikut masuk ke model uji? | `refs =` | `src/evaluate.py:69` |
| Dari mana skor dan intervalnya? | `corpus_bleu`, `significance.json` | `src/evaluate.py:35`, `src/significance.py:30` |
| Bagaimana konsistensi diukur? | `term_consistency.json` | `src/term_consistency.py:48` dan `:85` |

## 2. Ikuti satu artikel dari awal sampai akhir

### Sel 2–8 · Dari artikel ke data yang bisa dipakai

Sel 2 mencari folder proyek melalui keberadaan `src/build_corpus.py`. `ROOT` adalah lokasi proyek. `DATA`, `RES`, dan `CK` menunjuk ke data, hasil eksperimen, dan model tersimpan. Menambahkan ROOT ke `sys.path` memungkinkan notebook mengimpor fungsi di folder src.

[scrape_sinta.py](../src/scrape_sinta.py) mengumpulkan tautan artikel dari profil jurnal JSON di SINTA, lalu mengekstrak abstrak dari sumber artikel. Notebook langsung membaca CSV hasilnya. `raw.status.eq('ok')` menghasilkan penanda benar/salah. `.loc[...]` mengambil baris lengkap dan `.copy()` membuat salinan untuk diolah.

**Baca grafiknya.** Dari 488 artikel, 440 lengkap. Dua kehilangan abstrak Inggris dan 46 kehilangan abstrak Indonesia. Median panjang abstrak lengkap 197,5 kata EN dan 175 kata ID. Pada diagram pencar, setiap titik mewakili satu artikel. Titik di bawah garis berarti versi Indonesia lebih pendek. Itu saja belum membuktikan ada informasi yang hilang.

### Sel 10–12 · Mengapa dua abstrak tidak langsung dipasangkan per baris?

Artikel 9572 menghasilkan sembilan kalimat Inggris dan delapan kalimat Indonesia. Jika kalimat kedua diterjemahkan menjadi dua kalimat, posisi kalimat berikutnya bisa bergeser. Di [build_corpus.py](../src/build_corpus.py), `normalize` merapikan spasi dan menghapus tanda hubung lunak. Spasi ekstra pada contoh notebook sengaja ditambahkan untuk demonstrasi. pySBD memisahkan teks Inggris dan spaCy memisahkan teks Indonesia.

**Coba hitung sendiri.** Buka baris pertama [test.csv](../data/processed/test.csv). Kalimat Inggris memiliki 136 karakter dan referensi Indonesia 150 karakter.

- Biaya perbedaan panjang = |136 − 150| / (136 + 150) = 14 / 286 ≈ 0,049.
- Skor penyelarasan = 1 − biaya ≈ **0,951**. Pasangan melewati ambang 0,70.
- Ini ukuran kemiripan panjang. Menyebutnya sebagai akurasi terjemahan 95,1% akan keliru.

**Cara menjelaskan algoritma.** `MOVES` menyediakan pilihan 1:1, 1:2, 2:1 atau melewati satu sisi. `dp[i][j]` menyimpan biaya terkecil sampai i kalimat Inggris dan j kalimat Indonesia. `back` menyimpan langkah sebelumnya agar urutan pasangan terbaik bisa ditelusuri kembali. Tujuannya menjaga urutan seluruh abstrak dan menghindari keputusan yang tampak bagus hanya pada satu pasangan. LaBSE tersedia sebagai pilihan. Eksperimen ini memakai `length`.

Dari 3.510 kandidat, 18 gugur karena skor rendah dan 32 gagal pemeriksaan lain. `keep_pair` memeriksa panjang 4–80 kata per sisi, rasio kata 0,5–2,0 dan teks yang identik. Hasil akhirnya 3.460 pasangan. Sel 12 benar-benar membangun ulang pasangan lalu membandingkannya dengan CSV memakai `assert_frame_equal`. Jika pemeriksaan gagal, telusuri perbedaan data atau parameter.

### Sel 14 · Pisahkan artikel sebelum melatih model

[split_data.py](../src/split_data.py) mengacak daftar ID artikel unik dengan seed bawaan 13, lalu menempatkan semua kalimat satu artikel dalam kelompok yang sama. Sel 14 membaca dan memeriksa hasil pembagian yang sudah tersimpan.

| Kelompok | Artikel | Pasangan | Kegunaan |
|---|---:|---:|---|
| Latih | 352 | 2.783 | Memperbarui parameter LoRA |
| Validasi | 44 | 318 | Memilih versi model terbaik |
| Uji | 44 | 359 | Membandingkan model pada artikel yang disisihkan |

**Mengapa 318 dan 359 berbeda?** Proporsi 80/10/10 berlaku pada artikel. Setiap artikel punya jumlah kalimat berbeda. Pemisahan berdasarkan artikel mengurangi risiko model melihat konteks artikel uji saat belajar.

### Sel 17–21 · Dari teks menjadi model yang disesuaikan

Kalimat pertama artikel 9572 memiliki 19 kata dan menghasilkan 26 token termasuk penanda akhir. SentencePiece bisa memecah satu kata menjadi beberapa bagian. ID menunjukkan posisi di kosakata. Mask 1 menandai token aktif dan 0 menandai padding. Notebook memperlihatkan 12 posisi awal. Di [train.py](../src/train.py), `preprocess` mengubah teks Inggris menjadi masukan dan ID teks Indonesia menjadi `labels`. Saat latihan, model belajar memprediksi urutan token Indonesia.

**Kalau diminta menunjukkan proses training, langsung buka train.py.** Tunjukkan tiga langkah ini.

1. `from_pretrained` memuat MarianMT yang sudah tersedia. Encoder membaca sumber, decoder menghasilkan token target satu per satu.
2. `get_peft_model` memasang LoRA pada `q_proj` dan `v_proj`. Query membantu menentukan informasi yang dicari, value membawa informasi yang diteruskan. Bobot dasar tetap. Dua matriks kecil mempelajari koreksi bobot. Rank 16 menentukan ukuran bagian tengah kedua matriks, alpha 32 memberi faktor skala 32/16 = 2, dan dropout 0,05 diterapkan saat latihan. Parameter yang dilatih 589.824 atau sekitar 0,8%. Angka ini bukan persentase kenaikan kualitas.
3. `trainer.train()` menjalankan pelatihan. Setelah tiga epoch, versi dengan chrF++ validasi tertinggi dipilih. `load_best_model_at_end=True` memuat kembali versi terbaik. Pelatihan tidak dihentikan lebih awal.

Sel 19 membaca konfigurasi adapter. Sel 21 membaca riwayat pelatihan yang tersimpan. Grafik itu tidak melatih ulang model. Loss validasi turun dari 1,6805 menjadi 1,6438 dan chrF++ validasi naik dari 64,61 menjadi 65,79. Epoch ketiga terpilih pada langkah 522. Skor validasi dan uji berasal dari data berbeda.

### Sel 23–31 · Makna hasil, bukan sekadar angka

[evaluate.py](../src/evaluate.py) memberikan `source_en` kepada penerjemah. Referensi `target_id` dipakai sesudah terjemahan dihasilkan. Sel 23 membaca prediksi dua model, memastikan urutan data cocok dengan test.csv, menghitung ulang skor dengan SacreBLEU dan membandingkannya dengan metrik tersimpan.

| Ukuran | Baseline | LoRA | Cara menjelaskan |
|---|---:|---:|---|
| BLEU | 36,4557 | 40,5944 | Naik 4,14 poin. Lebih banyak kecocokan rangkaian kata secara keseluruhan, dengan penalti untuk keluaran terlalu pendek. |
| chrF++ | 63,7265 | 66,9136 | Naik 3,19 poin. Memeriksa karakter dan kata. `word_order=2` memasukkan kata tunggal serta pasangan kata. |
| Akurasi padanan | 58,55% | 60,87% | Naik 2,32 poin persentase. Setiap kemunculan yang diperiksa ikut dihitung. |
| Konsistensi | 62,75% | 65,56% | Naik 2,81 poin persentase. Setiap istilah berulang mendapat bobot sama. |
| Akronim dikenal | 58,29% | 58,12% | Turun 0,17 poin persentase. |
| Akronim baru | 34,29% | 37,83% | Naik 3,54 poin persentase, tetapi masih di bawah 40%. |

**Sel 25.** [significance.py](../src/significance.py) mengambil 359 indeks dengan pengembalian sebanyak 1.000 putaran. Kedua model memakai indeks yang sama di setiap putaran agar perbandingannya adil. Interval 95% selisih BLEU 3,08–5,35 dan chrF++ 2,48–3,91 berada di atas nol. Ini mendukung peningkatan di korpus uji. Sampel diambil per kalimat sehingga hubungan antarkalimat dalam satu artikel belum diperhitungkan. Garis pada grafik berasal dari JSON. Titik menunjukkan selisih asli, bukan rata-rata bootstrap.

**Sel 27.** [term_consistency.py](../src/term_consistency.py) membentuk kandidat padanan dari kata yang sering muncul bersama di data latih. Fungsi `score` memeriksa keberadaan padanan utama dalam prediksi. Jika istilah A cocok 9 dari 10 kali dan B cocok 1 dari 4 kali, akurasi gabungan 10/14 = 71,43%, sedangkan rata-rata kedua istilah (90% + 25%)/2 = 57,5%. Ini contoh latihan. Pada eksperimen, konsistensi dihitung atas 525 istilah yang muncul minimal tiga kali. Pencocokan teks dapat melewatkan sinonim dan menganggap potongan kata sebagai kecocokan. Hasil ini bukan penilaian manusia.

**Sel 29.** Bandingkan “JConnect Mobile is an application” dengan referensi “JConnect Mobile merupakan aplikasi”. Baseline memilih “adalah” dan LoRA “merupakan”. Keduanya masuk akal, tetapi LoRA lebih dekat ke referensi. Kedua model menulis “JConnec” tanpa huruf t. Contoh ini menjelaskan mengapa skor yang lebih tinggi belum menjamin nama produk diterjemahkan dengan tepat.

## 3. Jika diminta demo langsung

Sel 33–38 menggunakan [translator.py](../src/translator.py). Cek `DEMO` di file yang sedang terbuka. Jika False, blok `if DEMO` dilewati. Untuk mencoba, jalankan sel persiapan di awal notebook lalu aktifkan True dan jalankan sel lampiran secara berurutan. Setelah kedua model dimuat, cukup ubah `ABSTRACT_EN` dan jalankan ulang dari sel teks sampai akhir.

> This study evaluates the accuracy of a sentiment analysis model. The model was tested on Indonesian product reviews.

Model A memuat MarianMT asli. Model B memakai adapter dari checkpoints/lora. `translate_abstract` memisahkan kalimat, memanggil `translate_sentences`, lalu menyatukan hasilnya. Kalimat kurang dari tiga kata dilewati oleh pemisah demo. `generate` memakai empat kandidat jalur pencarian secara bawaan. `torch.no_grad()` menonaktifkan pencatatan gradien saat inferensi. Dua sel HTML terakhir hanya mengatur tampilan. Untuk teks baru tanpa referensi, tunjukkan hasil berdampingan tanpa mengklaim skor BLEU baru.

Jika demo gagal, buka sel 29 dan jelaskan bahwa keluarannya berasal dari prediksi uji yang tersimpan.

## 4. Skrip pendukung dan latihan terakhir

- [eda.py](../src/eda.py) menghitung ringkasan tambahan seperti kosakata yang belum muncul di train, akronim, dan kemiripan TF-IDF antarartikel terhadap pusat data latih. TF-IDF di sini untuk eksplorasi. Model penerjemah memakai token.
- [make_human_eval.py](../src/make_human_eval.py) menyiapkan lembar penilaian A/B dengan urutan diacak. Pembuatan lembar belum menghasilkan skor manusia. COMET juga hanya opsi di evaluate.py.
- [to_spreadsheet.py](../src/to_spreadsheet.py) membantu mengekspor hasil. [__init__.py](../src/__init__.py) menandai paket Python.

**Latihan tanpa melihat catatan.** Dalam 90 detik, ceritakan perubahan satu artikel menjadi pasangan kalimat, alasan pembagian per artikel, apa yang dilatih LoRA, dan satu kelemahan hasil terjemahan. Lalu coba temukan tiga baris kode dalam satu menit, yaitu `return abs(len(left)`, `trainer.train()`, dan `translator.translate_sentences`. Jika bisa menjelaskan masukan, proses, dan keluaran masing-masing, kamu sudah bisa menjawab pertanyaan inti tentang implementasi.
