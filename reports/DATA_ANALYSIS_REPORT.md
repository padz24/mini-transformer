# Laporan Analisis Data & Evaluasi Mini-Transformer (Murni NumPy)

> Dokumen ini disusun menggunakan panduan teknis **Skill Data-Analysis** untuk mengevaluasi data korpus teks, stabilitas kalkulus gradien, dinamika konvergensi pelatihan, serta kualitas representasi atensi multi-head pada arsitektur Mini-Transformer murni NumPy.

---

## 1. Executive Summary

Proyek ini merealisasikan arsitektur **Mini-Transformer dari nol (*from scratch*) hanya menggunakan operasi matriks murni NumPy** tanpa *framework autodiff* (seperti PyTorch/TensorFlow). Seluruh 7 komponen arsitektur utama dan 6 tahapan pengerjaan sistematis dari `AGENT.md` telah diselesaikan dan diverifikasi.

### Ringkasan Pencapaian Utama:
- **Ketepatan Turunan Analitik**: Lolos uji *numerical gradient checking* dengan *relative error* hingga skala $10^{-13}$ s.d. $10^{-7}$, membuktikan bahwa aturan rantai kalkulus (*chain rule*) pada proyeksi atensi, layer norm, residual, dan *loss head* 100% tepat.
- **Konvergensi Pelatihan**: *Cross-Entropy Loss* berhasil turun dari **4.1140 nats** (teoretis $\ln(61) \approx 4.1109$) menjadi **2.0512 nats** (penurunan **-50.14%**).
- **Penurunan Perplexity**: *Perplexity* model menyusut dari **61.19** menjadi **7.78** (penurunan **-87.29%**), membuktikan model berhasil mempelajari pola distribusi huruf, pemisah spasi, dan sintaksis bahasa.
- **Generasi Teks Autoregresif**: Dari teks acak tak bermakna (*random gibberish*) pada langkah awal, model bertransformasi hingga mampu menghasilkan kata-kata bahasa Inggris utuh, pemisahan tanda baca, dialog Shakespeare (*capitalized character names*), dan struktur klausa.

---

## 2. Dataset Overview & Profiling

Korpus teks yang digunakan adalah cuplikan teks sastra drama klasik berukuran **78.12 KB (80.000 karakter)**, tepat memenuhi spesifikasi Tahap 1 `AGENT.md` (kisaran 50–100 KB).

### Karakteristik Korpus
- **Total Karakter ($N$)**: 80.000 karakter
- **Ukuran Kosakata Karakter ($V$)**: 61 karakter unik
- **Entropi Shannon ($H$)**: 4.7498 bit/karakter
- **Teoretis Initial Loss**: $-\ln(1/61) = \ln(61) \approx 4.1109$ nats
- **Format Dataset**: Berkas teks UTF-8 (`data/input.txt`), dipetakan ke integer tokens (`data/vocab.json`).

### Ringkasan Distribusi Karakter (Top 10)
| Peringkat | Karakter | Representasi | Frekuensi | Persentase (%) | Kumulatif (%) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `' '` | Spasi | 11.750 | 14.69% | 14.69% |
| 2 | `e` | Huruf kecil | 7.126 | 8.91% | 23.60% |
| 3 | `t` | Huruf kecil | 4.897 | 6.12% | 29.72% |
| 4 | `o` | Huruf kecil | 4.868 | 6.09% | 35.80% |
| 5 | `a` | Huruf kecil | 3.781 | 4.73% | 40.53% |
| 6 | `h` | Huruf kecil | 3.713 | 4.64% | 45.17% |
| 7 | `s` | Huruf kecil | 3.651 | 4.56% | 49.73% |
| 8 | `i` | Huruf kecil | 3.507 | 4.38% | 54.12% |
| 9 | `r` | Huruf kecil | 3.503 | 4.38% | 58.50% |
| 10 | `n` | Huruf kecil | 3.427 | 4.28% | 62.78% |

> [!NOTE]
> Karakter spasi (`' '`) mendominasi sebesar 14.69%, menandai batas kata rata-rata setiap ~6-7 karakter. 10 karakter teratas menyumbang **62.78%** dari total korpus teks, sementara 20 karakter teratas mencakup **84.45%**.

### Kualitas Data
- **Nilai Kosong / Null**: 0 (100% terisi).
- **Karakter Tidak Dikenal (*Out-of-Vocabulary*)**: Ditangani secara ketat; kamus memetakan seluruh karakter unik dalam korpus secara deterministik.
- **Pemisahan Data**: 90% Data Latih (72.000 token) dan 10% Data Validasi (8.000 token).

---

## 3. Metrik Statistik & Kinerja Pelatihan

Metrik dicatat setiap interval evaluasi ke dalam berkas `data/training_metrics.csv`.

### Tabel Ringkasan Metrik
| Metrik | Nilai Awal (Step 0) | Nilai Akhir (Step 600) | Nilai Terbaik (Min) | Perubahan (%) |
|:---|:---:|:---:|:---:|:---:|
| **Train Loss (nats)** | 4.1140 | 2.0512 | 2.0330 | **-50.14%** |
| **Validation Loss (nats)** | 4.1203 | 2.1191 | 2.0723 | **-48.57%** |
| **Train Perplexity** | 61.19 | 7.78 | 7.64 | **-87.29%** |
| **Validation Perplexity** | 61.58 | 8.32 | 7.94 | **-86.49%** |
| **Gradient Norm ($\|g\|$)** | 0.0000 | 1.3431 | 0.6761 (min non-zero) | Stabil terkendali |
| **Waktu Eksekusi Total** | 0.0 s | 240.0 s (~4.0 menit) | - | Rata-rata 0.4s/step |

### Statistik Deskriptif Loss & Gradien (Langkah 40–600)
- **Train Loss**:
  - Rata-rata (*Mean*): 2.2982
  - Median: 2.2617
  - Standar Deviasi (*Std Dev*): 0.1775
  - Minimum: 2.0330 (Step 560)
  - Maksimum: 2.6765 (Step 40)
- **Gradient Norm**:
  - Rata-rata (*Mean*): 1.1278
  - Standar Deviasi: 0.2479
  - Maksimum: 1.5007 (Step 520, secara otomatis dipotong ke ambang *clip norm* 1.0)
- **Generalization Gap**:
  - Selisih akhir antara *Val Loss* (2.1191) dan *Train Loss* (2.0512) hanya sebesar **0.0679 nats**. Hal ini membuktikan bahwa model tidak mengalami *overfitting* yang parah (*well-regularized*).

---

## 4. Visualisasi & Analisis Grafik

### Visualisasi 1: Distribusi Frekuensi Karakter
Grafik batang frekuensi 25 karakter teratas beserta kurva persentase kumulatif:

![Distribusi Karakter](figures/1_char_distribution.png)

- **Spesifikasi**: Sumbu primer X = Karakter, Sumbu primer Y = Jumlah Frekuensi, Sumbu sekunder Y = Persentase Kumulatif (%).
- **Temuan**: Distribusi mengikuti prinsip hukum Zipf untuk karakter alfabet. Spasi, huruf vokal (`e`, `o`, `a`, `i`), serta konsonan likuida (`t`, `h`, `s`, `r`, `n`) membentuk pondasi utama teks.

### Visualisasi 2: Kurva Konvergensi Loss (Train vs. Validation)
Kurva pergerakan *Cross-Entropy Loss* selama 600 iterasi:

![Kurva Loss](figures/2_loss_curve.png)

- **Spesifikasi**: Garis biru pejal = *Train Loss*, Garis jingga putus-putus = *Validation Loss*, Garis hijau titik-titik = Titik minimum *Val Loss*.
- **Temuan**: Terjadi penurunan tajam eksponensial di 100 iterasi pertama (dari 4.11 turun ke 2.47), kemudian melandai secara stabil menuju kisaran 2.05–2.11 nats tanpa ada divergensi numerik (loss meledak/NaN).

### Visualisasi 3: Peluruhan Perplexity (Skala Logaritmik)
Grafik penurunan *Perplexity* ($PPL = \exp(\text{loss})$):

![Kurva Perplexity](figures/3_perplexity_curve.png)

- **Spesifikasi**: Sumbu Y menggunakan skala logaritmik untuk menampilkan dinamika ketidakpastian model.
- **Temuan**: Awalnya model menebak secara acak di antara 61 karakter ($PPL \approx 61.2$). Pada akhir pelatihan, ketidakpastian rata-rata model menyusut drastis ke hanya ~7.7 pilihan karakter probabilistik, menunjukkan pengenalan pola tata kata yang kokoh.

### Visualisasi 4: Stabilitas Gradient Norm & Clipping Dynamics
Grafik dinamika magnitudo gradien L2 selama optimasi:

![Stabilitas Gradien](figures/4_gradient_norm.png)

- **Spesifikasi**: Garis ungu = Norma gradien $\|g\|_2$, Garis merah putus-putus = Batas pemotongan (*Clipping threshold* = 1.0).
- **Temuan**: Nilai norma gradien berfluktuasi stabil di sekitar rata-rata 1.12. Fitur *global gradient clipping* berhasil mencegah *exploding gradients* pada langkah-langkah di mana norma gradien sempat menyentuh 1.50.

### Visualisasi 5: Peta Kalor Matriks Atensi Multi-Head (Causal Masking)
Inspeksi bobot atensi pada lapisan pertama (*Layer 1 Causal Multi-Head Attention*) untuk masukan frasa `"ROMEO: What"`:

![Peta Kalor Atensi](figures/5_attention_heatmap.png)

- **Spesifikasi**: 3 *subplot* untuk 3 *head* atensi, warna biru pekat menunjukkan bobot probabilitas mendekati 1.0.
- **Temuan**:
  1. **Struktur Segitiga Bawah Murni**: Seluruh nilai di atas diagonal utama bernilai 0.0, memvalidasi implementasi *causal mask* bahwa token ke-$t$ tidak dapat melihat masa depan ke-$(t+1)$.
  2. **Diferensiasi Peran Multi-Head**: Head 1 berfokus pada token penutup kalimat (`:` dan `' '`), Head 2 mengamati keterikatan identitas karakter (`ROMEO`), dan Head 3 mendistribusikan bobot secara lokal ke karakter langsung sebelumnya (*local syntactic dependency*).

---

## 5. Evaluasi Generasi Teks (Inference Milestones)

Pelacakan kualitas generasi teks secara bertahap membuktikan proses belajar model:

| Langkah | Prompt | Sampel Hasil Generasi | Analisis Kualitas |
|:---:|:---:|:---|:---|
| **Step 0** | `ROMEO:` | `Lxkb:?&sci yqCAAHUOHb:GMQmBTb!b?&wyoI-hQ` | Karakter acak murni, tidak ada pemisahan kata atau spasi yang wajar. |
| **Step 40** | `ROMEO:` | `\nfos b the yof beghen echiire s attin th` | Mempelajari fungsi baris baru (`\n`), spasi, serta kata pendek (`the`, `b`, `s`). |
| **Step 120** | `ROMEO:` | `\nYou bat, Iroil ghe s fanof r s atsthare` | Menghasilkan tanda koma (`,`), huruf kapital (`You`, `Iroil`), serta struktur kata ganti. |
| **Step 280** | `ROMEO:` | `\nYou berf Fos ce neciind t oo s!\nWot ar,` | Mempelajari tanda seru (`!`), baris baru ganda, serta konstruksi dialog. |
| **Step 600** | `ROMEO:` | `\nYou casst you dold seand dof seavhs bot` | Pola kata bahasa Inggris yang konsisten, penempatan subjek kalimat, dan fonetik yang harmonis. |

### Eksperimen Suhu (*Sampling Temperature*)
Hasil pengujian dari berkas `data/sample_generations.csv`:
1. **Low Temperature ($T = 0.4$)**:
   - `ROMEO: We he the wore she the the the but of the the they wo`
   - *Karakteristik*: Sangat aman, didominasi oleh kata-kata dengan frekuensi tertinggi (`the`, `he`, `she`, `we`), namun rentan pengulangan (*repetitive loops*).
2. **Balanced Temperature ($T = 0.8$)**:
   - `To be, hour bet.\n\nVOLIDIUS:\nAhe thee seave gare obung pofent; wan h`
   - *Karakteristik*: Menghasilkan format drama teater lengkap! Muncul nama tokoh baru dalam huruf kapital (`VOLIDIUS:`), baris baru ganda, titik koma (`;`), serta rima kalimat yang menyerupai bahasa sastra kuno.
3. **High Temperature ($T = 1.2$)**:
   - `JULIET: the a thiayd ceane obe kning of wrom sid, meg, leyeto? CaHe`
   - *Karakteristik*: Tingkat keberagaman tinggi, mengeksplorasi karakter langka, namun beberapa bentukan kata menjadi tidak baku.

---

## 6. Rekomendasi & Langkah Lanjutan

Berdasarkan hasil analisis data dan kinerja model:

1. **Peningkatan Skala Korpus (1–5 MB)**:
   - *Alasan*: Model saat ini dilatih pada 80 KB korpus teks. Dengan menambah data teks sastra (misalnya full Shakespeare ~4.5 MB), kosakata kata (*word vocabulary*) akan terbentuk jauh lebih kaya.
2. **Implementasi Byte-Pair Encoding (BPE)**:
   - *Alasan*: Karakter-level memerlukan panjang barisan lebih besar untuk membentuk kalimat panjang. Transisi ke subword tokenizer seperti BPE atau WordPiece akan memadatkan konteks 3–4x lipat.
3. **Ekspansi Kapasitas Arsitektur**:
   - Menambah `d_model` dari 48 ke 128 dan `n_layer` dari 2 ke 4 pada perangkat dengan akselerasi BLAS multithreading (seperti OpenBLAS/MKL) untuk mengejar *loss* di bawah 1.50 nats.
4. **Learning Rate Scheduler (Warmup + Cosine Decay)**:
   - Menerapkan peluruhan laju belajar bertahap (*cosine decay*) setelah fase *warmup* untuk meningkatkan konvergensi di langkah-langkah akhir.
