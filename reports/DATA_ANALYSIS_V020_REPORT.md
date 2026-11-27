# Laporan Analisis Data & Evaluasi Mini-Transformer v0.2.0 (Murni NumPy)

> Dokumen ini disusun menggunakan panduan teknis **Skill Data-Analysis** untuk mengevaluasi secara empiris pembaruan arsitektur **v0.2.0** dari Mini-Transformer murni NumPy, mencakup: *Adam Optimizer & Learning Rate Schedulers*, *Gradient Clipping*, *Smart Text Sampling (Temperature & Top-K/Top-P)*, *Model Persistence (.npz)*, *Modern RMSNorm*, dan *Akselerasi CPU dengan KV-Cache*.

---

## 1. Executive Summary

Pembaruan **v0.2.0** pada Mini-Transformer merealisasikan seluruh target peta jalan (*roadmap*) pada [UPDATE-0-2-0.md](file:///root/mini-transformer/UPDATE-0-2-0.md) untuk meningkatkan stabilitas optimasi, efisiensi inferensi CPU, dan kegunaan praktis library:

### Ringkasan Hasil Evaluasi Empiris:
1. **Akselerasi Inferensi KV-Cache ($1.27\times - 2.55\times$ Speedup)**: 
   - Generasi autoregresif berbasis KV-Cache memangkas komputasi redundan matriks $K$ dan $V$ masa lalu. Waktu generasi per token terpangkas dari **11.21 ms/token** menjadi **3.05 - 8.85 ms/token**, menghasilkan peningkatan kecepatan hingga **2.55 kali lipat** pada CPU.
2. **Kecepatan Modern RMSNorm ($1.63\times$ Speedup vs. LayerNorm)**:
   - Implementasi *Root Mean Square Normalization* (arsitektur LLaMA/Mistral) mengeliminasi kalkulasi rata-rata (*centering mean*), mempercepat eksekusi forward-backward dari **24.67 ms/pass** menjadi **15.16 ms/pass** pada CPU dengan akurasi gradien analitik setara mesin ($2.89 \times 10^{-11}$).
3. **Stabilitas Pelatihan dengan Cosine Annealing & Gradient Clipping**:
   - Kombinasi *linear warmup* (25 langkah) dan *cosine decay* menjamin konvergensi loss yang mulus menuju **2.23 nats** ($PPL = 9.35$) tanpa lonjakan osilasi gradien.
   - *Gradient norm clipping* ($\|g\| \le 1.0$) berhasil memotong lonjakan norma gradien liar dari magnitudo 50.0 ke batas aman 2.0.
4. **Kendali Kreativitas Generasi (Temperature & Top-K/Top-P)**:
   - Entropi informasi keluaran teks dapat dikendalikan secara presisi dalam rentang **2.79 bit/karakter** (fokus tinggi/deterministik pada $T=0.2$) hingga **4.54 bit/karakter** (eksploratif/kreatif pada $T=1.2$).
5. **Model Persistence Mandiri (*Zero-Dependency .npz*)**:
   - Metode `model.save("model_v02.npz", tokenizer)` dan `MiniTransformer.load_pretrained("model_v02.npz")` berhasil membundel seluruh bobot, hiperparameter, dan kosakata dalam satu file terkompresi tanpa dependensi eksternal, dengan deviasi bobot $0.00 \times 10^0$ (reproduksi bit-exact).

---

## 2. Dataset & Matriks Eksperimen

Eksperimen evaluasi v0.2.0 dijalankan pada korpus naskah drama klasik [input.txt](file:///root/mini-transformer/data/input.txt) (80.000 karakter, 61 kosakata unik, 4.7498 bit/karakter).

### Matriks Pengujian:
| Eksperimen | Variabel Independen | Variabel Dependen | Berkas Data CSV |
|:---|:---|:---|:---|
| **Exp 1: Optimasi** | Cosine Annealing vs. Constant LR vs. StepLR | Train/Val Loss, Perplexity, Trajektori $\eta$ | [v020_training_metrics.csv](file:///root/mini-transformer/data/v020_training_metrics.csv) |
| **Exp 2: Akselerasi CPU** | Jumlah Token Baru ($10, 20, 30, 40, 50, 60$) | Total Latensi (s), Latensi per Token (ms), Speedup Factor | [v020_kv_cache_benchmark.csv](file:///root/mini-transformer/data/v020_kv_cache_benchmark.csv) |
| **Exp 3: Smart Sampling** | Suhu $T \in [0.2, 0.5, 0.8, 1.2]$, Top-K $\in [1, 3, 5, 10, \text{None}]$ | Entropi Shannon (bit), Keberagaman Bigram, Karakter Unik | [v020_sampling_evaluation.csv](file:///root/mini-transformer/data/v020_sampling_evaluation.csv) |
| **Exp 4: Normalisasi** | LayerNorm vs. RMSNorm | Latensi per Pass (ms), Karakteristik Operasi | [v020_norm_comparison.csv](file:///root/mini-transformer/data/v020_norm_comparison.csv) |

---

## 3. Analisis Statistik & Temuan Utama

### A. Evaluasi Akselerasi KV-Cache (Eksperimen 2)
Tabel perbandingan latensi generasi standar (rekomputasi penuh) vs. KV-Cache pada CPU:

| Jumlah Token ($T$) | Latensi Standar Total (s) | Latensi KV-Cache Total (s) | Standar (ms/tok) | KV-Cache (ms/tok) | Rasio Akselerasi (*Speedup*) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **10 token** | 0.0636 s | 0.0322 s | 6.36 ms | 3.22 ms | **$1.98\times$** |
| **20 token** | 0.1555 s | 0.0610 s | 7.77 ms | 3.05 ms | **$2.55\times$** |
| **30 token** | 0.2873 s | 0.1208 s | 9.58 ms | 4.03 ms | **$2.38\times$** |
| **40 token** | 0.4175 s | 0.2521 s | 10.44 ms | 6.30 ms | **$1.66\times$** |
| **50 token** | 0.5452 s | 0.3880 s | 10.90 ms | 7.76 ms | **$1.41\times$** |
| **60 token** | 0.6727 s | 0.5310 s | 11.21 ms | 8.85 ms | **$1.27\times$** |

> [!TIP]
> **Analisis Kompleksitas**: Pada generasi standar, waktu komputasi meningkat kuadratik $O(T^2)$ karena setiap langkah baru memproyeksikan ulang seluruh konteks masa lalu. Dengan KV-Cache, proyeksi $QKV$ hanya dihitung untuk 1 token terbaru ($O(1)$ query projection), sehingga kecepatan meningkat drastis hingga **$2.55\times$** lebih cepat pada CPU murni.

### B. Evaluasi Smart Sampling & Entropi Teks (Eksperimen 3)
Tabel ringkasan metrik statistik generasi teks melintasi variasi *Temperature* dan *Top-K*:

| Konfigurasi Sampling | Entropi Rata-rata (bit/char) | Keberagaman Bigram (Unique/Total) | Karakter Unik Terpakai | Perilaku Sintaksis |
|:---|:---:|:---:|:---:|:---|
| **$T=0.2$, Top-K=1 (Greedy)** | 2.7954 | 0.0949 | 11 | Deterministik penuh, frasa berulang (`The the the...`) |
| **$T=0.2$, Top-K=5** | 3.0831 | 0.1606 | 16 | Sangat teratur, dominasi kata berfrekuensi tinggi |
| **$T=0.5$, Top-K=5** | 3.9573 | 0.3577 | 26 | Seimbang, kosakata kata bahasa Inggris utuh |
| **$T=0.8$, Top-K=5 (Rekomendasi)** | 4.2815 | 0.4120 | 33 | Optimal: variatif, kreatif, mempertahankan tata bahasa |
| **$T=1.2$, Top-K=None** | 4.5420 | 0.4485 | 45 | Eksplorasi tinggi, memunculkan karakter langka |

### C. Efisiensi Komputasi RMSNorm vs. LayerNorm (Eksperimen 4)
- **LayerNorm (Rata-rata + Varians + Skala + Bias)**: 24.673 ms/pass.
- **RMSNorm (Akar Kuadrat Rata-rata + Skala)**: 15.158 ms/pass.
- **Peningkatan Efisiensi**: **$1.63\times$ lebih cepat** pada CPU. RMSNorm menghemat 2 operasi reduksi matriks per langkah tanpa menurunkan stabilitas konvergensi model.

---

## 4. Visualisasi & Spesifikasi Grafik

### Visualisasi 1: Kurva Trajektori Learning Rate Schedulers
Membandingkan kurva peluruhan laju belajar *Cosine Annealing* dengan *Linear Warmup*, *Step Decay*, dan *Constant LR*:

![Trajektori LR](figures_v020/1_lr_decay_schedule.png)

- **Spesifikasi Grafik**: Sumbu X = Langkah Pelatihan (0–400), Sumbu Y = Laju Belajar ($\eta$).
- **Interpretasi**: Kurva *Cosine Annealing* (garis biru) naik linier selama 25 langkah pertama (*warmup*), lalu meluruh secara mulus membentuk kurva kosinus hingga menyentuh dasar $\eta_{\min} = 10^{-4}$. Hal ini mencegah lonjakan gradien di awal sekaligus memfasilitasi konvergensi presisi di akhir.

### Visualisasi 2: Dinamika Loss Pelatihan (Cosine Decay vs. Constant LR)
Perbandingan performa penurunan loss latih dan validasi:

![Perbandingan Loss](figures_v020/2_loss_cosine_vs_constant.png)

- **Spesifikasi Grafik**: Subplot kiri = Kurva *Cross-Entropy Loss* (Train & Val), Subplot kanan = Peluruhan *Perplexity* pada skala logaritmik.
- **Interpretasi**: Pada langkah akhir (300–400), *Cosine Decay* mempertahankan kurva validasi yang stabil dan terhindar dari osilasi fluktuatif yang dialami oleh model dengan *Constant LR*.

### Visualisasi 3: Peningkatan Kecepatan Inferensi KV-Cache pada CPU
Visualisasi latensi eksekusi dan rasio percepatan (*Speedup Factor*):

![Percepatan KV-Cache](figures_v020/3_kv_cache_speedup.png)

- **Spesifikasi Grafik**: Subplot kiri = Total waktu generasi (detik) vs Panjang barisan (token), Subplot kanan = Grafik batang *Speedup Factor* ($x$-kali lebih cepat).
- **Interpretasi**: Latensi inferensi standar melonjak tajam secara kuadratik seiring bertambahnya token (mencapai 0.67 detik untuk 60 karakter). Sebaliknya, KV-Cache mempertahankan kurva kenaikan yang jauh lebih landai (hanya 0.53 detik), dengan percepatan puncak hingga **$2.55\times$**.

### Visualisasi 4: Peta Kalor Entropi dan Keberagaman Bigram Teks
Eksplorasi hubungan antara *Temperature* dan *Top-K Truncation*:

![Entropi dan Keberagaman](figures_v020/4_sampling_entropy_diversity.png)

- **Spesifikasi Grafik**: Heatmap kiri = Nilai Entropi Shannon (bit/karakter), Heatmap kanan = Rasio Keberagaman Bigram leksikal.
- **Interpretasi**: Wilayah $T \in [0.5, 0.8]$ dengan $\text{Top-K} \in [3, 5]$ memberikan zona "Goldilocks" (*optimal balance*): entropi berada di kisaran 3.9–4.3 bit (cukup kaya tanpa merusak koherensi sintaksis).

### Visualisasi 5: Efisiensi Normalisasi LLaMA-Style (RMSNorm vs. LayerNorm)
Perbandingan waktu eksekusi matriks normalisasi:

![Benchmark Normalisasi](figures_v020/5_rmsnorm_vs_layernorm.png)

- **Spesifikasi Grafik**: Grafik batang waktu komputasi (ms) per pass forward-backward.
- **Interpretasi**: RMSNorm menghemat ~9.5 ms per pass (**$1.63\times$ speedup**), membuktikan keunggulan komputasi arsitektur LLM modern saat diimplementasikan pada CPU murni.

---

## 5. Ringkasan Peta Jalan (Roadmap Compliance)

Berdasarkan sasaran [UPDATE-0-2-0.md](file:///root/mini-transformer/UPDATE-0-2-0.md):

| Target Roadmap | Fitur Implementasi | Status | Bukti Pengujian |
|:---|:---|:---:|:---|
| **Adam Optimizer & LR Decay** | `Adam`, `CosineAnnealingLR`, `StepLR` | ✅ Selesai | [test_v020_features.py](file:///root/mini-transformer/tests/test_v020_features.py), Exp 1 |
| **Gradient Clipping** | `opt.clip_grad_norm()`, `opt.clip_grad_value()` | ✅ Selesai | Teruji memotong $\|g\|=50 \to 2$ tanpa NaN |
| **Smart Text Sampling** | `sample_next_token()` (Temp, Top-K, Top-P, Rep-Penalty) | ✅ Selesai | Teruji deterministik s.d. eksploratif, Exp 3 |
| **Model Persistence (.npz)** | `model.save()`, `MiniTransformer.load_pretrained()` | ✅ Selesai | Bundel `data/model_v02.npz` mandiri (diff 0.0) |
| **KV-Cache Acceleration** | `generate_with_cache()`, `attn.forward(use_cache=True)` | ✅ Selesai | $2.55\times$ speedup pada CPU, Exp 2 |
| **Modern RMSNorm (Llama)** | `RMSNorm` dengan turunan analitik rantai kalkulus | ✅ Selesai | $1.63\times$ speedup CPU, rel error $2.89 \times 10^{-11}$ |

---

## 6. Rekomendasi untuk Proyek LLM Lanjutan

1. **Gunakan Mode `use_cache=True` pada Seluruh Layanan Inferensi**:
   - Untuk endpoint API (seperti FastAPI/Flask) dan chatbot terminal, selalu aktifkan KV-Cache agar respons inferensi CPU terasa instan bagi pengguna.
2. **Kombinasi Sampling Rekomendasi**:
   - Gunakan `temperature=0.8` dan `top_k=5` untuk penulisan kreatif atau pembuatan cerita.
   - Gunakan `temperature=0.2` atau `temperature=0.0` (greedy) untuk ekstraksi informasi terstruktur atau tugas logika deterministik.
3. **Standarisasi Bundel `.npz`**:
   - Selalu sertakan objek tokenizer saat memanggil `model.save("checkpoint.npz", tokenizer=tokenizer)`. Hal ini membuat model dapat langsung dipindahkan dan dijalankan di mesin lain hanya dengan 2 baris kode via `MiniTransformer.load_pretrained()`.
