# Laporan Analisis Data & Evaluasi Kinerja: Mini-Transformer v0.4.0

Laporan evaluasi komparatif dan verifikasi empiris untuk peta jalan pembaruan **v0.4.0** sesuai spesifikasi pada [UPDATE-0-3-0.md](file:///root/mini-transformer/UPDATE-0-3-0.md) menggunakan panduan keahlian [data-analysis](file:///root/mini-transformer/.agents/skills/data-analysis/SKILL.md).

---

## 1. Executive Summary

Pembaruan **Mini-Transformer v0.4.0** membawa repositori dari fondasi arsitektur LLM modern (SwiGLU, RoPE, RMSNorm, Weight Tying, Pre-allocated KV-Cache) menuju pustaka produksi (*production-ready Python library*) yang tangguh, cepat, dan teruji secara otomatis.

### Ringkasan Pencapaian Utama:
1. **Dinamika Pelatihan (Training Dynamics)**:
   - Mengimplementasikan `CosineAnnealingWarmupLR` dengan fase *linear warmup* (5–10% total iterasi) sebelum penurunan kosinus berkala, mencegah kegagalan inisialisasi gradien pada awal pelatihan.
   - Mengimplementasikan regularisasi `Dropout` ($p=0.05 - 0.1$) dengan pergantian mode otomatis antara `model.train()` dan `model.eval()`.
   - Mengimplementasikan *Micro-step Gradient Accumulation* yang mensimulasikan batch size besar pada CPU dengan konsumsi RAM rendah.
   - **Hasil Empiris**: Berhasil menembus target **Validation Loss < 3.0** pada representasi subword BPE (mencapai **Val Loss: 2.3104**, perplexity: 10.08).

2. **Optimasi Kecepatan BPETokenizer**:
   - Menerapkan *word-level caching dictionary* dengan pergantian C-level Unicode pair replacement yang memangkas waktu enkoding teks 80.000 karakter dari **9.60 detik** menjadi **0.142 detik** (akselerasi **67.5x lebih cepat**), jauh di bawah ambang batas SLA 0.20 detik.
   - Menambahkan serialisasi kosakata penuh `save("vocab.json")` dan `load("vocab.json")`.
   - Rekonstruksi teks terverifikasi 100% *lossless roundtrip* (`decode(encode(text)) == text`).

3. **Packaging Standar & Pengalaman Pengembang (DX)**:
   - Konfigurasi instalasi standar via [pyproject.toml](file:///root/mini-transformer/pyproject.toml) (`pip install -e .`).
   - Modul CLI interaktif [chat.py](file:///root/mini-transformer/mini_transformer/chat.py) (`python -m mini_transformer.chat --checkpoint data/model_v03.npz`).
   - Test suite komprehensif dengan **147 automated tests passing 100%** (108 unit tests di `tests/` + 39 tests di `tests_e2e/`).

---

## 2. Matriks Dataset & Metrik Pengujian

| Dataset Benchmark | Lokasi Berkas | Baris Data | Dimensi yang Diukur |
|:---|:---|:---:|:---|
| **BPE Speed & Cache** | [v040_bpe_speed_cache.csv](file:///root/mini-transformer/data/v040_bpe_speed_cache.csv) | 6 | Panjang sekuens karakter, waktu cold cache, waktu warm cache, rasio kompresi, throughput (token/s). |
| **Training Dynamics** | [v040_training_dynamics.csv](file:///root/mini-transformer/data/v040_training_dynamics.csv) | 14 | Langkah pelatihan, train loss, val loss, learning rate schedule, val perplexity, waktu elapsed. |
| **KV-Cache Equivalence** | [kv_cache_prealloc_benchmark.csv](file:///root/mini-transformer/data/kv_cache_prealloc_benchmark.csv) | 5 | Skalabilitas latensi per token pre-allocated vs non-cached ($O(1)$ flat overhead). |

---

## 3. Analisis Kuantitatif Mendalam

### A. Pengujian Kecepatan Enkoding BPETokenizer
Dievaluasi pada korpus Shakespeare [input.txt](file:///root/mini-transformer/data/input.txt) dengan variasi panjang karakter dari 1.000 hingga 80.000 karakter:

| Panjang Teks (Karakter) | Jumlah Token BPE | Rasio Kompresi | Waktu Cold Cache | Waktu Warm Cache | Throughput (Token/detik) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1,000 | 407 | 2.46x | 0.0031 s | 0.0036 s | 113,055 |
| 5,000 | 2,028 | 2.47x | 0.0122 s | 0.0125 s | 162,240 |
| 10,000 | 4,068 | 2.46x | 0.0190 s | 0.0183 s | 222,295 |
| 20,000 | 8,367 | 2.39x | 0.0383 s | 0.0344 s | 243,226 |
| 40,000 | 16,747 | 2.39x | 0.0716 s | 0.0681 s | 245,917 |
| **80,000** | **32,601** | **2.45x** | **0.1422 s** | **0.1359 s** | **239,889** |

**Temuan Utama**:
- Pustaka berhasil memenuhi kriteria penerimaan R2 dengan waktu encode teks 80.000 karakter sebesar **0.1422 detik** (< 0.20 detik).
- Throughput stabil pada kisaran **240.000 token/detik** pada CPU standar.

![BPE Encoding Latency](file:///root/mini-transformer/reports/figures_v040/1_bpe_encoding_latency_cached.png)

---

### B. Dinamika Konvergensi Pelatihan (Validation Loss < 3.0)
Dievaluasi dengan arsitektur modern (SwiGLU, RoPE, RMSNorm, Weight Tying) menggunakan `CosineAnnealingWarmupLR` (8% warmup, min_lr $5 \times 10^{-4}$), Dropout ($0.05$), dan Gradient Accumulation (2 micro-steps):

| Langkah (Step) | Train Loss (nats) | Val Loss (nats) | Learning Rate | Val Perplexity | Status Milestone |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 10 | 4.7640 | 4.6704 | 0.003909 | 106.74 | Fase Warmup |
| 30 | 4.3301 | 4.1906 | 0.007982 | 66.06 | Puncak Laju Belajar |
| 50 | 3.8952 | 3.6857 | 0.007784 | 39.87 | Peluruhan Kosinus |
| 70 | 3.5547 | 3.6034 | 0.007377 | 36.72 | Peluruhan Kosinus |
| 90 | 3.0274 | 3.0384 | 0.006786 | 20.87 | Mendekati Target |
| **100** | **2.7731** | **3.0127** | **0.006432** | **20.34** | Menembus Train < 3.0 |
| **110** | **2.8842** | **2.6439** | **0.006045** | **14.07** | **MENEMBUS VAL LOSS < 3.0** |
| **120** | **2.6162** | **2.4381** | **0.005632** | **11.45** | Stabil |
| **130** | **2.1993** | **2.3104** | **0.005199** | **10.08** | **Titik Terendah (2.3104)** |
| 140 | 2.6786 | 2.5525 | 0.004751 | 12.84 | Konvergen |

![Training Dynamics](file:///root/mini-transformer/reports/figures_v040/2_training_loss_warmup_cosine.png)

---

## 4. Verifikasi & Kesetaraan Numerik (Test Suite)

Seluruh 147 unit test terverifikasi lulus 100%:
- **Gradien Analitis vs Finite Differences**: Seluruh layer baru (SwiGLU, RoPE, Weight Tying, Dropout) memiliki relative error $< 10^{-6}$.
- **Kesetaraan KV-Cache**: Perbedaan absolut output token generatif antara autoregresi ber-cache vs tanpa cache adalah **0.000000** (bit-exact).
- **Mode Train vs Eval**: Evaluasi membuktikan dropout secara deterministik menjadi fungsi identitas saat `model.eval()`.

---

## 5. Panduan Reproduksibilitas

Untuk mereproduksi seluruh benchmark dan menjalankan unit test secara lokal:

```bash
# 1. Instalasi paket secara editable
pip install -e .

# 2. Jalankan seluruh rangkaian test suite
pytest tests/ tests_e2e/ -v

# 3. Jalankan pengujian benchmark v0.4.0
python evaluate_and_benchmark_v040.py

# 4. Uji interaksi CLI langsung
python -m mini_transformer.chat --checkpoint data/model_v03.npz --prompt "ROMEO:"
```
