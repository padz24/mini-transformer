# Tugas: Rekomendasi Peta Jalan Menuju v0.9.0 (BitNet b1.58 Ternary Quantization, Medusa Multi-Head Speculative Decoding & Continuous In-Flight Batching)

Dengan tuntasnya evaluasi dan benchmark **v0.8.0** (Speculative Decoding, PagedAttention Virtual KV-Cache, DoRA Decomposition, ORPO Monolithic Alignment, SmoothQuant FP8 Emulation, serta Multi-Worker Server Backpressure), mini-transformer telah menembus batas efisiensi inferensi CPU dan adaptasi model parameter-efisien berpresisi tinggi murni NumPy. Rilis berikutnya (**v0.9.0**) direkomendasikan untuk mengeksplorasi batas ekstrem komputasi CPU murni tanpa operasi perkalian (*addition-only GEMM*) dan penjadwalan inferensi dinamis:

---

### Bagian 1: Inovasi Arsitektur & Kuantisasi Ekstrem

1. **BitNet b1.58 (Ternary 1.58-bit Weight Quantization)**
   - **Latar Belakang**: Meskipun INT4 dan FP8 sangat efisien, perkalian matriks (floating-point multiply-accumulate) pada CPU tetap mengonsumsi siklus clock yang signifikan.
   - **Implementasi**: Terapkan arsitektur BitNet b1.58 di mana setiap bobot dibatasi secara diskret pada himpunan ternary $\{-1, 0, +1\}$ menggunakan fungsi pembulatan dan scaling absmean:
     $$W_t = \text{round}\left( \text{clip}\left( \frac{W}{\gamma + \epsilon}, -1, 1 \right) \right) \quad \text{di mana } \gamma = \frac{1}{d_{in} d_{out}} \sum_{i, j} |W_{i, j}|$$
   - **Penyimpanan**: Kemas 4 bobot ternary ke dalam 1 byte (`uint8`), memangkas footprint memori bobot hingga **$>95\%$** dibandingkan FP32.
   - **Komputasi**: Konversi GEMM menjadi operasi penambahan (*addition-only accumulation*), menghilangkan operasi perkalian floating-point dan melipatgandakan kecepatan forward-pass di CPU.

2. **Per-Token Activation RMS-Quantization**
   - **Latar Belakang**: Aktivasi floating point membutuhkan normalisasi dinamis sebelum perkalian ternary.
   - **Implementasi**: Kuantisasi aktivasi ke INT8 terpusat per-token menggunakan RMS scaling dinamis $s_x = \frac{127}{\max(|X|) + \epsilon}$.

---

### Bagian 2: Generasi & Inferensi Multi-Token Lanjutan

1. **Tree-Based Speculative Decoding (Medusa Heads)**
   - **Latar Belakang**: Speculative decoding linear v0.8.0 dibatasi oleh probabilitas kompaun cabang tunggal $\prod_{i=1}^K \alpha_i$.
   - **Implementasi**: Tambahkan beberapa head linear tambahan (*Medusa heads*) di atas representasi lapisan terakhir model target yang secara paralel memprediksi token $t+1, t+2, t+3$. Susun kandidat ke dalam graf pohon (*tree mask*) dan verifikasi seluruh jalur spekulatif dalam satu kali forward pass menggunakan *custom attention tree mask*.
   - **Manfaat**: Meningkatkan faktor akselerasi decoding CPU dari 2.94x (v0.8.0) menjadi **4.0x – 5.5x**.

---

### Bagian 3: Production Serving & Penjadwalan Dinamis

1. **Continuous In-Flight Batching (Iteration-Level Scheduling)**
   - **Latar Belakang**: Micro-batching v0.7.0 dan MultiWorker v0.8.0 menyinkronkan request pada level batch statis. Klien yang meminta 10 token harus menunggu klien yang meminta 200 token selesai jika berada di batch yang sama.
   - **Implementasi**: Terapkan penjadwalan tingkat iterasi (*iteration-level continuous batching*) di mana request baru dapat bergabung ke batch yang sedang berjalan pada setiap langkah generasi token berikutnya, dan request yang sudah mencapai token `<|endoftext|>` langsung keluar dan melepaskan physical memory blocks seketika ke `BlockManager`.
   - **Manfaat**: Memangkas Time-to-First-Token (TTFT) multi-klien hingga **$>60\%$** dan menghilangkan latency tail pada beban server tak homogen.

2. **Dynamic Request Preemption & Swapping**
   - **Latar Belakang**: Ketika kapasitas physical memory blocks `PagedKVCache` penuh pada lonjakan trafik mendadak, server berisiko melempar `MemoryError`.
   - **Implementasi**: Sistem preemption cerdas yang dapat meng-evict dan me-swap blok KV dari sequence berprioritas rendah ke disk atau cold memory, dan me-restore sequence tersebut saat kapasitas blok kembali tersedia.
