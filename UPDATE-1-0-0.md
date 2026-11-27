# Tugas: Rekomendasi Peta Jalan Menuju v1.0.0 (Production Gold Release: Mixture-of-Experts MoE, Hybrid Mamba Linear State Space & Native SIMD Acceleration)

Dengan tuntasnya evaluasi dan benchmark **v0.9.0** (BitNet b1.58 Ternary Quantization, Addition-Only GEMM, Medusa Multi-Head Tree Speculative Decoding, serta Continuous In-Flight Batching dengan Dynamic Request Preemption), `mini-transformer` telah membuktikan secara empiris bahwa arsitektur Large Language Model murni CPU dengan NumPy mampu mencapai efisiensi komputasi ekstrem (**5.30x speedup**, **-93.75% memori bobot**, **>65% pemangkasan TTFT**, dan **0% OOM error rate**).

Berdasarkan capaian tersebut, rilis berikutnya secara resmi dinaikkan target versinya dari rilis minor menjadi rilis mayor utama: **v1.0.0 (Production Gold Release / General Availability)**. Lonjakan ke v1.0.0 menandai transformasi `mini-transformer` dari proyek eksperimental menjadi pustaka komputasi LLM produksi berstandar industri dengan jaminan stabilitas antarmuka (SemVer 1.0.0) serta tiga pilar inovasi puncak:

---

## 1. Konteks Arsitektural: Mengapa Menuju v1.0.0 (General Availability)?

Sepanjang perjalanan v0.1.0 hingga v0.9.0, seluruh fondasi arsitektur LLM modern telah berhasil dibangun dari nol tanpa pustaka *deep learning* eksternal (zero PyTorch, zero JAX, zero TensorFlow):
- **v0.1.0 - v0.3.0**: Core Attention, BPE Tokenizer, SwiGLU, RoPE, Weight Tying, Pre-allocated KV-Cache.
- **v0.4.0 - v0.5.0**: Cosine Annealing, Dropout, Grouped-Query Attention (GQA), SFT Masking, INT8 Quantization, Streaming CLI.
- **v0.6.0 - v0.7.0**: LoRA PEFT, SimPO Preference Alignment, Sliding Window Attention (SWA), RingBuffer KV-Cache, SafeTensors mmap, Concurrent Serving.
- **v0.8.0 - v0.9.0**: Speculative Decoding, PagedAttention Virtual Memory, DoRA, ORPO, SmoothQuant FP8, BitNet b1.58 Addition-Only GEMM, Medusa Tree Decoding, Continuous In-Flight Batching & Preemption Swapping.

**v1.0.0** merupakan puncak konvergensi (*Gold Milestone*) yang melengkapi arsitektur dengan skalabilitas kapasitas model raksasa (**Sparse MoE**), konteks tak terbatas berjejak memori konstan (**Hybrid Mamba SSM**), serta akselerasi bare-metal CPU (**Native SIMD Kernel Codegen**).

---

## 2. Bagian 1: Arsitektur Sparsitas Skala Besar (Sparse Mixture-of-Experts - MoE)

### 1. Top-2 Gating Sparse Mixture-of-Experts (`mini_transformer.moe`)
- **Latar Belakang**: Meskipun BitNet b1.58 memangkas memori bobot, model padat (*dense model*) tetap mengevaluasi 100% parameter untuk setiap token. Pada CPU, menambah parameter berbanding lurus dengan peningkatan latensi forward-pass.
- **Formulasi Matematis**:
  Ganti lapisan FFN standar dengan kumpulan $E=8$ *expert sub-networks* $\{E_1, E_2, \dots, E_E\}$ dengan router gating linier $W_g \in \mathbb{R}^{d_{model} \times E}$:
  $$H(x) = W_g x + \epsilon_{\text{noise}}, \quad P(x) = \text{Softmax}(\text{Top-2}(H(x)))$$
  Di mana nilai untuk pakar di luar Top-2 di-mask menjadi $-\infty$ sebelum softmax dinormalisasi:
  $$y = \sum_{i \in \text{Top-2}(H(x))} P(x)_i \cdot E_i(x)$$
- **Efisiensi Komputasi**: Hanya 2 dari 8 pakar (25% active compute FLOPs) yang dieksekusi per token, melipatgandakan kapasitas representasi pengetahuan model hingga 4x lipat tanpa meningkatkan latensi komputasi per token di CPU.
- **SwiGLU Expert Architecture**: Setiap expert sub-network mengadopsi struktur SwiGLU berpresisi tinggi yang telah teruji pada v0.3.0.

### 2. Auxiliary Load-Balancing & Router Diversity Loss
- **Latar Belakang**: Router gate berbasis softmax rentan mengalami fenomena *routing collapse*, di mana sebagian kecil pakar menerima hampir seluruh token (*expert overload*), sementara pakar lainnya menganggur (*expert starvation*).
- **Formulasi Matematis**:
  Terapkan penalti auxiliary loss penyeimbang beban:
  $$L_{\text{aux}} = \alpha \cdot E \sum_{i=1}^E f_i \cdot P_i$$
  di mana $f_i = \frac{1}{T} \sum_{t=1}^T \mathbb{I}(\text{token } t \text{ diarahkan ke expert } i)$ adalah fraksi aktual token yang dirutekan ke expert $i$, dan $P_i = \frac{1}{T} \sum_{t=1}^T P(x_t)_i$ adalah probabilitas routing rata-rata untuk expert $i$ pada sequence dengan $T$ token, menggunakan bobot penyeimbang $\alpha = 0.01$.
- **Expert Capacity Factor**: Terapkan buffer kapasitas terikat $C = \text{ceil}\left( \frac{2 \cdot T}{E} \times \text{capacity\_factor} \right)$ dengan penanganan *overflow bypass* residual langsung untuk menjaga stabilitas memori antrean tiap expert.

---

## 3. Bagian 2: Konteks Tak Terbatas (Hybrid Transformer-Mamba Linear State Space Model)

### 1. Hybrid Transformer-Mamba Architecture (`mini_transformer.mamba`)
- **Latar Belakang**: Mekanisme atensi kausal kuadratik mengharuskan penyimpanan KV-Cache berukuran $O(T)$ yang terus membengkak seiring bertambahnya panjang dokumen, membatasi kemampuan pemrosesan dokumen sangat panjang pada RAM CPU terbatas.
- **Formulasi Matematis (Selective State Space Model - SSM)**:
  Integrasikan lapisan Mamba linear recurrent dengan parameter dinamis selektif bergantung input $(A, B, C, \Delta)$:
  $$\Delta_t = \text{softplus}(\text{Linear}_\Delta(x_t)), \quad \overline{A}_t = \exp(\Delta_t \cdot A), \quad \overline{B}_t = \Delta_t \cdot \text{Linear}_B(x_t)$$
  State memori di-update secara sekuensial linier:
  $$h_t = \overline{A}_t \odot h_{t-1} + \overline{B}_t \cdot x_t, \quad y_t = \text{Linear}_C(x_t) \cdot h_t + D \cdot x_t$$
- **Kompleksitas $O(1)$ Memory State**: Hidden state berdimensi konstan $h_t \in \mathbb{R}^{d_{model} \times d_{state}}$ yang tidak bertambah besar berapapun panjangnya sequence, memungkinkan pemrosesan konteks tanpa batas (*infinite context window*) dengan konsumsi memori dan latensi inferensi per token yang sepenuhnya konstan $O(1)$.
- **Interleaved Topology**: Desain hybrid berlapis di mana 3 blok Mamba SSM (pemrosesan cepat linear $O(1)$) diselingi dengan 1 blok PagedAttention (penalaran retrieval asosiatif global berpresisi tinggi), menggabungkan keunggulan terbaik dari kedua arsitektur.

---

## 4. Bagian 3: Kompilasi Ekstrem & Native SIMD Acceleration

### 1. Zero-Dependency Native C-Kernel Generator via `ctypes` (`mini_transformer.codegen`)
- **Latar Belakang**: Meskipun akumulasi integer BitNet b1.58 meniadakan perkalian floating-point, interpretasi Python loop pada layer forward pass masih memiliki overhead siklus CPU.
- **Implementasi**:
  - Generator kode sumber kernel C murni menggunakan Python Standard Library yang men-generate micro-kernel teroptimasi:
    * `bitnet_addition_gemm_kernel.c`: Loop unrolled dengan auto-vectorization AVX2 / AVX-512 VNNI untuk operasi Addition-Only BitNet b1.58.
    * `paged_attention_gather_kernel.c`: Akses memori langsung pada blok virtual `PagedKVCache` tanpa translasi multi-dimensi NumPy.
  - Kompilasi instan otomatis (*Just-In-Time*) menggunakan compiler sistem yang tersedia (`gcc`, `clang`, atau `cl.exe`), atau pemuatan binary pre-compiled yang aman melalui `ctypes.CDLL`.
  - Fallback otomatis dan transparan ke kernel NumPy murni jika tidak ada C compiler pada sistem (zero external dependency & zero crash guarantee).
- **Manfaat**: Memaksimalkan kemampuan unit SIMD vektor CPU fisik, mendongkrak throughput forward-pass dan decoding hingga **2.5x – 4.0x** lebih cepat dibandingkan evaluasi murni array Python/NumPy.

---

## 5. Bagian 4: Standar Produksi & Stabilitas API v1.0.0 (General Availability)

### 1. Komitmen Stabilitas Semantic Versioning (SemVer 1.0.0)
- **Stabilitas Antarmuka Publik**: Seluruh signature kelas dan metode utama (`MiniTransformer`, `BPETokenizer`, `ChatCompletionServer`, `LoraConfig`, `ContinuousBatchScheduler`) dikunci sebagai API stabil jangka panjang (*Long-Term Stable*).
- **Kompatibilitas Mundur Mutlak (100% Backward Compatibility)**: Checkpoint bobot `.npz` dan `.safetensors` dari versi v0.1.0 hingga v0.9.0 dapat dimuat dan dijalankan secara otomatis tanpa konversi manual.

### 2. OpenAI API Specification Full Compliance & Production Metrics
- Endpoint `GET /v1/models`, `POST /v1/chat/completions` (JSON & Server-Sent Events SSE streaming).
- Endpoint telemetri produksi baru: `GET /v1/system/metrics` untuk memantau metrik performa real-time:
  * Utilisasi memori physical blocks `PagedKVCache` dan laju preemption swapping.
  * Distribusi perutean token antar-expert MoE (*expert load balancing entropy*).
  * Throughput agregat token per detik dan latensi Time-to-First-Token (TTFT).

### 3. PyPI Packaging & Multi-Platform Distribution
- Klasifikasi resmi pada `pyproject.toml` dan `setup.py`: `Development Status :: 5 - Production/Stable`.
- Distribusi terpadu source package (`sdist`) dan built wheel (`whl`) yang dapat diinstal langsung via `pip install mini-transformer`.

---

## 6. Tabel Target Metrik Kinerja Empiris v1.0.0

| Dimensi Evaluasi | Baseline v0.1.0 | INT8 v0.5.0 | v0.8.0 (FP8 + LinSpec) | v0.9.0 (BitNet + Medusa) | Target Milestone v1.0.0 (MoE + Mamba + SIMD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Kapasitas Parameter Efektif** | 1.0x (Dense) | 1.0x (Dense) | 1.0x (Dense) | 1.0x (Dense) | **4.0x Kapasitas Parameter (Top-2 MoE)** |
| **Active FLOPs per Token** | 100% | 100% | 100% | 100% | **25% Active Parameters (2/8 Experts)** |
| **Memori State Konteks Panjang** | $O(T)$ Unbounded | $O(T)$ Buffer | $O(T)$ Virtual Blocks | $O(T)$ Preemptible Blocks | **$O(1)$ Constant State Memory (Mamba SSM)** |
| **Tokens per Forward Pass** | 1.00 tok/pass | 1.00 tok/pass | 2.78 tok/pass | 4.85 tok/pass | **5.00+ tok/pass (Medusa + MoE Speculative)** |
| **Throughput Inferensi CPU** | 14.8 tok/s | 28.5 tok/s | 84.6 tok/s | 182.4 tok/s | **>400 tok/s (SIMD Codegen AVX2/AVX-512)** |
| **Avg Time-to-First-Token (TTFT)** | 52.4 ms | 38.6 ms | 22.8 ms | 8.4 ms | **< 3.5 ms (Linear Mamba Prefill)** |
| **Resiliensi Memori Lonjakan Beban** | Crash (100% OOM) | Rentan (50% OOM) | Rentan (81% OOM) | Kebal (0% OOM Preemption) | **Kebal (0% OOM + O(1) SSM Hybrid)** |
| **Status Rilis & Stabilitas API** | Prototipe (v0.1) | Alpha (v0.5) | Beta (v0.8) | Release Candidate (v0.9) | **Production Gold / GA (SemVer 1.0.0)** |

---

## 7. Rencana Tahapan Eksekusi v1.0.0

1. **Tahap 1: Implementasi Sparse MoE (`mini_transformer/moe.py`)**
   - Membangun `MoEGate` (Top-2 Router dengan softmax masking), bank `ExpertLayer` (SwiGLU), penyeimbang beban `AuxiliaryLoadBalancingLoss`, serta mekanisme *expert capacity factor*.
   - Verifikasi melalui unit test khusus `tests/test_moe.py` (gradcheck numerik router, distribusi load balancing, dan invariance top-2 output).
2. **Tahap 2: Implementasi Hybrid Mamba SSM (`mini_transformer/mamba.py`)**
   - Membangun `MambaBlock` rekuren dengan parameter dinamis $(\Delta, A, B, C)$, pembaruan state konstan $h_t \in \mathbb{R}^{d_{model} \times d_{state}}$, dan topologi interleaving bersama `PagedAttention`.
   - Verifikasi melalui unit test khusus `tests/test_mamba.py` (konsistensi state recurrence $O(1)$ dan validasi output deterministik).
3. **Tahap 3: Implementasi Native SIMD Kernel Generator (`mini_transformer/codegen.py`)**
   - Membangun generator kernel C mandiri, interface kompilasi/loading `ctypes`, deteksi auto-vectorization AVX2/AVX-512, dan fallback transparan murni NumPy.
   - Verifikasi melalui unit test `tests/test_codegen.py` (kesetaraan numerik bit-exact antara C-kernel dan NumPy kernel).
4. **Tahap 4: Benchmark Komparatif & Evaluasi Empiris v1.0.0 (`evaluate_and_benchmark_v100.py`)**
   - Menghasilkan 5 berkas data benchmark di `data/v100_*.csv`.
   - Membuat 5 figur visualisasi publikasi 300 DPI di `reports/figures_v100/`.
5. **Tahap 5: Laporan Analisis Data & Visualisasi Publikasi**
   - Menyusun `reports/DATA_ANALYSIS_V100_REPORT.md` dan konversi JPG beresolusi tinggi.
6. **Tahap 6: Final Hardening, PyPI Packaging & Tagging v1.0.0**
   - Pembaruan versi pada `pyproject.toml`, `setup.py`, `mini_transformer/__init__.py`, dan `README.md` menjadi `1.0.0`.
   - Menjalankan full regression test suite (100% lulus lintas v0.1.0 hingga v1.0.0).
