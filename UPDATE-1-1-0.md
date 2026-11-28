# Tugas: Peta Jalan Menuju v1.1.0 (DeepSeek Architecture, Multi-Head Latent Attention MLA, Tiled FlashAttention-2 & DeepSeek-R1 CoT Reasoning Engine)

Dengan tercapainya rilis emas **v1.0.0** (Production Gold Release) yang mencakup Sparse Mixture-of-Experts (MoE), Hybrid Mamba Linear State Space Model (SSM), Native SIMD C-Kernel Generator, BitNet b1.58 Ternary Quantization, dan Continuous In-Flight Batching, `mini-transformer` telah membuktikan bahwa arsitektur LLM modern berkinerja tinggi dapat dibangun 100% dari nol (*from scratch*) murni menggunakan operasi matriks **NumPy** tanpa library deep learning eksternal.

Rilis **v1.1.0** menandai lompatan berikutnya dengan mengadopsi pilar arsitektur frontier paling mutakhir di dunia saat ini: **Multi-Head Latent Attention (MLA)** ala DeepSeek-V2/V3, **Tiled FlashAttention-2 CPU Emulation** berbasis Online Softmax, **DeepSeek-R1 Style Chain-of-Thought (CoT) Reasoning Engine** dengan Process Reward Model (PRM), serta **Interoperabilitas Penuh GGUF v3**.

---

## 1. Konteks Arsitektural: Mengapa Menuju v1.1.0?

Sepanjang perjalanan v0.1.0 hingga v1.0.0:
- **v0.1.0 - v0.3.0**: Core Attention, BPE Tokenizer, SwiGLU, RoPE, Weight Tying, Pre-allocated KV-Cache.
- **v0.4.0 - v0.5.0**: Cosine Annealing, Dropout, Grouped-Query Attention (GQA), SFT Masking, INT8 Quantization, Streaming CLI.
- **v0.6.0 - v0.7.0**: LoRA PEFT, SimPO Preference Alignment, Sliding Window Attention (SWA), RingBuffer KV-Cache, SafeTensors mmap, Concurrent Serving.
- **v0.8.0 - v0.9.0**: Speculative Decoding, PagedAttention Virtual Memory, DoRA, ORPO, SmoothQuant FP8, BitNet b1.58 Addition-Only GEMM, Medusa Tree Decoding, Continuous In-Flight Batching & Preemption Swapping.
- **v1.0.0**: Sparse MoE (8 SwiGLU Experts, Top-2 Gating), Hybrid Mamba Linear SSM ($O(1)$ constant memory), Native SIMD C-Kernel Generator (AVX2/AVX-512), Production System Telemetry.

**v1.1.0** menargetkan 4 tantangan krusial berikutnya:
1. **Bottleneck Memori KV-Cache**: Meskipun GQA menghemat 50% RAM cache, pada sequence panjang memori KV tetap menjadi pembatas konkurensi serving. **Multi-Head Latent Attention (MLA)** memecahkan rekor ini dengan kompresi laten berdimensi rendah hingga **93.3%**.
2. **Lonjakan Alokasi Memori Atensi $O(T^2)$**: Standar atensi kausal mengevaluasi matriks $T \times T$ penuh di RAM. **Tiled FlashAttention-2** mengeliminasi alokasi kuadratik dengan online softmax tiling berkebutuhan RAM konstan $O(1)$.
3. **Keterbatasan Penalaran Sekuensial Autoregresif**: LLM standar menghasilkan token tanpa verifikasi logika bertahap. **DeepSeek-R1 CoT Reasoning Engine** menghadirkan penalaran multi-cabang dengan Process Reward Model (PRM) dan Tree-of-Thought (ToT) search.
4. **Ekosistem Interoperabilitas GGUF**: Memastikan model dapat diekspor langsung ke format biner GGUF v3 untuk dijalankan secara luas di `llama.cpp` dan Ollama.

---

## 2. Bagian 1: Multi-Head Latent Attention (MLA - `mini_transformer.mla`)

### 1. Formulasi Matematis Kompresi Laten KV
Gantikan proyeksi Key dan Value standar dengan dekomposisi kompresi proyeksi rendah (*low-rank projection*):
- Proyeksi kompresi laten KV:
  $$c_t^{KV} = x_t W_{DKV}, \quad W_{DKV} \in \mathbb{R}^{d_{model} \times d_c}$$
  di mana $d_c \ll d_{model}$ (misal $d_c = d_{model} / 4$ atau $d_{model} / 8$).
- Dekompresi Key (bagian tanpa rotasi) dan Value:
  $$K_{t, i}^C = c_t^{KV} W_{UK, i}, \quad V_{t, i} = c_t^{KV} W_{UV, i}$$
  di mana $W_{UK} \in \mathbb{R}^{d_c \times (n_h \cdot d_h)}$ dan $W_{UV} \in \mathbb{R}^{d_c \times (n_h \cdot d_h)}$.

### 2. Decoupled Rotary Position Embedding (RoPE)
Untuk menjaga invarian posisi tanpa membatalkan efisiensi kompresi laten, Query dan Key dibagi menjadi dua sub-vektor:
- Kompresi Query:
  $$c_t^Q = x_t W_{DQ}, \quad Q_{t, i}^C = c_t^Q W_{UQ, i}$$
- Vektor Posisi RoPE (terpisah dari representasi konten):
  $$k_t^R = \text{RoPE}(x_t W_{KR}), \quad q_{t, i}^R = \text{RoPE}(c_t^Q W_{QR, i})$$
  di mana $W_{KR} \in \mathbb{R}^{d_{model} \times d_r}$ dan $W_{QR} \in \mathbb{R}^{d_{cq} \times (n_h \cdot d_r)}$ dengan $d_r \ll d_h$.
- Penggabungan (*Concatenation*):
  $$Q_{t, i} = [Q_{t, i}^C; q_{t, i}^R], \quad K_{t, i} = [K_{t, i}^C; k_t^R]$$
- Skor Atensi & Luaran:
  $$A_{i} = \text{Softmax}\left( \frac{Q_{t, i} K_{t, i}^T}{\sqrt{d_h + d_r}} + M \right), \quad O_i = A_i V_i, \quad Y = [O_1, \dots, O_{n_h}] W_O$$

### 3. Latent KV-Cache Acceleration
Selama inferensi autoregresif generasi token per token, model **HANYA** menyimpan:
$$\text{Cache}_t = \{ c_t^{KV} \in \mathbb{R}^{d_c}, \; k_t^R \in \mathbb{R}^{d_r} \}$$
Bukan menyimpan $n_h \cdot d_h$ untuk $K$ dan $V$.
- **Rasio Kompresi Memori**:
  $$\text{Rasio} = \frac{d_c + d_r}{2 \cdot n_h \cdot d_h} \approx \frac{1}{15} \approx 6.7\% \implies \mathbf{93.3\% \text{ Penghematan RAM}}$$

---

## 3. Bagian 2: Tiled FlashAttention-2 CPU Emulation (`mini_transformer.flash_attention`)

### 1. Online Softmax Tiling Tanpa Materialisasi Matriks $T \times T$
Atensi standar menghitung $S = Q K^T \in \mathbb{R}^{T \times T}$, yang meledak pada $T > 4096$. FlashAttention-2 membagi komputasi menjadi blok-blok baris $B_r$ dan kolom $B_c$:
- Untuk setiap blok baris Query $Q_i \in \mathbb{R}^{B_r \times d}$ dan blok kolom Key/Value $K_j, V_j \in \mathbb{R}^{B_c \times d}$:
  1. Hitung sub-matriks skor lokal:
     $$S_{ij} = \frac{Q_i K_j^T}{\sqrt{d}} + M_{ij}$$
  2. Perbarui nilai maksimum per baris secara online:
     $$\tilde{m}_{ij} = \max_k(S_{ij}), \quad m_i^{new} = \max(m_i, \tilde{m}_{ij})$$
  3. Hitung bobot eksponensial teregulasi:
     $$\alpha = \exp(m_i - m_i^{new}), \quad P_{ij} = \exp(S_{ij} - m_i^{new})$$
  4. Perbarui penyebut normalisasi $l_i$ dan akumulator output $O_i$:
     $$l_i^{new} = \alpha \cdot l_i + \sum_k P_{ij, k}$$
     $$O_i^{new} = \alpha \cdot O_i + P_{ij} V_j$$
  5. Setelah seluruh blok kolom $j$ selesai:
     $$O_i = \text{diag}(l_i)^{-1} O_i^{final}$$
- **Keuntungan**: Kebutuhan memori konstan $O(B_r \cdot B_c) \approx O(1)$ invarian terhadap panjang sequence total $T$.

---

## 4. Bagian 3: DeepSeek-R1 CoT Reasoning Engine (`mini_transformer.reasoning`)

### 1. Thinking Budget & Token Control
- Generator penalaran terstruktur dengan pembungkus tag `<think> ... </think>`.
- `ThinkingBudgetConfig`:
  - `max_thinking_tokens`: Batas maksimal token eksplorasi sebelum model dipaksa menyimpulkan jawaban.
  - `min_thinking_tokens`: Memastikan model tidak terburu-buru memberikan jawaban tanpa pertimbangan mendalam.

### 2. Process Reward Model (PRM) & Step Scoring
- Verifikasi penalaran langkah-demi-langkah (*step-level reward scoring* $r_t \in [0, 1]$).
- Penilaian heuristik terhadap sinyal metakognitif:
  - *Refleksi / Self-Correction*: "Wait, let me rethink", "Alternatively", "However, this leads to a contradiction".
  - *Verifikasi Langkah*: "Checking my calculation", "Therefore", "Step 1, Step 2".

### 3. Tree-of-Thoughts (ToT) & Best-of-N Pruning
- Membangun graf pohon kandidat langkah penalaran dengan faktor percabangan $B$ dan kedalaman $D$.
- Memangkas (*pruning*) cabang yang memperoleh skor PRM di bawah ambang batas $\tau$, mengarahkan model selalu pada jalur kesimpulan yang logis dan konsisten.

---

## 5. Bagian 4: Format Serialisasi GGUF v3 & Interoperabilitas Ekosistem

### 1. Pure-Python GGUF v3 Binary Engine (`mini_transformer.gguf`)
- Pembaca dan penulis biner spesifikasi resmi GGUF v3:
  - Tipe data tensor: FP32, FP16, Q8_0, Q4_0 terkuantisasi per-blok (32 nilai).
  - Metadata lengkap: `general.architecture`, `general.name`, `general.file_type`, `llama.context_length`, `llama.embedding_length`, `llama.block_count`, `llama.attention.head_count`.
- Konverter dua arah: `.npz` $\leftrightarrow$ `.gguf`.
- CLI mandiri: `python -m mini_transformer.gguf --convert model.npz model.gguf --format Q8_0`.

---

## 6. Target Metrik Evaluasi Empiris v1.1.0

| Metrik Evaluasi | Baseline v1.0.0 | Target Capaian v1.1.0 | Status Target |
|:---|:---:|:---:|:---:|
| **Kompresi KV-Cache MLA ($T=8192$)** | 16.0 MB (MHA) / 8.0 MB (GQA) | **1.08 MB (MLA $d_c=16$)** (-93.3% RAM) | Target Wajib |
| **Memori Atensi FlashAttention-2** | $O(T^2)$ lonjakan kuadratik | **$O(1)$ Konstan Tiled RAM** | Target Wajib |
| **Akurasi Numerical Parity Atensi** | Baseline FP32 ($10^{-7}$) | **MAE $< 10^{-5}$** (Bit-exact forward/backward) | Target Wajib |
| **Akurasi Penalaran Logika CoT** | Non-reasoning standard | **$+35\%$ Peningkatan Skor Verifikasi Logika** | Target Wajib |
| **GGUF v3 Conversion Roundtrip** | SafeTensors & NPZ | **100% Bit-Exact Roundtrip** (35/35 passing) | Terpenuhi |

---

## 7. Struktur File & Modul Baru v1.1.0

- `mini_transformer/mla.py`: Multi-Head Latent Attention, LatentKVCache, Decoupled RoPE.
- `mini_transformer/flash_attention.py`: Tiled FlashAttention-2 CPU online softmax forward & backward.
- `mini_transformer/reasoning.py`: CoTReasoningEngine, ProcessRewardModel, TreeOfThoughtsSearch.
- `mini_transformer/gguf.py`: Pure-Python GGUF v3 binary writer/reader.
- `tests/test_mla.py`: Unit test MLA forward, backward gradcheck, latent cache compression.
- `tests/test_flash_attention.py`: Unit test FlashAttention-2 online softmax, numerical parity, gradcheck.
- `tests/test_reasoning.py`: Unit test CoT generation, PRM scoring, Best-of-N, Tree-of-Thoughts.
- `evaluate_and_benchmark_v110.py`: Script benchmark komprehensif penghasil 5 dataset CSV & 5 grafik 300-DPI.
- `reports/DATA_ANALYSIS_V110_REPORT.md`: Laporan analisis empiris komprehensif rilis v1.1.0.
