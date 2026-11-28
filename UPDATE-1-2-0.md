# Peta Jalan Rilis mini-transformer v1.2.0: DeepSeek-R1 GRPO, Agentic Tool-Use & YaRN Long Context

**Dokumen Spesifikasi Teknis & Rencana Implementasi**  
**Target Rilis**: `v1.2.0`  
**Fokus Utama**: Group Relative Policy Optimization (GRPO) Reinforcement Learning, Agentic Tool-Use (ReAct Engine) & YaRN Long-Context Extension  
**Lingkungan**: Pure Python 3.14 & NumPy (Zero PyTorch, Zero External Autodiff)  
**Author**: Padil  

---

## 1. Gambaran Umum & Motivasi Arsitektur

Pada versi **v1.1.0**, `mini-transformer` telah membuktikan efisiensi memori perhatian ekstrem (MLA & FlashAttention-2) dan generator CoT berbasis Process Reward Model (PRM). Pada versi **v1.2.0**, kapabilitas model ditingkatkan menuju:
1. **Self-Play Reinforcement Learning**: Model melatih dirinya sendiri menyelesaikan soal matematika dan logika tanpa manusia melalui algoritma **GRPO** (Group Relative Policy Optimization).
2. **Interaktivitas Eksternal (Agentic)**: Model tidak lagi pasif hanya menghasilkan teks, melainkan dapat memanggil *tools* (kalkulator, memori, lookup) via format JSON schema terstruktur dengan siklus ReAct (*Reasoning + Acting*).
3. **Ekstensi Konteks Ultra-Panjang (YaRN)**: Panjang konteks diekspansi hingga $32,768$ token tanpa komputasi ulang frekuensi penuh menggunakan interpolasi non-linier YaRN.

---

## 2. Bagian 1: Group Relative Policy Optimization (GRPO) (`mini_transformer.grpo`)

### 1. Eliminasi Critic Network & Penghematan 50% RAM
PPO tradisional membutuhkan model Critic ($V_\phi$) yang ukurannya setara dengan Policy ($\pi_\theta$), menggandakan footprint RAM training. GRPO mengeliminasi Critic sepenuhnya.

Untuk setiap prompt $q$:
1. Ambil sampel grup berukuran $G$ output: $O = \{o_1, o_2, \dots, o_G\}$.
2. Evaluasi reward untuk setiap output menggunakan verifier fungsi objektif (misal: format CoT dan hasil jawaban):
   $$\{r_1, r_2, \dots, r_G\}$$
3. Hitung relative advantage terstandarisasi di dalam grup:
   $$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \epsilon}$$

### 2. Fungsi Kerugian GRPO & Regularisasi KL
$$L_{\text{GRPO}}(\theta) = -\frac{1}{G} \sum_{i=1}^G \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \left( \min\left( \frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\text{old}}(o_{i,t}|q, o_{i,<t})} A_i, \; \text{clip}\left(\frac{\pi_\theta}{\pi_{\text{old}}}, 1-\epsilon, 1+\epsilon\right) A_i \right) - \beta D_{KL}(\pi_\theta || \pi_{\text{ref}}) \right)$$
dengan regularisasi KL Schulman:
$$D_{KL}(\pi_\theta || \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\left(\frac{\pi_{\text{ref}}}{\pi_\theta}\right) - 1$$

---

## 3. Bagian 2: Agentic Tool-Use & ReAct Loop Engine (`mini_transformer.agent`)

### 1. JSON Schema Function Calling
- Representasi alat (*tools*) berbasis skema JSON terstandarisasi.
- Registri alat (`ToolRegistry`) dengan decorator `@tool`.

### 2. Siklus Eksekusi ReAct Otonom
$$\text{User Query} \to \text{Thought (Penalaran CoT)} \to \text{Action (Tool Call JSON)} \to \text{Execution & Observation} \to \text{Synthesis Final Answer}$$
- Mekanisme *Error Feedback Loop*: Jika eksekusi alat menghasilkan sintaks salah, pesan error dikirimkan kembali ke konteks model untuk *self-correction*.
- Built-in Tools: `CalculatorTool`, `MemoryStoreTool`, `LookupTool`.

---

## 4. Bagian 3: YaRN & Dynamic NTK Long-Context Scaling (`mini_transformer.yarn`)

### 1. Frekuensi Non-Linier YaRN (Yet another RoPE extensioN)
Standar Linear RoPE interpolation memburamkan informasi frekuensi tinggi. YaRN membagi dimensi frekuensi menjadi 3 zona:
- **Zona Frekuensi Tinggi** ($\frac{r}{2d} < \alpha$): Tanpa interpolasi ($w=0$). Mempertahankan resolusi token lokal.
- **Zona Frekuensi Rendah** ($\frac{r}{2d} > \beta$): Interpolasi linier penuh dengan faktor skala $s$ ($w=1$).
- **Zona Transisi**: Ramp function linier:
  $$w = \frac{\frac{r}{2d} - \alpha}{\beta - \alpha}, \quad \theta'_d = (1-w)\theta_d + w \frac{\theta_d}{s}$$

### 2. Attention Entropy Temperature Scaling
Menormalkan magnitudo dot-product attention pada konteks panjang agar softmax tidak mengalami ketajaman berlebih (*attention collapse*):
$$\text{scale} = \sqrt{\frac{1}{t}}, \quad t = 0.1 \ln(s) + 1$$

---

## 5. Rencana Pengujian, Analisis & Peluncuran

1. `tests/test_grpo.py`: Unit test kebenaran normalisasi advantage, clipped surrogate, KL penalty, dan gradcheck analitis.
2. `tests/test_agent.py`: Unit test registri alat, ReAct loop, eksekusi tools kalkulator/memori, dan error self-correction.
3. `tests/test_yarn.py`: Unit test frekuensi YaRN, temperatur scaling, dan stabilitas konteks hingga 32k token.
4. `evaluate_and_benchmark_v120.py`: Menghasilkan 5 CSV di `data/` dan 5 grafik 300-DPI di `reports/figures_v120/`.
5. `reports/DATA_ANALYSIS_V120_REPORT.md`: Laporan komprehensif data analisis empiris.
6. Pembaruan `README.md` (menggunakan tautan jsDelivr CDN resmi).
7. Push commit ke GitHub `padz24/mini-transformer` dan publikasi package `1.2.0` ke PyPI.
