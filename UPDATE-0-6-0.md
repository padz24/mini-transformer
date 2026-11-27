Tugas: Rekomendasi Peta Jalan Menuju v0.6.0 (Reasoning, Alignment & Ecosystem)

Dengan mesin pre-training, SFT, dan quantized inference yang sudah sangat matang di CPU, evolusi berikutnya (v0.6.0) dapat diarahkan ke teknik penyelarasan preferensi (alignment), efisiensi fine-tuning, dan antarmuka ekosistem:

A. Parameter-Efficient Fine-Tuning: LoRA (Low-Rank Adaptation)

Saat melatih SFT di CPU, memperbarui seluruh matriks bobot utama membutuhkan komputasi gradien penuh.
• Implementasi: Bekukan (freeze) bobot utama \(W \in \mathbb{R}^{d \times k}\), lalu sisipkan dua matriks tipis \(A \in \mathbb{R}^{d \times r}\) dan \(B \in \mathbb{R}^{r \times k}\) (dengan rank kecil seperti r = 4 atau 8) sehingga output menjadi \(Wx + \frac{\alpha}{r}(xAB)\).
• Manfaat: Memangkas jumlah parameter yang dilatih saat SFT hingga >85%, mencegah catastrophic forgetting pada pengetahuan dasar model, dan memungkinkan penyimpanan "adapter" terpisah berukuran hanya beberapa kilobyte.

B. Preference Alignment: DPO (Direct Preference Optimization) atau SimPO

Setelah tahap SFT, model sudah bisa mengikuti format tanya-jawab, tetapi belum tentu memilih jawaban yang paling tepat atau sopan.
• Implementasi: Buat modul pelatihan preference optimization (seperti SimPO — Simple Preference Optimization — yang tidak membutuhkan reference model terpisah sehingga sangat hemat RAM di CPU) menggunakan pasangan data (prompt, chosen_response, rejected_response).
• Manfaat: Melatih model memaksimalkan selisih probabilitas antara jawaban yang disukai dan jawaban yang buruk secara langsung.

C. Sliding Window Attention (SWA) untuk Konteks Panjang di CPU

Meskipun GQA sudah menghemat memori KV-Cache sebesar 50%, panjang konteks ribuan token tetap membebani CPU karena sifat kuadratik attention.
• Implementasi: Batasi perhatian setiap token hanya pada W token terakhir (misalnya window size = 128 atau 256) menggunakan band matrix mask dan ring buffer pada KV-Cache.
• Manfaat: Model mampu memproses percakapan panjang tanpa pernah kehabisan memori atau mengalami lonjakan latensi.

D. Ekosistem & Interoperabilitas (GGUF / SafeTensors Exporter & OpenAI-Compatible API)

Agar library Anda bisa terhubung dengan ekosistem aplikasi AI yang sudah ada:
• Local HTTP Server (http.server / FastAPI ringan): Sediakan endpoint lokal POST /v1/chat/completions yang kompatibel dengan format standar API OpenAI beserta Server-Sent Events (SSE) untuk streaming token.
• SafeTensors / Weight Importer: Tambahkan skrip konverter untuk mengimpor bobot model mini terbuka (seperti arsitektur Llama/SmolLM skala kecil) ke dalam format .npz milik Anda.
