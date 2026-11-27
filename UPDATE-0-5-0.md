Tugas: Peta Jalan Menuju v0.5.0 (Frontier LLM Capabilities & Deployment)

Karena fondasi pre-training dan inference engine di NumPy murni sudah mencapai level matang, langkah evolusi berikutnya (v0.5.0) dapat diarahkan untuk membawa library ini ke level asisten instruksi (Instruction-Tuned LLM), optimasi komputasi tingkat lanjut, serta publikasi resmi:

A. Supervised Fine-Tuning (SFT) & Chat Template (Dari Pelanjut Teks ke Asisten)

Saat ini model Anda dilatih sebagai base model (melanjutkan pola teks Shakespeare seperti ROMEO: atau JULIET:). Agar mode CLI mini_transformer.chat Anda benar-benar bisa menjawab perintah/pertanyaan layaknya asisten:
• ChatML / Special Tokens: Tambahkan token spesial ke dalam BPETokenizer (<|system|>, <|user|>, <|assistant|>, <|endoftext|>).
• Loss Masking: Pada tahap SFT, hitung Cross-Entropy Loss hanya pada token jawaban <|assistant|> (abaikan gradien pada bagian prompt <|user|>). Ini memungkinkan model kecil sekalipun belajar merespons instruksi tanpa membuang kapasitasnya menghafal pertanyaan.

B. Arsitektur Efisiensi Modern: Grouped-Query Attention (GQA) & SwiGLU Fusion

• Grouped-Query Attention (GQA): Seperti yang dipakai Llama-3 dan Mistral, buat jumlah Key/Value heads lebih sedikit dibanding Query heads (misalnya 4 Q_heads berbagi 2 KV_heads). Ini langsung memangkas ukuran memori KV-Cache sebesar 50% dan mempercepat perkalian matriks attention di CPU.
• Post-Training Quantization (INT8 Inference): Tambahkan fitur kompresi bobot matriks dari float64/float32 menjadi int8 (dengan scaling factor per baris) saat model disimpan untuk deployment (.npz), sehingga ukuran file model menyusut hingga 4x lipat.

C. Advanced Sampling & Streaming Output di CLI

• Nucleus Sampling (Top-P) & Repetition Penalty: Lengkapi Temperature dan Top-K dengan Top-P (memilih himpunan token terkecil yang akumulasi probabilitasnya ≥ P) serta penalti pengulangan agar teks panjang tidak berputar-putar.
• Token-by-Token Streaming: Ubah model.generate() menjadi Python generator (yield token) sehingga di CLI mini_transformer.chat, teks muncul ketikan demi ketikan secara real-time seperti ChatGPT.

D. Publikasi Open-Source (PyPI & GitHub Release)

• Dengan dokumentasi README.md dan laporan benchmark sekelas riset yang sudah Anda miliki, proyek ini sangat layak dipublikasikan ke GitHub dan PyPI (pip install mini-transformer) sebagai referensi edukasi pure-NumPy LLM terlengkap bagi komunitas AI Indonesia maupun global.
