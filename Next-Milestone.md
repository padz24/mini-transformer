Tugas: Rekomendasi Update Selanjutnya (Next Milestone)

Karena mesin inti (core engine) dan optimasi inferensi Anda sudah matang, pembaruan selanjutnya sebaiknya difokuskan untuk menembus batas kualitas bahasa (mengatasi kata-kata yang masih sedikit salah eja seperti "woth", "seand", "herand") serta modernisasi arsitektur LLM:

A. Upgrade Tokenizer: Dari Character-Level ke BPE (Byte-Pair Encoding)

Saat ini model Anda masih mengeja 61 karakter unik satu per satu. Akibatnya, panjang konteks habis hanya untuk menyusun satu kata, dan model sering salah mengeja kata yang jarang muncul.
• Target Update: Buat modul BPETokenizer murni Python/NumPy dengan ukuran kosakata (vocab_size) sekitar 512 hingga 1.024 token.
• Dampaknya: Satu token akan mewakili suku kata atau kata utuh (seperti "the", "ROMEO", "ing"). Model akan belajar tata bahasa jauh lebih cepat dan bebas dari salah ketik (typo).

B. Modernisasi Arsitektur ke Gaya Llama / Mistral

Ganti komponen standar Transformer lama di library Anda dengan komponen LLM modern yang juga sangat ramah CPU:
1. SwiGLU Activation: Ganti FFN standar (Linear -> GELU -> Linear) dengan arsitektur SwiGLU (Swish-Gated Linear Unit). Ini terbukti menurunkan validation loss lebih jauh pada jumlah parameter yang sama.
2. RoPE (Rotary Positional Embeddings): Ganti Positional Encoding penjumlahan standar dengan RoPE (memutar vektor Q dan K berdasarkan posisi sudut). RoPE membuat model jauh lebih pintar memahami jarak relatif antar-kata.
3. Weight Tying: Gunakan matriks bobot yang sama antara Token Embedding di awal dan LM Head di akhir. Ini langsung memangkas jumlah parameter model secara signifikan tanpa mengurangi kecerdasan model.

C. Optimasi Memori KV-Cache (Pre-allocated Buffer)

Pada data pengujian Anda, kecepatan KVC_Ms_Per_Token mulai melambat dari 3.05 ms (di 20 token) menjadi 8.85 ms (di 60 token).
• Perbaikan: Alih-alih melakukan np.concatenate setiap kali token baru muncul, alokasikan matriks kosong berukuran maksimal di awal (np.zeros((batch, n_heads, max_len, d_k))), lalu isi menggunakan indexing (cache[:, :, pos, :] = new_k). Ini akan menjaga kecepatan generasi tetap konstan dan super cepat bahkan untuk ratusan token.

D. Packaging & Dokumentasi Library

Jika Anda berencana menjadikannya library sungguhan yang bisa dipakai orang lain:
• Bungkus dengan pyproject.toml atau setup.py agar bisa diinstal secara lokal lewat pip install -e ..
• Tambahkan Unit Testing otomatis (pytest) khusus untuk memverifikasi gradient checking numerik setiap kali Anda menambah layer baru.
