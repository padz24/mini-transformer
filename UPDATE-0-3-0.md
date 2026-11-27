Tugas: Peta Jalan Update v0.4.0 (Menuju Production-Ready Library)

Karena seluruh fondasi arsitektur LLM modern sudah ada di kode Anda, v0.4.0 sebaiknya difokuskan pada penyetelan pelatihan (training dynamics), efisiensi BPE, dan pengalaman pengguna (Developer Experience):

A. Perbaikan Training Dynamics (Menembus Val Loss < 3.0 pada BPE)

1. Linear Warmup + Cosine Decay: Tambahkan fase warmup selama 5–10% total iterasi di awal sebelum kurva kosinus turun. Ini akan langsung menyelesaikan masalah kurva modern_val_loss yang tertinggal di awal pelatihan.
2. Dropout Regularization (Training Mode vs Eval Mode): Terlihat pada step 250–300 mulai ada jarak antara train_loss (4.60) dan val_loss (4.84). Tambahkan Dropout (misalnya 0.1) pada skor attention dan output FFN saat model.train(), dan matikan otomatis saat model.eval().
3. Gradient Accumulation: Tambahkan fitur akumulasi gradien agar Anda bisa mensimulasikan batch size besar di CPU dengan penggunaan RAM tetap kecil.

B. Optimasi Kecepatan BPETokenizer

• Tambahkan Tokenization Cache (dict) per kata yang dipisahkan spasi (pre-tokenization regex sederhana seperti GPT-2). Dengan cara ini, kata yang sama seperti "the" atau "ROMEO" hanya di-merge sekali saja, memangkas waktu encode 80.000 karakter dari 9.6 detik menjadi di bawah 0.2 detik.
• Tambahkan fitur tokenizer.save("vocab.json") dan tokenizer.load("vocab.json").

C. Packaging & CLI / Interactive Chat Mode

Jadikan proyek ini layak rilis sebagai paket Python sungguhan:
• Struktur Paket Standar: Buat pyproject.toml, README.md berisi grafik benchmark dari data CSV Anda, serta direktori tests/ menggunakan pytest untuk menguji gradient check dan KV-Cache equivalence (memastikan output cached 100% identik secara numerik dengan non-cached).
• Interactive CLI: Buat perintah terminal sederhana (misalnya python -m mini_transformer.chat --checkpoint model.npz) sehingga pengguna bisa langsung berinteraksi dengan model hasil latihannya secara real-time.
