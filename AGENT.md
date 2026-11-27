Tugas: Membuat mini-transformer dari nol menggunakan murni NumPy, Anda membutuhkan 7 unsur arsitektur utama dan 6 tahapan pengerjaan sistematis.

Bagian 1: Unsur Utama Mini-Transformer

Setiap komponen di bawah ini hanyalah operasi matriks dasar yang bekerja secara berurutan:
1. Tokenizer & Kosakata (Vocabulary): Kamus sederhana yang mengubah teks menjadi deretan angka bulat (ID token) dan sebaliknya. Untuk CPU dan NumPy, tokenisasi per karakter (character-level) paling ringan dan efektif.
2. Token & Positional Embedding: Dua matriks pencari (lookup table). Token Embedding mengubah angka token menjadi vektor makna, sedangkan Positional Embedding menambahkan informasi urutan kata agar model tahu posisi tiap kata dalam kalimat.
3. Self-Attention (Inti Transformer): Mekanisme pencocokan konteks menggunakan tiga matriks proyeksi: Query (Q), Key (K), dan Value (V). Komponen ini menghitung seberapa erat hubungan antar-kata dalam satu kalimat.
4. Feed-Forward Network (FFN): Dua lapis jaringan saraf sederhana (Linear layer) dengan fungsi aktivasi di tengahnya (seperti ReLU atau GELU) untuk memproses informasi hasil attention secara independen di tiap posisi token.
5. Residual Connection & Layer Normalization: Penstabil perhitungan. Residual connection menjumlahkan input asli langsung ke output komponen (x + sublayer(x)), sementara LayerNorm menjaga skala angka tetap stabil (rata-rata 0, varians 1) agar matriks tidak meledak (NaN).
6. Language Modeling Head (Output Layer): Lapisan matriks terakhir yang mengubah dimensi internal model kembali menjadi ukuran jumlah kosakata, menghasilkan skor tebakan kata berikutnya (logits).
7. Loss Function & Optimizer (Khusus Pelatihan): Cross-Entropy Loss untuk mengukur seberapa salah tebakan model dibanding teks asli, serta algoritma Optimizer (seperti SGD atau Adam) untuk memperbarui bobot matriks secara perlahan.

Bagian 2: Tatacara Pembuatan Bertahap

Ikuti urutan langkah ini agar Anda tidak terjebak bug dimensi matriks saat menulis kode di NumPy:

Tahap 1: Siapkan Data dan Tokenizer Karakter

• Siapkan satu file teks kecil (misalnya 50–100 KB teks cerita atau artikel).
• Ekstrak semua karakter unik, urutkan, lalu buat dua dictionary Python: char_to_idx (huruf ke angka) dan idx_to_char (angka ke huruf).
• Potong data teks menjadi kelompok barisan angka berukuran tetap (batch_size, panjang_konteks).

Tahap 2: Bangun Kerangka Dasar Modul (Layer)

• Buat class dasar di Python di mana setiap komponen wajib memiliki metode forward(input) dan backward(grad_output).
• Di dalam setiap forward(), simpan variabel input ke dalam self.cache karena nilainya wajib dipakai saat menghitung turunan di backward().
• Kumpulkan semua matriks bobot (W) dan bias (b) ke dalam satu daftar parameter agar mudah diperbarui oleh optimizer.

Tahap 3: Rakit Alur Maju (Forward Pass) & Uji Dimensi

• Rangkai komponen secara berurutan: Input ID → Embedding + Posisi → Blok Transformer (Attention + FFN + Norm) → Linear Output.
• Masukkan causal mask (matriks segitiga bawah berisi angka 1 dan 0) pada tahap Self-Attention agar token ke-t tidak bisa mengintip jawaban di token ke-(t+1).
• Validasi: Jalankan input acak berukuran (2, 8) (2 kalimat, 8 huruf) dengan kosakata 50 huruf. Pastikan output akhirnya tepat berukuran (2, 8, 50) tanpa error.

Tahap 4: Terapkan Perhitungan Error (Loss) & Backward Pass

• Implementasikan fungsi Cross-Entropy Loss yang digabung langsung dengan Softmax. Rumus turunan gabungannya di NumPy sangat ringkas: (probabilitas_prediksi - target_asli) / jumlah_batch.
• Tulis metode backward() secara mundur dari komponen paling ujung (Output Layer) kembali ke paling awal (Embedding) menggunakan aturan rantai kalkulus (chain rule).
• Validasi Gradien (Wajib di NumPy): Lakukan gradient checking numerik (menggeser bobot sebesar 0.0001 dan membandingkan perubahan loss dengan hasil rumus backward() Anda) untuk memastikan tidak ada salah rumus turunan matriks.

Tahap 5: Buat Siklus Pelatihan (Training Loop)

Jalankan perulangan (loop) sebanyak ribuan iterasi dengan urutan baku:
1. Ambil sepotong data teks (X) dan target kata berikutnya (Y, yaitu X yang digeser 1 huruf ke kanan).
2. Hitung tebakan: logits = model.forward(X).
3. Hitung nilai salah: loss, grad = loss_fn(logits, Y).
4. Hitung arah perbaikan bobot: model.backward(grad).
5. Perbarui semua bobot matriks menggunakan rumus Optimizer (W = W - learning_rate * grad_W), lalu nolkan kembali gradien sebelum iterasi berikutnya.

Tahap 6: Buat Fungsi Pembuat Teks (Inference / Sampling)

• Setelah nilai loss turun dan stabil, buat fungsi generate(teks_awal, jumlah_karakter).
• Masukkan teks_awal ke model, ambil skor prediksi di posisi paling ujung terakhir, ubah menjadi peluang menggunakan softmax(), lalu pilih 1 huruf berikutnya menggunakan np.random.choice().
• Gabungkan huruf terpilih ke akhir teks_awal, lalu ulangi prosesnya hingga panjang kalimat yang diinginkan tercapai.
