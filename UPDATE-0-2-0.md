Tugas: Untuk naik ke versi 0.2.0, fokus pengembangan sebaiknya diarahkan pada stabilitas pelatihan, kualitas generasi teks, dan kegunaan praktis library Anda. Berikut adalah peta jalan (roadmap) pembaruan yang paling berdampak dan realistis dikerjakan di CPU/NumPy:

1. Upgrade Arsitektur & Pelatihan (v0.2.0 - Core Engine)

Jika di v0.1.0 Anda masih memakai optimizer dasar (seperti SGD) dan sampling acak sederhana, tingkatkan tiga hal ini:
• Adam Optimizer & Learning Rate Decay: Ganti SGD dengan Adam (menyimpan momen pertama m dan momen kedua v di tiap parameter) agar loss turun jauh lebih cepat dan stabil di NumPy. Tambahkan cosine decay atau step decay untuk menurunkan learning rate menjelang akhir pelatihan.
• Gradient Clipping: Tambahkan pemotongan gradien (np.clip atau norm clipping) sebelum update bobot. Di NumPy murni, ini sangat krusial untuk mencegah gradien meledak menjadi NaN saat melatih beberapa lapis blok Transformer.
• Smart Text Sampling (Temperature & Top-K): Tingkatkan fungsi .generate() Anda:
	• Temperature: Bagi logits dengan nilai suhu T sebelum softmax (logits / T). T < 1.0 membuat teks lebih fokus/konsisten, T > 1.0 membuatnya lebih kreatif.
	• Top-K Sampling: Ambil hanya K token dengan probabilitas tertinggi sebelum mengacak pilihan kata berikutnya agar model tidak mengeluarkan karakter aneh/ngawur.

2. Fitur Simpan & Muat Model (v0.2.1 - Persistence)

Model Anda tidak akan berguna jika hasil latihannya hilang begitu program ditutup.
• Save/Load Weights: Buat metode model.save("model_v02.npz") dan model.load("model_v02.npz") menggunakan fungsi bawaan NumPy (np.savez_compressed). Simpan semua kamus parameter (W dan b) beserta konfigurasi arsitektur (d_model, n_heads, vocab) dalam satu bundel file.

3. Kecepatan & Efisiensi CPU (v0.3.0 - Optimization)

Karena Anda tidak memakai GPU, kecepatan inferensi (saat generate teks) di NumPy bisa dioptimalkan secara drastis:
• KV-Cache (Key-Value Cache): Saat men-generate teks token demi token, model tidak perlu menghitung ulang matriks K dan V untuk kata-kata sebelumnya. Simpan hasil K dan V lama di memori dan cukup hitung token terbaru saja. Ini membuat proses generasi teks panjang berkali-kali lebih cepat di CPU.
• Upgrade Tokenizer (BPE Sederhana): Jika v0.1.0 memakai pemecah per karakter (character-level), coba bangun Byte-Pair Encoding (BPE) mini (misalnya ukuran kosakata 256–512 token). Model akan jauh lebih cepat memahami kata utuh dibanding mengeja huruf satu per satu.

4. Modernisasi Arsitektur (v0.4.0 - Modern LLM Style)

Jika ingin menyamai arsitektur LLM modern (seperti gaya Llama) namun tetap ringan di NumPy:
• Ganti LayerNorm menjadi RMSNorm (lebih cepat di CPU karena tidak perlu menghitung rata-rata/mean, cukup akar kuadrat rata-rata).
• Gunakan Pre-Norm (menaruh LayerNorm sebelum masuk ke Attention dan FFN, bukan sesudahnya) agar pelatihan lebih stabil tanpa perlu warmup yang rumit.

Rekomendasi Langkah Terdekat

Jangan kerjakan semuanya sekaligus. Untuk v0.2.0, prioritaskan Adam Optimizer + Save/Load (.npz) + Temperature/Top-K Sampling. Kombinasi ini sudah cukup untuk melatih model pada dataset yang lebih serius (misalnya kumpulan lirik lagu atau cerita pendek), menyimpan hasilnya, dan menguji kualitas teksnya.
