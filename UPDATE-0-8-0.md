Tugas: Rekomendasi Peta Jalan Menuju v0.8.0 (Speculative Decoding, PagedAttention, DoRA & Production Scale)

Dengan tuntasnya evaluasi dan benchmark v0.7.0 (Hybrid Attention, INT4/INT8 QuantizedLinear, Zero-Copy mmap SafeTensors, Concurrent Server Batching, serta Regularized SimPO Alignment), mini-transformer telah membuktikan skalabilitas konteks panjang (hingga 8.192 token) dan efisiensi memori tingkat tinggi di CPU murni. Rilis berikutnya (v0.8.0) direkomendasikan untuk menembus batas throughput generasi teks (inference throughput) dan fleksibilitas adaptasi model skala menengah:

Bagian 1: Inovasi Arsitektur & Manajemen Memori Inferensi

1. Speculative Decoding (Draft & Verify Engine)
	• Latar Belakang: Inferensi autoregresif pada CPU sangat terikat oleh memori bandwidth (memory-bandwidth bound) karena setiap token baru membutuhkan pembacaan ulang bobot model dari RAM.
	• Implementasi: Gunakan model draft mini (misalnya 1 layer INT4 atau model terkuantisasi agresif) untuk menghasilkan K=3 hingga 5 kandidat token secara spekulatif, lalu verifikasi seluruh kandidat secara paralel dalam satu kali forward-pass model target utama.
	• Manfaat: Meningkatkan throughput decoding CPU sebesar 2,0x – 3,5x tanpa mengubah distribusi output maupun menurunkan akurasi model sama sekali.

2. PagedAttention & Dynamic Virtual Memory KV-Cache
	• Latar Belakang: Meskipun RingBufferKVCache berhasil membatasi memori pada skala O(W+S), penanganan multi-request konkruen pada ChatCompletionServer masih mengalami fragmentasi memori internal akibat alokasi buffer statis.
	• Implementasi: Terapkan sistem alokasi blok memori tervirtualisasi (seperti vLLM), di mana cache K dan V dipotong menjadi blok-blok kecil (misalnya block_size=16 token) yang dialokasikan secara dinamis melalui block table.
	• Manfaat: Menghilangkan fragmentasi memori internal hingga >85% pada server multi-klien dan memungkinkan dynamic prefix caching untuk system prompt bersama.

Bagian 2: Pelatihan, Adaptasi & Penyelarasan Lanjutan

1. DoRA (Weight-Decomposed Low-Rank Adaptation)
	• Latar Belakang: Pada v0.6.0 dan v0.7.0, LoRA memperbarui bobot secara aditif (ΔW = s * A @ B), yang secara inheren mengaitkan perubahan magnitude dan direction matriks bobot.
	• Implementasi: Dekomposisi bobot menjadi vektor magnitudo m dan matriks arah directional V: W = m * (W_0 + ΔW) / ||W_0 + ΔW||_c, dengan optimasi analitis backward pass murni di NumPy.
	• Manfaat: Menutup sisa gap loss konvergensi antara LoRA dan Full SFT ke tingkat <0,005 tanpa menambah biaya komputasi atau latensi saat inferensi (bobot dapat di-merge).

2. ORPO (Odds Ratio Preference Optimization) & Online Alignment
	• Latar Belakang: Pipeline alignment saat ini membutuhkan tahapan terpisah antara SFT dan SimPO.
	• Implementasi: Satukan objective Supervised Fine-Tuning cross-entropy dengan penalti Odds Ratio langsung dalam satu loop pelatihan: L_ORPO = L_SFT + λ * L_OR.
	• Manfaat: Menghemat 50% waktu komputasi fine-tuning di CPU dan mencegah penurunan kapasitas generalisasi tata bahasa saat preference tuning.

Bagian 3: Runtime, Kuantisasi & Ekosistem Produksi

1. SmoothQuant & Emulasi FP8 (E4M3 / E5M2)
	• Latar Belakang: Kuantisasi bobot INT4 sangat efisien, namun aktivasi tetap berjalan dalam FP32 karena adanya channel outlier pada hidden dimensions.
	• Implementasi: Terapkan migrasi kesulitan kuantisasi dari aktivasi ke bobot menggunakan scaling faktor per-channel (SmoothQuant) serta emulasi komputasi FP8 murni NumPy.
	• Manfaat: Mempercepat komputasi perkalian matriks aktivasi-bobot dan mengurangi jejak RAM transien saat forward-pass besar.

2. Multi-Worker Process Pool & Streaming Backpressure
	• Latar Belakang: ChatCompletionServer saat ini menggunakan ThreadingHTTPServer. Pada Python GIL (Global Interpreter Lock), beban konkruensi berat dapat menahan giliran thread komputasi NumPy.
	• Implementasi: Migrasikan scheduler request server ke arsitektur multi-process worker pool dengan shared memory (POSIX shm via multiprocessing.shared_memory) dan kontrol aliran backpressure pada event SSE.
	• Manfaat: Skalabilitas throughput linier mengikuti seluruh core CPU fisik yang tersedia tanpa terhambat GIL.
