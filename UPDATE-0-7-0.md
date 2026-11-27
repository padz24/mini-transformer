Tugas: Berdasarkan analisis mendalam terhadap data tolok ukur (CSV) dan grafik v0.6.0, berikut adalah evaluasi temuan anomali/perbaikan yang diperlukan untuk v0.6.0 serta struktur rencana pengembangan (roadmap) untuk pembaruan menuju v0.7.0.

Bagian 1: Identifikasi Perbaikan & Anomali pada v0.6.0

Terdapat beberapa temuan teknis dari metrik v0.6.0 yang memerlukan perbaikan (bugfix / optimasi) sebelum atau bersamaan dengan rilis berikutnya:
1. Disparitas Konvergensi Loss LoRA vs Full SFT (Gambar 1 & Sumber 1)
	• Temuan: Full SFT mencapai loss 0,0337 pada langkah ke-30, sedangkan LoRA r=4 dan r=8 berhenti (plateau) di kisaran 1,89 – 1,91. Selain itu, menaikkan rank dari r=4 ke r=8 tidak memberikan peningkatan akurasi yang berarti (selisih loss hanya 0,0166) meski parameter berlipat ganda.
	• Perbaikan (v0.6.1 / v0.7.0): Tinjau kembali konfigurasi hyperparameter LoRA, khususnya faktor skala (α), learning rate (yang umumnya harus 5x–10x lebih tinggi daripada Full SFT), serta modul target yang diadaptasi (misalnya menambahkan proyeksi MLP selain attention q_proj/v_proj).
2. Penurunan Save Throughput SafeTensors pada Profil 4 MB (Gambar 5 & Sumber 2)
	• Temuan: Kecepatan penyimpanan (save throughput) meningkat konsisten dari 256 KB (44,11 MB/s) hingga 2 MB (161,33 MB/s), namun tiba-tiba turun sebesar 31,2% saat ukuran mencapai 4 MB (110,94 MB/s), tepat ketika jumlah tensor melonjak dari 8 menjadi 16.
	• Perbaikan: Lakukan profiling I/O pada proses serialisasi banyak tensor. Terapkan buffered write atau pra-alokasi buffer memori tunggal sebelum menulis ke disk untuk mencegah overhead panggilan sistem (syscall) berulang saat jumlah tensor meningkat.
3. Overhead Throughput pada SSE Streaming (Gambar 4 & Sumber 3)
	• Temuan: Meskipun TTFT sangat cepat, total throughput pada mode SSE Streaming tertahan di ~204 token/detik (pada 64 token), kurang dari separuh kecepatan mode non-streaming (469,22 token/detik).
	• Perbaikan: Kurangi overhead serialisasi JSON per token dan flushing soket jaringan dengan menerapkan micro-batching token (misalnya mengirim potongan 2–4 token per event SSE) serta menggunakan encoder JSON yang lebih ringan.
4. Potensi Overfitting / Saturasi Terlalu Dini pada SimPO (Gambar 2 & Sumber 4)
	• Temuan: Win-rate langsung menyentuh 100% sejak langkah ke-2 dan margin reward terus melebar hingga 6,29 tanpa tanda melandai. Pada skala model kecil (0,165 MB), hal ini mengindikasikan risiko reward hacking atau overfitting pada dataset preferensi.
	• Perbaikan: Tambahkan penalti regularisasi (seperti KL-divergence ringan atau label smoothing pada loss SimPO) serta evaluasi pada validation set terpisah untuk memastikan win-rate mencerminkan generalisasi nyata.

Bagian 2: Struktur Rencana Pembaruan Menuju v0.7.0

Rilis v0.7.0 sebaiknya difokuskan pada transisi dari sekadar proof-of-concept pada model mikro menuju skalabilitas konteks panjang, efisiensi kuantisasi, dan kematangan produksi (production readiness):

1. Arsitektur & Manajemen Memori (Core Engine)

• Hybrid Attention (SWA + Global Attention): Mengombinasikan Sliding Window Attention (W=128) dengan beberapa lapisan Global Attention berkala (atau Attention Sinks) agar model tidak kehilangan informasi awal (system prompt) pada konteks >2.048 token.
• Dukungan Kuantisasi Bobot (INT8 / INT4): Menambahkan dukungan penyimpanan dan inferensi terkuantisasi (seperti QLoRA dan format GGUF/SafeTensors terkuantisasi) untuk melengkapi fitur LoRA dan memperkecil jejak memori.

2. Pelatihan & Penyelarasan (Training & Alignment)

• QLoRA & DoRA (Weight-Decomposed Low-Rank Adaptation): Mengatasi plateau konvergensi LoRA di v0.6.0 dengan menambahkan dukungan DoRA agar kurva loss mendekati Full SFT tanpa menambah biaya inferensi.
• Evaluasi SimPO Multi-Metrik: Menambahkan pelacakan validation loss, perplexity, dan panjang respons rata-rata (length-normalized reward otomatis) untuk mencegah verbosity bias saat pelatihan preferensi.

3. Serving & Serialisasi (Runtime & I/O)

• Zero-Copy Memory Mapping (mmap) untuk SafeTensors: Mengoptimalkan pemuatan bobot berukuran besar (>100 MB) secara instan tanpa menyalin seluruh file ke RAM, sekaligus memperbaiki penurunan save throughput pada jumlah tensor tinggi.
• Batching & Optimasi SSE Server: Mendukung concurrent requests pada server lokal kompatibel OpenAI, serta opsi chunked SSE streaming untuk memangkas selisih throughput antara mode streaming dan non-streaming.

4. Suite Pengujian & Tolok Ukur (Benchmarking v0.7.0)

• Memperluas skala pengujian dari model uji coba (~27K parameter, konteks 1K) ke skala model nyata (misalnya 100M–1B parameter dengan panjang konteks hingga 4.096 – 8.192 token).
• Menambahkan metrik Peak VRAM/RAM Usage dan End-to-End Perplexity pada setiap grafik benchmark untuk memvalidasi bahwa penghematan memori (SWA/LoRA) tidak mengorbankan kualitas generasi teks.
