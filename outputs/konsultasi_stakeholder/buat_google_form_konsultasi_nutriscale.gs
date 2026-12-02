/**
 * ============================================================================
 * NutriScale AI — Generator Otomatis Google Form Konsultasi Stakeholder
 * ============================================================================
 * Cara pakai (~1 menit):
 *   1. Buka https://script.new (login dengan akun Google Anda).
 *   2. Hapus seluruh isi default di editor, lalu copy-paste seluruh file ini.
 *   3. Klik ikon Save (Ctrl+S), beri nama proyek: "Form Konsultasi NutriScale".
 *   4. Pastikan fungsi terpilih di toolbar atas adalah: buatFormKonsultasiNutriScale
 *   5. Klik tombol "Run" (Jalankan) -> berikan izin akses Google Forms & Sheets.
 *   6. Lihat Execution Log di bagian bawah untuk menyalin:
 *      - Link Form untuk dibagikan ke Stakeholder (Responder URL)
 *      - Link Editor Google Form (Edit URL)
 *      - Link Google Sheets Rekap Jawaban otomatis (Spreadsheet URL)
 *
 * Metadata generasi:
 *   Dibuat pada : 2026-12-01 10:02:22 WIB
 *   Git commit  : 3df515c
 *   Total kasus : 20 variasi (UMUM 6, IBU_HAMIL 4, ANAK_BALITA 5, PASCA_OPERASI 5)
 * ============================================================================
 */

function buatFormKonsultasiNutriScale() {
  var formTitle = "Validasi & Konsultasi Stakeholder — Pasangan Output Makanan NutriScale AI";
  var formDesc =
    "Formulir ini digunakan untuk konsultasi dan validasi klinis terhadap pasangan output rekomendasi menu harian " +
    "yang dihasilkan oleh NutriScale AI Recommendation Engine (model lr-v3, katalog 60 produk aktif Supabase).\n\n" +
    "Terdapat 20 kasus variasi yang mencakup 4 kategori kondisi (UMUM, IBU_HAMIL, ANAK_BALITA, PASCA_OPERASI). " +
    "Pada setiap kategori disajikan variasi: (1) Tanpa Alergi & Tanpa Pantangan, (2) Alergi Saja, (3) Pantangan Saja, " +
    "dan (4) Alergi + Pantangan.\n\n" +
    "Mohon Bapak/Ibu menilai keamanan serta kesesuaian pasangan makanan & porsinya. " +
    "Apabila memilih 'Belum sesuai', mohon menuliskan saran pada kolom 'Rekomendasi Perbaikan'.";

  var form = FormApp.create(formTitle);
  form.setDescription(formDesc);
  form.setCollectEmail(false);
  form.setProgressBar(true);
  form.setConfirmationMessage(
    "Terima kasih atas waktu dan masukan Bapak/Ibu. Hasil validasi ini akan menjadi dasar perbaikan aturan keamanan gizi dan katalog NutriScale AI."
  );

  // Buat Google Sheets tujuan agar jawaban langsung terekap rapi sebagai evidence
  var ss = SpreadsheetApp.create("Rekap Hasil Konsultasi Stakeholder — NutriScale AI");
  form.setDestination(FormApp.DestinationType.SPREADSHEET, ss.getId());

  // ==========================================================================
  // BAGIAN 0: IDENTITAS STAKEHOLDER
  // ==========================================================================
  form.addSectionHeaderItem()
    .setTitle("Identitas Stakeholder / Validator")
    .setHelpText("Data responden untuk keperluan dokumentasi validasi ahli / stakeholder.");

  form.addTextItem()
    .setTitle("Nama Lengkap & Gelar")
    .setRequired(true);

  form.addMultipleChoiceItem()
    .setTitle("Profesi / Peran Stakeholder")
    .setChoiceValues([
      "Ahli Gizi / Dietisien",
      "Dokter / Tenaga Medis",
      "Dosen / Pembimbing Akademik",
      "Product Owner / Pemangku Kepentingan"
    ])
    .showOtherOption(true)
    .setRequired(true);

  form.addTextItem()
    .setTitle("Instansi / Lembaga")
    .setRequired(true);

  form.addDateItem()
    .setTitle("Tanggal Review")
    .setRequired(true);

  // ==========================================================================
  // DATA 20 KASUS AKTUAL DARI NUTRISCALE AI ENGINE
  // ==========================================================================
  var SECTIONS = [
  [
    "UMUM",
    "Bagian 1 — Kategori UMUM (6 Variasi)",
    "Evaluasi pasangan menu untuk pengguna kategori UMUM (dewasa/lansia) mulai dari tanpa alergi/pantangan, alergi saja, pantangan saja, hingga kombinasi alergi + pantangan."
  ],
  [
    "IBU_HAMIL",
    "Bagian 2 — Kategori IBU HAMIL (4 Variasi)",
    "Evaluasi pasangan menu untuk ibu hamil (Trimester 1–3) dengan variasi tanpa batasan, alergi saja, pantangan saja, dan keduanya."
  ],
  [
    "ANAK_BALITA",
    "Bagian 3 — Kategori ANAK BALITA (5 Variasi)",
    "Evaluasi pasangan menu untuk bayi/balita usia 8–48 bulan (termasuk MPASI 8 bulan, gizi baik, gizi lebih, dan stunting/gizi kurang) dengan variasi batasan."
  ],
  [
    "PASCA_OPERASI",
    "Bagian 4 — Kategori PASCA OPERASI (5 Variasi)",
    "Evaluasi pasangan menu untuk pasien pasca operasi mencakup 4 tahap diet (Cair, Saring, Lunak, Biasa) dan 4 jenis operasi (Saluran Cerna, Ortopedi, Caesar/SC, Umum)."
  ]
];
  var CASES = [
  {
    "kode": "U-01",
    "grup": "UMUM",
    "judul": "[U-01] UMUM — 1. Tanpa Alergi & Tanpa Pantangan",
    "deskripsi": "Kategori: UMUM | Variasi: 1. Tanpa Alergi & Tanpa Pantangan\nProfil Pasien: Dewasa Normal (L, 30 th, 68 kg/172 cm, BMI 23.0)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 2200 kkal (P 110.0g / L 73.3g / K 275.0g)\nTotal Aktual Menu: 2475 kkal (112.5%) — P 113.1g / L 29.9g / K 454.0g | Kandidat aman: 60/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Quinoa [karbo, 2x] + Fresh Chicken Breast [lauk, 1x] + Fresh Apple Juice [buah/sayur, 2x]  —  (525 kkal | P 39.6g, L 8.4g, K 70.0g)\n• Snack Pagi: Ajwa Dates [selingan, 1x]  —  (277 kkal | P 2.0g, L 0.0g, K 75.0g)\n• Makan Siang: Oatmeal [karbo, 2x] + Mung Beans [lauk, 1x] + Sweet Potato [sayur, 2x]  —  (819 kkal | P 38.0g, L 7.0g, K 157.0g)\n• Snack Sore: Baked Potato Chips [selingan, 1x]  —  (400 kkal | P 4.0g, L 14.0g, K 65.0g)\n• Makan Malam: Strained Rice Porridge [karbo, 1x] + Lentils [lauk, 2x] + Broccoli [sayur, 3x]  —  (454 kkal | P 29.5g, L 0.5g, K 87.0g)\nPelengkap opsional (di luar target kalori): Honey, Almonds, Extra Virgin Olive Oil"
  },
  {
    "kode": "U-02",
    "grup": "UMUM",
    "judul": "[U-02] UMUM — 2a. Alergi Saja (Seafood)",
    "deskripsi": "Kategori: UMUM | Variasi: 2a. Alergi Saja (Seafood)\nProfil Pasien: Dewasa Normal (P, 28 th, 56 kg/160 cm, BMI 21.9)\nInput Alergi: seafood, udang (terfilter engine: cumi, ikan, kepiting, kerang, lobster, udang)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 1900 kkal (P 95.0g / L 63.3g / K 237.5g)\nTotal Aktual Menu: 2092 kkal (110.1%) — P 104.5g / L 19.0g / K 390.0g | Kandidat aman: 57/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Organic Brown Rice [karbo, 2x] + Lentils [lauk, 1x] + Fuji Apples [buah/sayur, 2x]  —  (440 kkal | P 15.0g, L 2.0g, K 94.0g)\n• Snack Pagi: Ajwa Dates [selingan, 1x]  —  (277 kkal | P 2.0g, L 0.0g, K 75.0g)\n• Makan Siang: Oatmeal [karbo, 2x] + Kidney Beans [lauk, 1x] + Sweet Potato [sayur, 2x]  —  (805 kkal | P 38.0g, L 7.0g, K 154.0g)\n• Snack Sore: Strawberry Yogurt [selingan, 2x]  —  (190 kkal | P 8.0g, L 2.0g, K 32.0g)\n• Makan Malam: Whole Wheat Bread [karbo, 2x] + Fresh Chicken Breast [lauk, 1x] + Pureed Spinach Soup [sayur, 1x]  —  (380 kkal | P 41.5g, L 8.0g, K 35.0g)\nPelengkap opsional (di luar target kalori): Honey, Almonds, Extra Virgin Olive Oil"
  },
  {
    "kode": "U-03",
    "grup": "UMUM",
    "judul": "[U-03] UMUM — 2b. Alergi Saja (Multi-alergen: Susu & Gluten)",
    "deskripsi": "Kategori: UMUM | Variasi: 2b. Alergi Saja (Multi-alergen: Susu & Gluten)\nProfil Pasien: Lansia Overweight (P, 68 th, 60 kg/152 cm, BMI 26.0)\nInput Alergi: susu, gluten (terfilter engine: gluten, susu)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 1600 kkal (P 80.0g / L 53.3g / K 200.0g)\nTotal Aktual Menu: 1736 kkal (108.5%) — P 97.0g / L 20.0g / K 310.0g | Kandidat aman: 54/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Organic Brown Rice [karbo, 2x] + Lentils [lauk, 1x] + Sweet Potato [buah/sayur, 1x]  —  (422 kkal | P 17.0g, L 2.0g, K 86.0g)\n• Snack Pagi: Banana [selingan, 2x]  —  (178 kkal | P 2.0g, L 0.0g, K 46.0g)\n• Makan Siang: Oatmeal [karbo, 2x] + Fresh Chicken Breast [lauk, 1x] + Pureed Spinach Soup [sayur, 2x]  —  (575 kkal | P 46.0g, L 14.0g, K 68.0g)\n• Snack Sore: Ajwa Dates [selingan, 1x]  —  (277 kkal | P 2.0g, L 0.0g, K 75.0g)\n• Makan Malam: Quinoa [karbo, 1x] + Tilapia Fish [lauk, 1x] + Broccoli [sayur, 2x]  —  (284 kkal | P 30.0g, L 4.0g, K 35.0g)\nPelengkap opsional (di luar target kalori): Honey, Almonds, Extra Virgin Olive Oil"
  },
  {
    "kode": "U-04",
    "grup": "UMUM",
    "judul": "[U-04] UMUM — 3a. Pantangan Saja (Maag / GERD & Pedas)",
    "deskripsi": "Kategori: UMUM | Variasi: 3a. Pantangan Saja (Maag / GERD & Pedas)\nProfil Pasien: Dewasa Normal (P, 36 th, 57 kg/159 cm, BMI 22.5)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: maag, asam lambung, pedas (terfilter engine: maag, pedas)\nTarget Harian: 1900 kkal (P 95.0g / L 63.3g / K 237.5g)\nTotal Aktual Menu: 1932 kkal (101.7%) — P 108.2g / L 21.7g / K 341.0g | Kandidat aman: 51/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Oatmeal [karbo, 1x] + Tilapia Fish [lauk, 2x] + Applesauce [buah/sayur, 1x]  —  (410 kkal | P 45.2g, L 7.2g, K 45.0g)\n• Snack Pagi: Strawberry Yogurt [selingan, 2x]  —  (190 kkal | P 8.0g, L 2.0g, K 32.0g)\n• Makan Siang: Quinoa [karbo, 2x] + Mung Beans [lauk, 1x] + Sweet Potato [sayur, 2x]  —  (759 kkal | P 36.0g, L 5.0g, K 145.0g)\n• Snack Sore: Ajwa Dates [selingan, 1x]  —  (277 kkal | P 2.0g, L 0.0g, K 75.0g)\n• Makan Malam: Strained Rice Porridge [karbo, 1x] + Edamame [lauk, 1x] + Pureed Spinach Soup [sayur, 1x]  —  (296 kkal | P 17.0g, L 7.5g, K 44.0g)\nPelengkap opsional (di luar target kalori): Honey, Almonds, Extra Virgin Olive Oil"
  },
  {
    "kode": "U-05",
    "grup": "UMUM",
    "judul": "[U-05] UMUM — 3b. Pantangan Saja (Diabetes & Kolesterol Tinggi)",
    "deskripsi": "Kategori: UMUM | Variasi: 3b. Pantangan Saja (Diabetes & Kolesterol Tinggi)\nProfil Pasien: Dewasa Overweight (L, 54 th, 80 kg/169 cm, BMI 28.0)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: diabetes, kolesterol tinggi (terfilter engine: kolesterol, manis)\nTarget Harian: 1950 kkal (P 97.5g / L 65.0g / K 243.8g)\nTotal Aktual Menu: 1843 kkal (94.5%) — P 116.6g / L 23.1g / K 298.0g | Kandidat aman: 53/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Quinoa [karbo, 2x] + Lentils [lauk, 1x] + Banana [buah/sayur, 1x]  —  (445 kkal | P 18.0g, L 4.0g, K 85.0g)\n• Snack Pagi: Strawberry Yogurt [selingan, 2x]  —  (190 kkal | P 8.0g, L 2.0g, K 32.0g)\n• Makan Siang: Oatmeal [karbo, 2x] + Fresh Chicken Breast [lauk, 1x] + Sweet Potato [sayur, 2x]  —  (637 kkal | P 45.0g, L 10.0g, K 94.0g)\n• Snack Sore: Applesauce [selingan, 3x]  —  (204 kkal | P 0.6g, L 0.6g, K 54.0g)\n• Makan Malam: Strained Rice Porridge [karbo, 1x] + Tilapia Fish [lauk, 2x] + Pureed Spinach Soup [sayur, 1x]  —  (367 kkal | P 45.0g, L 6.5g, K 33.0g)\nPelengkap opsional (di luar target kalori): Almonds, Extra Virgin Olive Oil, Red Onion"
  },
  {
    "kode": "U-06",
    "grup": "UMUM",
    "judul": "[U-06] UMUM — 4. Alergi + Pantangan (Keduanya)",
    "deskripsi": "Kategori: UMUM | Variasi: 4. Alergi + Pantangan (Keduanya)\nProfil Pasien: Dewasa Obese (L, 48 th, 88 kg/170 cm, BMI 30.4)\nInput Alergi: kacang, telur (terfilter engine: kacang, polong, telur)\nInput Pantangan: hipertensi, kolesterol tinggi, makanan manis (terfilter engine: kolesterol, manis, rendah_garam)\nTarget Harian: 1850 kkal (P 92.5g / L 61.7g / K 231.2g)\nTotal Aktual Menu: 1783 kkal (96.4%) — P 123.1g / L 25.4g / K 271.0g | Kandidat aman: 48/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Whole Wheat Bread [karbo, 3x] + Edamame [lauk, 1x] + Fresh Apple Juice [buah/sayur, 2x]  —  (481 kkal | P 24.6g, L 8.4g, K 81.0g)\n• Snack Pagi: Strawberry Yogurt [selingan, 2x]  —  (190 kkal | P 8.0g, L 2.0g, K 32.0g)\n• Makan Siang: Quinoa [karbo, 2x] + Fresh Chicken Breast [lauk, 1x] + Sweet Potato [sayur, 2x]  —  (577 kkal | P 43.0g, L 8.0g, K 82.0g)\n• Snack Sore: Banana [selingan, 2x]  —  (178 kkal | P 2.0g, L 0.0g, K 46.0g)\n• Makan Malam: Organic Brown Rice [karbo, 1x] + Tilapia Fish [lauk, 2x] + Pureed Spinach Soup [sayur, 1x]  —  (357 kkal | P 45.5g, L 7.0g, K 30.0g)\nPelengkap opsional (di luar target kalori): Extra Virgin Olive Oil, Red Onion, Avocado"
  },
  {
    "kode": "H-01",
    "grup": "IBU_HAMIL",
    "judul": "[H-01] IBU_HAMIL — 1. Tanpa Alergi & Tanpa Pantangan (Trimester 1)",
    "deskripsi": "Kategori: IBU_HAMIL | Variasi: 1. Tanpa Alergi & Tanpa Pantangan (Trimester 1)\nProfil Pasien: Ibu Hamil 10 minggu (P, 27 th, 56 kg/160 cm, Normal)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 2100 kkal (P 105.0g / L 70.0g / K 262.5g)\nTotal Aktual Menu: 2556 kkal (121.7%) — P 120.0g / L 33.0g / K 462.0g | Kandidat aman: 60/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Oatmeal [karbo, 2x] + Lentils [lauk, 2x] + Banana [buah/sayur, 1x]  —  (621 kkal | P 29.0g, L 6.0g, K 117.0g)\n• Snack Pagi: Ajwa Dates [selingan, 1x]  —  (277 kkal | P 2.0g, L 0.0g, K 75.0g)\n• Makan Siang: Quinoa [karbo, 3x] + Kidney Beans [lauk, 1x] + Sweet Potato [sayur, 2x]  —  (865 kkal | P 40.0g, L 7.0g, K 163.0g)\n• Snack Sore: Baked Potato Chips [selingan, 1x]  —  (400 kkal | P 4.0g, L 14.0g, K 65.0g)\n• Makan Malam: Whole Wheat Bread [karbo, 2x] + Fresh Chicken Breast [lauk, 1x] + Broccoli [sayur, 2x]  —  (393 kkal | P 45.0g, L 6.0g, K 42.0g)\nPelengkap opsional (di luar target kalori): Honey, Almonds, Extra Virgin Olive Oil"
  },
  {
    "kode": "H-02",
    "grup": "IBU_HAMIL",
    "judul": "[H-02] IBU_HAMIL — 2. Alergi Saja (Trimester 3)",
    "deskripsi": "Kategori: IBU_HAMIL | Variasi: 2. Alergi Saja (Trimester 3)\nProfil Pasien: Ibu Hamil 32 minggu (P, 28 th, 68 kg/162 cm, Overweight)\nInput Alergi: seafood, susu (terfilter engine: cumi, ikan, kepiting, kerang, lobster, susu, udang)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 2450 kkal (P 122.5g / L 81.7g / K 306.2g)\nTotal Aktual Menu: 2732 kkal (111.5%) — P 154.0g / L 51.0g / K 427.0g | Kandidat aman: 52/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Oatmeal [karbo, 2x] + Lentils [lauk, 2x] + Banana [buah/sayur, 1x]  —  (621 kkal | P 29.0g, L 6.0g, K 117.0g)\n• Snack Pagi: Ajwa Dates [selingan, 1x]  —  (277 kkal | P 2.0g, L 0.0g, K 75.0g)\n• Makan Siang: Quinoa [karbo, 3x] + Fresh Chicken Breast [lauk, 2x] + Sweet Potato [sayur, 2x]  —  (862 kkal | P 78.0g, L 14.0g, K 103.0g)\n• Snack Sore: Baked Potato Chips [selingan, 1x]  —  (400 kkal | P 4.0g, L 14.0g, K 65.0g)\n• Makan Malam: Organic Brown Rice [karbo, 2x] + Lean Beef Mince [lauk, 1x] + Broccoli [sayur, 3x]  —  (572 kkal | P 41.0g, L 17.0g, K 67.0g)\nPelengkap opsional (di luar target kalori): Honey, Almonds, Extra Virgin Olive Oil"
  },
  {
    "kode": "H-03",
    "grup": "IBU_HAMIL",
    "judul": "[H-03] IBU_HAMIL — 3. Pantangan Saja (Trimester 2)",
    "deskripsi": "Kategori: IBU_HAMIL | Variasi: 3. Pantangan Saja (Trimester 2)\nProfil Pasien: Ibu Hamil 20 minggu (P, 30 th, 64 kg/158 cm, Overweight)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: pedas, makanan manis, hipertensi (terfilter engine: manis, pedas, rendah_garam)\nTarget Harian: 2300 kkal (P 115.0g / L 76.7g / K 287.5g)\nTotal Aktual Menu: 2650 kkal (115.2%) — P 146.0g / L 36.0g / K 447.0g | Kandidat aman: 54/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Oatmeal [karbo, 2x] + Lentils [lauk, 2x] + Banana [buah/sayur, 1x]  —  (621 kkal | P 29.0g, L 6.0g, K 117.0g)\n• Snack Pagi: Strawberry Yogurt [selingan, 2x]  —  (190 kkal | P 8.0g, L 2.0g, K 32.0g)\n• Makan Siang: Whole Wheat Bread [karbo, 5x] + Kidney Beans [lauk, 1x] + Sweet Potato [sayur, 2x]  —  (905 kkal | P 48.0g, L 6.0g, K 170.0g)\n• Snack Sore: Baked Potato Chips [selingan, 1x]  —  (400 kkal | P 4.0g, L 14.0g, K 65.0g)\n• Makan Malam: Quinoa [karbo, 2x] + Tilapia Fish [lauk, 2x] + Broccoli [sayur, 3x]  —  (534 kkal | P 57.0g, L 8.0g, K 63.0g)\nPelengkap opsional (di luar target kalori): Almonds, Extra Virgin Olive Oil, Red Onion"
  },
  {
    "kode": "H-04",
    "grup": "IBU_HAMIL",
    "judul": "[H-04] IBU_HAMIL — 4. Alergi + Pantangan (Trimester 2, Underweight)",
    "deskripsi": "Kategori: IBU_HAMIL | Variasi: 4. Alergi + Pantangan (Trimester 2, Underweight)\nProfil Pasien: Ibu Hamil 24 minggu (P, 24 th, 46 kg/160 cm, Underweight)\nInput Alergi: telur, kacang (terfilter engine: kacang, polong, telur)\nInput Pantangan: maag, gorengan (terfilter engine: gorengan, maag)\nTarget Harian: 2400 kkal (P 120.0g / L 80.0g / K 300.0g)\nTotal Aktual Menu: 2570 kkal (107.1%) — P 161.0g / L 46.0g / K 401.0g | Kandidat aman: 40/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Oatmeal [karbo, 2x] + Edamame [lauk, 2x] + Banana [buah/sayur, 1x]  —  (631 kkal | P 35.0g, L 16.0g, K 99.0g)\n• Snack Pagi: Ajwa Dates [selingan, 1x]  —  (277 kkal | P 2.0g, L 0.0g, K 75.0g)\n• Makan Siang: Quinoa [karbo, 3x] + Fresh Chicken Breast [lauk, 2x] + Sweet Potato [sayur, 2x]  —  (862 kkal | P 78.0g, L 14.0g, K 103.0g)\n• Snack Sore: Strawberry Yogurt [selingan, 3x]  —  (285 kkal | P 12.0g, L 3.0g, K 48.0g)\n• Makan Malam: Organic Brown Rice [karbo, 2x] + Tempeh [lauk, 1x] + Broccoli [sayur, 3x]  —  (515 kkal | P 34.0g, L 13.0g, K 76.0g)\nPelengkap opsional (di luar target kalori): Honey, Palm Sugar, Avocado"
  },
  {
    "kode": "B-01",
    "grup": "ANAK_BALITA",
    "judul": "[B-01] ANAK_BALITA — 1a. Tanpa Alergi & Tanpa Pantangan (MPASI 8 bln)",
    "deskripsi": "Kategori: ANAK_BALITA | Variasi: 1a. Tanpa Alergi & Tanpa Pantangan (MPASI 8 bln)\nProfil Pasien: Bayi 8 bulan (P, 8.2 kg/70 cm, Gizi Baik, HAZ -0.3, WHZ 0.1)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 700 kkal (P 26.2g / L 27.2g / K 87.5g)\nTotal Aktual Menu: 735 kkal (105.0%) — P 35.8g / L 11.0g / K 122.0g | Kandidat aman: 16/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Air Tajin Broth [karbo, 2x] + Greek Yogurt [lauk, 1x] + Strained Tomato Juice [buah/sayur, 1x]  —  (184 kkal | P 13.0g, L 0.6g, K 31.0g)\n• Snack Pagi: Low Fat Milk [selingan, 2x]  —  (84 kkal | P 6.0g, L 2.0g, K 10.0g)\n• Makan Siang: Strained Rice Porridge [karbo, 1x] + Pureed Tofu Soup [lauk, 1x] + Mashed Pumpkin Puree [sayur, 1x]  —  (285 kkal | P 12.3g, L 6.0g, K 44.0g)\n• Snack Sore: Fresh Apple Juice [selingan, 1x]  —  (60 kkal | P 0.3g, L 0.2g, K 14.0g)\n• Makan Malam: Soy Milk [lauk, 1x] + Applesauce [buah, 1x]  —  (122 kkal | P 4.2g, L 2.2g, K 23.0g)\nPelengkap opsional (di luar target kalori): Extra Virgin Olive Oil, Red Onion, Avocado"
  },
  {
    "kode": "B-02",
    "grup": "ANAK_BALITA",
    "judul": "[B-02] ANAK_BALITA — 1b. Tanpa Alergi & Tanpa Pantangan (Balita 24 bln)",
    "deskripsi": "Kategori: ANAK_BALITA | Variasi: 1b. Tanpa Alergi & Tanpa Pantangan (Balita 24 bln)\nProfil Pasien: Balita 24 bulan (L, 12.2 kg/87 cm, Gizi Baik, HAZ -0.2, WHZ 0.0)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 1000 kkal (P 37.5g / L 38.9g / K 125.0g)\nTotal Aktual Menu: 1114 kkal (111.4%) — P 98.0g / L 11.9g / K 152.0g | Kandidat aman: 56/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Strained Rice Porridge [karbo, 1x] + Tilapia Fish [lauk, 1x] + Oranges [buah/sayur, 1x]  —  (259 kkal | P 23.5g, L 2.5g, K 38.0g)\n• Snack Pagi: Greek Yogurt [selingan, 2x]  —  (118 kkal | P 20.0g, L 0.0g, K 8.0g)\n• Makan Siang: Quinoa [karbo, 1x] + Fresh Chicken Breast [lauk, 1x] + Sweet Potato [sayur, 1x]  —  (371 kkal | P 37.0g, L 6.0g, K 41.0g)\n• Snack Sore: Strawberry Yogurt [selingan, 1x]  —  (95 kkal | P 4.0g, L 1.0g, K 16.0g)\n• Makan Malam: Air Tajin Broth [karbo, 2x] + Lentils [lauk, 1x] + Pureed Spinach Soup [sayur, 1x]  —  (271 kkal | P 13.5g, L 2.4g, K 49.0g)\nPelengkap opsional (di luar target kalori): Honey, Extra Virgin Olive Oil, Palm Sugar"
  },
  {
    "kode": "B-03",
    "grup": "ANAK_BALITA",
    "judul": "[B-03] ANAK_BALITA — 2. Alergi Saja (Usia 18 bln)",
    "deskripsi": "Kategori: ANAK_BALITA | Variasi: 2. Alergi Saja (Usia 18 bln)\nProfil Pasien: Balita 18 bulan (P, 10.5 kg/80 cm, Gizi Baik, HAZ -0.4, WHZ 0.0)\nInput Alergi: telur, susu (terfilter engine: susu, telur)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 900 kkal (P 33.8g / L 35.0g / K 112.5g)\nTotal Aktual Menu: 1071 kkal (119.0%) — P 61.0g / L 14.4g / K 188.0g | Kandidat aman: 48/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Oatmeal [karbo, 1x] + Lentils [lauk, 1x] + Oranges [buah/sayur, 1x]  —  (309 kkal | P 15.0g, L 3.0g, K 59.0g)\n• Snack Pagi: Fuji Apples [selingan, 2x]  —  (104 kkal | P 0.0g, L 0.0g, K 28.0g)\n• Makan Siang: Whole Wheat Bread [karbo, 2x] + Edamame [lauk, 1x] + Sweet Potato [sayur, 1x]  —  (367 kkal | P 22.0g, L 7.0g, K 59.0g)\n• Snack Sore: Dragon Fruit [selingan, 2x]  —  (120 kkal | P 2.0g, L 2.0g, K 26.0g)\n• Makan Malam: Air Tajin Broth [karbo, 1x] + Tilapia Fish [lauk, 1x] + Strained Tomato Juice [sayur, 1x]  —  (171 kkal | P 22.0g, L 2.4g, K 16.0g)\nPelengkap opsional (di luar target kalori): Extra Virgin Olive Oil, Red Onion, Avocado"
  },
  {
    "kode": "B-04",
    "grup": "ANAK_BALITA",
    "judul": "[B-04] ANAK_BALITA — 3. Pantangan Saja (Usia 48 bln, Gizi Lebih)",
    "deskripsi": "Kategori: ANAK_BALITA | Variasi: 3. Pantangan Saja (Usia 48 bln, Gizi Lebih)\nProfil Pasien: Balita 48 bulan (P, 21.5 kg/102 cm, Gizi Lebih, HAZ 0.2, WHZ 2.3)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: makanan manis, rendah garam (terfilter engine: manis, rendah_garam)\nTarget Harian: 1300 kkal (P 48.8g / L 50.6g / K 162.5g)\nTotal Aktual Menu: 1170 kkal (90.0%) — P 82.5g / L 13.5g / K 185.0g | Kandidat aman: 51/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Strained Rice Porridge [karbo, 1x] + Lentils [lauk, 1x] + Oranges [buah/sayur, 2x]  —  (322 kkal | P 13.5g, L 0.5g, K 70.0g)\n• Snack Pagi: Strawberry Yogurt [selingan, 1x]  —  (95 kkal | P 4.0g, L 1.0g, K 16.0g)\n• Makan Siang: Oatmeal [karbo, 1x] + Edamame [lauk, 1x] + Sweet Potato [sayur, 1x]  —  (357 kkal | P 19.0g, L 8.0g, K 58.0g)\n• Snack Sore: Greek Yogurt [selingan, 2x]  —  (118 kkal | P 20.0g, L 0.0g, K 8.0g)\n• Makan Malam: Quinoa [karbo, 1x] + Tilapia Fish [lauk, 1x] + Red Bell Pepper [sayur, 2x]  —  (278 kkal | P 26.0g, L 4.0g, K 33.0g)\nPelengkap opsional (di luar target kalori): Extra Virgin Olive Oil, Red Onion, Avocado"
  },
  {
    "kode": "B-05",
    "grup": "ANAK_BALITA",
    "judul": "[B-05] ANAK_BALITA — 4. Alergi + Pantangan (Usia 36 bln, Stunting)",
    "deskripsi": "Kategori: ANAK_BALITA | Variasi: 4. Alergi + Pantangan (Usia 36 bln, Stunting)\nProfil Pasien: Balita 36 bulan Stunting (L, 11.8 kg/87 cm, Gizi Kurang, HAZ -2.5, WHZ -1.3)\nInput Alergi: ikan, kacang (terfilter engine: ikan, kacang, polong)\nInput Pantangan: pedas, makanan manis (terfilter engine: manis, pedas)\nTarget Harian: 1150 kkal (P 43.1g / L 44.7g / K 143.8g)\nTotal Aktual Menu: 1175 kkal (102.2%) — P 91.0g / L 19.4g / K 164.0g | Kandidat aman: 45/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Quinoa [karbo, 1x] + Edamame [lauk, 1x] + Oranges [buah/sayur, 1x]  —  (284 kkal | P 17.0g, L 7.0g, K 44.0g)\n• Snack Pagi: Strawberry Yogurt [selingan, 1x]  —  (95 kkal | P 4.0g, L 1.0g, K 16.0g)\n• Makan Siang: Organic Brown Rice [karbo, 2x] + Fresh Chicken Breast [lauk, 1x] + Sweet Potato [sayur, 1x]  —  (471 kkal | P 39.0g, L 6.0g, K 66.0g)\n• Snack Sore: Greek Yogurt [selingan, 2x]  —  (118 kkal | P 20.0g, L 0.0g, K 8.0g)\n• Makan Malam: Air Tajin Broth [karbo, 2x] + Tofu [lauk, 1x] + Red Bell Pepper [sayur, 1x]  —  (207 kkal | P 11.0g, L 5.4g, K 30.0g)\nPelengkap opsional (di luar target kalori): Extra Virgin Olive Oil, Red Onion, Avocado"
  },
  {
    "kode": "P-01",
    "grup": "PASCA_OPERASI",
    "judul": "[P-01] PASCA_OPERASI — 1a. Tanpa Alergi & Tanpa Pantangan (Diet Cair — Saluran Cerna)",
    "deskripsi": "Kategori: PASCA_OPERASI | Variasi: 1a. Tanpa Alergi & Tanpa Pantangan (Diet Cair — Saluran Cerna)\nProfil Pasien: Pasca Operasi Saluran Cerna — Diet Cair (L, 45 th, 70 kg/172 cm, Normal)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 1500 kkal (P 93.8g / L 41.7g / K 187.5g)\nTotal Aktual Menu: 1121 kkal (74.7%) — P 88.3g / L 21.1g / K 147.5g | Kandidat aman: 8/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Air Tajin Broth [karbo, 3x] + Soy Milk [lauk, 2x] + Fresh Apple Juice [buah/sayur, 1x]  —  (318 kkal | P 11.3g, L 4.8g, K 57.0g)\n• Snack Pagi: Low Fat Milk [selingan, 4x]  —  (168 kkal | P 12.0g, L 4.0g, K 20.0g)\n• Makan Siang: Strained Tomato Juice [sayur, 9x] + Chicken Broth [lauk, 5x] + Clear Vegetable Broth [sayur, 5x]  —  (500 kkal | P 44.0g, L 7.8g, K 67.5g)\n• Snack Sore: (Kosong — kandidat tekstur habis)\n• Makan Malam: Beef Bone Broth [lauk, 3x]  —  (135 kkal | P 21.0g, L 4.5g, K 3.0g)\nPelengkap opsional (di luar target kalori): -\nPeringatan sistem: Menu ini baru memenuhi sekitar 75% target energi harian dan sesi snack sore belum terisi, karena hanya 8 produk di katalog yang sesuai tekstur diet cair. Lengkapi asupan sesuai arahan dokter atau ahli gizi."
  },
  {
    "kode": "P-02",
    "grup": "PASCA_OPERASI",
    "judul": "[P-02] PASCA_OPERASI — 1b. Tanpa Alergi & Tanpa Pantangan (Diet Saring — Ortopedi)",
    "deskripsi": "Kategori: PASCA_OPERASI | Variasi: 1b. Tanpa Alergi & Tanpa Pantangan (Diet Saring — Ortopedi)\nProfil Pasien: Pasca Operasi Ortopedi — Diet Saring (P, 52 th, 72 kg/160 cm, Overweight)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 1600 kkal (P 100.0g / L 44.4g / K 200.0g)\nTotal Aktual Menu: 1754 kkal (109.6%) — P 125.3g / L 31.3g / K 234.0g | Kandidat aman: 17/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Strained Rice Porridge [karbo, 2x] + Soy Milk [lauk, 3x] + Fresh Apple Juice [buah/sayur, 1x]  —  (462 kkal | P 17.3g, L 7.2g, K 81.0g)\n• Snack Pagi: Greek Yogurt [selingan, 3x]  —  (177 kkal | P 30.0g, L 0.0g, K 12.0g)\n• Makan Siang: Air Tajin Broth [karbo, 5x] + Pureed Chicken Soup [lauk, 2x] + Pureed Spinach Soup [sayur, 2x]  —  (620 kkal | P 38.0g, L 13.0g, K 85.0g)\n• Snack Sore: Strawberry Yogurt [selingan, 2x]  —  (190 kkal | P 8.0g, L 2.0g, K 32.0g)\n• Makan Malam: Pureed Tofu Soup [lauk, 1x] + Beef Bone Broth [lauk, 3x] + Strained Tomato Juice [sayur, 3x]  —  (305 kkal | P 32.0g, L 9.1g, K 24.0g)\nPelengkap opsional (di luar target kalori): -"
  },
  {
    "kode": "P-03",
    "grup": "PASCA_OPERASI",
    "judul": "[P-03] PASCA_OPERASI — 2. Alergi Saja (Diet Lunak — Caesar/SC)",
    "deskripsi": "Kategori: PASCA_OPERASI | Variasi: 2. Alergi Saja (Diet Lunak — Caesar/SC)\nProfil Pasien: Pasca Operasi Caesar/SC — Diet Lunak (P, 29 th, 62 kg/158 cm, Normal)\nInput Alergi: telur, seafood (terfilter engine: cumi, ikan, kepiting, kerang, lobster, telur, udang)\nInput Pantangan: Tidak ada (-) (terfilter engine: -)\nTarget Harian: 2000 kkal (P 125.0g / L 55.6g / K 250.0g)\nTotal Aktual Menu: 2258 kkal (112.9%) — P 111.0g / L 24.0g / K 423.0g | Kandidat aman: 30/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Oatmeal [karbo, 2x] + Kidney Beans [lauk, 1x] + Pureed Spinach Soup [buah/sayur, 2x]  —  (743 kkal | P 39.0g, L 11.0g, K 128.0g)\n• Snack Pagi: Strawberry Yogurt [selingan, 2x]  —  (190 kkal | P 8.0g, L 2.0g, K 32.0g)\n• Makan Siang: Organic Brown Rice [karbo, 3x] + Mung Beans [lauk, 1x] + Mustard Greens [sayur, 11x]  —  (820 kkal | P 44.0g, L 4.0g, K 165.0g)\n• Snack Sore: Banana [selingan, 2x]  —  (178 kkal | P 2.0g, L 0.0g, K 46.0g)\n• Makan Malam: Quinoa [karbo, 1x] + Edamame [lauk, 1x] + Sweet Potato [sayur, 1x]  —  (327 kkal | P 18.0g, L 7.0g, K 52.0g)\nPelengkap opsional (di luar target kalori): Avocado"
  },
  {
    "kode": "P-04",
    "grup": "PASCA_OPERASI",
    "judul": "[P-04] PASCA_OPERASI — 3. Pantangan Saja (Diet Biasa — Umum)",
    "deskripsi": "Kategori: PASCA_OPERASI | Variasi: 3. Pantangan Saja (Diet Biasa — Umum)\nProfil Pasien: Pasca Operasi Umum — Diet Biasa (L, 40 th, 76 kg/173 cm, Overweight)\nInput Alergi: Tidak ada (-) (terfilter engine: -)\nInput Pantangan: pedas, gorengan, rendah garam (terfilter engine: gorengan, pedas, rendah_garam)\nTarget Harian: 2100 kkal (P 131.2g / L 58.3g / K 262.5g)\nTotal Aktual Menu: 2094 kkal (99.7%) — P 133.0g / L 45.0g / K 302.0g | Kandidat aman: 51/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Whole Wheat Bread [karbo, 3x] + Salmon Fillet [lauk, 1x] + Mustard Greens [buah/sayur, 8x]  —  (552 kkal | P 42.0g, L 16.0g, K 66.0g)\n• Snack Pagi: Ajwa Dates [selingan, 1x]  —  (277 kkal | P 2.0g, L 0.0g, K 75.0g)\n• Makan Siang: Oatmeal [karbo, 2x] + Lean Beef Mince [lauk, 1x] + Sweet Potato [sayur, 2x]  —  (722 kkal | P 40.0g, L 21.0g, K 94.0g)\n• Snack Sore: Strawberry Yogurt [selingan, 2x]  —  (190 kkal | P 8.0g, L 2.0g, K 32.0g)\n• Makan Malam: Quinoa [karbo, 1x] + Fresh Chicken Breast [lauk, 1x] + Broccoli [sayur, 2x]  —  (353 kkal | P 41.0g, L 6.0g, K 35.0g)\nPelengkap opsional (di luar target kalori): Honey, Palm Sugar, Red Onion"
  },
  {
    "kode": "P-05",
    "grup": "PASCA_OPERASI",
    "judul": "[P-05] PASCA_OPERASI — 4. Alergi + Pantangan (Diet Lunak — Saluran Cerna)",
    "deskripsi": "Kategori: PASCA_OPERASI | Variasi: 4. Alergi + Pantangan (Diet Lunak — Saluran Cerna)\nProfil Pasien: Pasca Operasi Saluran Cerna — Diet Lunak (L, 35 th, 68 kg/174 cm, Normal)\nInput Alergi: susu, kedelai (terfilter engine: kedelai, susu)\nInput Pantangan: rendah lemak, maag (terfilter engine: maag, rendah_lemak)\nTarget Harian: 1700 kkal (P 106.2g / L 47.2g / K 212.5g)\nTotal Aktual Menu: 1983 kkal (116.6%) — P 118.4g / L 16.4g / K 360.0g | Kandidat aman: 23/60 produk\n\nPASANGAN OUTPUT MAKANAN (5 SESI):\n• Sarapan (Pagi): Oatmeal [karbo, 1x] + Tilapia Fish [lauk, 2x] + Mustard Greens [buah/sayur, 7x]  —  (433 kkal | P 52.0g, L 7.0g, K 48.0g)\n• Snack Pagi: Banana [selingan, 2x]  —  (178 kkal | P 2.0g, L 0.0g, K 46.0g)\n• Makan Siang: Strained Rice Porridge [karbo, 2x] + Kidney Beans [lauk, 1x] + Pureed Spinach Soup [sayur, 2x]  —  (683 kkal | P 34.0g, L 6.0g, K 126.0g)\n• Snack Sore: Applesauce [selingan, 2x]  —  (136 kkal | P 0.4g, L 0.4g, K 36.0g)\n• Makan Malam: Quinoa [karbo, 1x] + Mung Beans [lauk, 1x] + Sweet Potato [sayur, 1x]  —  (553 kkal | P 30.0g, L 3.0g, K 104.0g)\nPelengkap opsional (di luar target kalori): -"
  }
];

  for (var s = 0; s < SECTIONS.length; s++) {
    var grupCode = SECTIONS[s][0];
    var secTitle = SECTIONS[s][1];
    var secDesc  = SECTIONS[s][2];

    form.addPageBreakItem()
      .setTitle(secTitle)
      .setHelpText(secDesc);

    for (var i = 0; i < CASES.length; i++) {
      var c = CASES[i];
      if (c.grup !== grupCode) continue;

      // Kartu detail kasus (Profil + Alergi/Pantangan + Pasangan 5 Sesi + Gizi)
      form.addSectionHeaderItem()
        .setTitle(c.judul)
        .setHelpText(c.deskripsi);

      // Pertanyaan 1: Keamanan
      form.addMultipleChoiceItem()
        .setTitle("[" + c.kode + "] Keamanan terhadap alergi, pantangan, dan kondisi pasien")
        .setChoiceValues([
          "Aman (0 pelanggaran)",
          "Perlu perhatian",
          "Tidak aman (ada bahan yang seharusnya diblokir)"
        ])
        .setRequired(true);

      // Pertanyaan 2: Kesesuaian (Sudah sesuai / Belum sesuai)
      form.addMultipleChoiceItem()
        .setTitle("[" + c.kode + "] Kesesuaian pasangan output makanan & porsi gizi")
        .setChoiceValues([
          "Sudah sesuai",
          "Belum sesuai"
        ])
        .setRequired(true);

      // Pertanyaan 3: Rekomendasi Perbaikan
      form.addParagraphTextItem()
        .setTitle("[" + c.kode + "] Rekomendasi perbaikan")
        .setHelpText(
          "Isi kolom ini jika memilih 'Belum sesuai' (atau jika ada catatan khusus): sebutkan bahan pengganti, penyesuaian porsi, atau aturan gizi yang disarankan."
        )
        .setRequired(false);
    }
  }

  // ==========================================================================
  // BAGIAN PENUTUP: MASUKAN UMUM
  // ==========================================================================
  form.addPageBreakItem()
    .setTitle("Penutup — Masukan Umum untuk NutriScale AI")
    .setHelpText("Saran keseluruhan terhadap katalog produk Supabase (60 produk aktif) dan aturan penyusunan menu.");

  form.addParagraphTextItem()
    .setTitle("Masukan umum / prioritas perbaikan katalog makanan atau aturan klinis NutriScale")
    .setHelpText("Contoh: produk diet cair yang perlu ditambahkan, ambang gula untuk diabetes, aturan susu untuk bayi <12 bulan, atau batas maksimal porsi sayur.")
    .setRequired(false);

  Logger.log("=================================================================");
  Logger.log("BERHASIL MEMBUAT GOOGLE FORM KONSULTASI STAKEHOLDER NUTRISCALE!");
  Logger.log("Link Isi Form (untuk Stakeholder) : " + form.getPublishedUrl());
  Logger.log("Link Edit Form (untuk Anda)       : " + form.getEditUrl());
  Logger.log("Link Google Sheets Rekap Jawaban  : " + ss.getUrl());
  Logger.log("=================================================================");
}
