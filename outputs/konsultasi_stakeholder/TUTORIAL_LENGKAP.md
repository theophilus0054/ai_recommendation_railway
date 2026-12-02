# Tutorial Pengerjaan — Pembuatan Google Form & Pengumpulan Evidence Konsultasi Stakeholder NutriScale

Panduan ini disusun agar kamu bisa langsung membuat **Google Form Konsultasi Stakeholder (20 variasi kasus)** secara otomatis dalam waktu **±2 menit**, menjalankannya ke stakeholder/ahli gizi, dan mengarsipkan seluruh **evidence** dengan rapi.

---

## 1. Isi Paket ZIP Ini

Setelah mengekstrak ZIP, kamu akan menemukan struktur berikut:

```text
Paket_Konsultasi_Stakeholder_NutriScale/
├── TUTORIAL_LENGKAP.md                                   ← Panduan ini (baca dulu)
├── 01_google_form_script/
│   └── buat_google_form_konsultasi_nutriscale.gs         ← Skrip otomatis pembuat Google Form + Sheets
├── 02_evidence_konsultasi/
│   ├── Evidence_Pasangan_Menu_Konsultasi_NutriScale.pdf  ← PDF resmi 12 halaman (matriks, 20 kasus, pengesahan)
│   ├── evidence_output_engine_20_kasus.json              ← Rekaman mentah input & output aktual AI Engine
│   └── evidence_ringkasan_20_kasus.csv                   ← Tabel ringkasan 20 kasus (siap buka di Excel/Sheets)
└── 03_katalog_makanan_referensi/
    ├── Data_Makanan_Supabase_Per_Kategori_Gizi.pdf       ← Katalog lengkap 64 produk Supabase + gizi
    └── Data_Makanan_Training_Per_Kategori_Gizi.pdf       ← Katalog lengkap 5.983 makanan training + gizi
```

---

## 2. Tahap 1 — Membuat Google Form Otomatis (~2 Menit)

Kamu **tidak perlu** mengetik 20 kasus satu per satu secara manual. Skrip `.gs` di dalam folder `01_google_form_script/` akan membuat seluruh Google Form **sekaligus** menautkan Google Sheets untuk rekap jawaban secara otomatis.

### Langkah-langkah:
1. Buka browser dan kunjungi **[https://script.new](https://script.new)** (pastikan sudah login dengan akun Google yang ingin menyimpan Google Form & Google Sheets).
2. Di layar editor Google Apps Script, akan ada kode bawaan (`function myFunction() { }`). **Hapus semuanya** (`Ctrl+A` lalu `Backspace`).
3. Buka file `01_google_form_script/buat_google_form_konsultasi_nutriscale.gs` menggunakan Notepad / VS Code / editor teks apa saja.
4. Tekan **`Ctrl+A`** → **`Ctrl+C`** (salin seluruh isi file), lalu **`Ctrl+V`** ke editor Google Apps Script di browser.
5. Simpan proyek dengan menekan **`Ctrl+S`**. Klik judul **"Untitled project"** di kiri atas dan ubah menjadi:
   `Form Konsultasi Stakeholder NutriScale`
6. Pastikan di toolbar atas (di samping tombol *Debug* / *Run*), fungsi yang terpilih adalah:
   **`buatFormKonsultasiNutriScale`**
7. Klik tombol **▶ Run (Jalankan)**.
8. Akan muncul pop-up **Authorization required** (ini normal karena skrip perlu izin membuat Form & Sheets di Google Drive kamu):
   - Klik **Review Permissions** → pilih akun Google kamu.
   - Jika muncul layar *"Google hasn't verified this app"*:
     - Klik **Advanced** (Lanjutan) di kiri bawah.
     - Klik **Go to Form Konsultasi Stakeholder NutriScale (unsafe)**.
     - Klik **Allow (Izinkan)**.
9. Tunggu sekitar **5–10 detik** sampai eksekusi selesai (`Execution completed`).
10. Lihat panel **Execution Log** di bagian bawah layar. Kamu akan melihat 3 tautan penting:
    - **Link Isi Form (untuk Stakeholder)** → tautan ini yang dibagikan ke stakeholder/ahli gizi.
    - **Link Edit Form (untuk Anda)** → untuk mengecek tampilan form atau mengubah tema/warna.
    - **Link Google Sheets Rekap Jawaban** → file spreadsheet yang otomatis terisi setiap kali stakeholder mengirim jawaban.
11. **Simpan ketiga tautan tersebut** (misalnya di catatan proyek/dokumen tim).

---

## 3. Tahap 2 — Pengecekan Form & Pengiriman ke Stakeholder

### A. Cek Cepat Sebelum Dibagikan
Buka **Link Edit Form**, lalu klik ikon **Preview (👁️)** di kanan atas untuk memastikan:
- Bagian 0: Identitas Stakeholder (Nama & Gelar, Profesi/Peran, Instansi, Tanggal Review).
- Bagian 1–4: 4 Kategori berurutan (**UMUM** 6 kasus → **IBU_HAMIL** 4 kasus → **ANAK_BALITA** 5 kasus → **PASCA_OPERASI** 5 kasus).
- Di setiap kasus terdapat 3 pertanyaan:
  1. Keamanan terhadap alergi, pantangan, dan kondisi pasien (`Aman` / `Perlu perhatian` / `Tidak aman`)
  2. Kesesuaian pasangan output makanan & porsi gizi (`Sudah sesuai` / `Belum sesuai`)
  3. **Rekomendasi perbaikan** (*paragraf* — diisi jika memilih `Belum sesuai`)
- Bagian Penutup: Masukan umum untuk NutriScale AI.

*(Tips: Klik tab **Settings** di Google Form jika ingin mengaktifkan "Send responders a copy of their response" atau membatasi 1 respon per akun.)*

### B. Contoh Pesan Pengantar Siap Kirim (WhatsApp / Email)

> Yth. Bapak/Ibu [Nama Stakeholder],
>
> Perkenalkan, kami dari tim pengembang **NutriScale** (sistem rekomendasi rencana makan berbasis AI). Saat ini kami sedang melakukan tahap validasi klinis terhadap pasangan output rekomendasi makanan yang dihasilkan oleh sistem kami untuk 4 kategori kondisi (Umum, Ibu Hamil, Anak Balita, dan Pasca Operasi) beserta variasi alergi dan pantangan medis.
>
> Mohon kesediaan Bapak/Ibu untuk meninjau dan memberikan penilaian melalui tautan Google Form berikut (20 kasus singkat, estimasi ±15 menit):
> **[TEMPEL LINK ISI FORM DI SINI]**
>
> Sebagai referensi tambahan, kami juga melampirkan dokumen ringkasan kasus (`Evidence_Pasangan_Menu_Konsultasi_NutriScale.pdf`) serta katalog bahan makanan yang saat ini tersedia di aplikasi (`Data_Makanan_Supabase_Per_Kategori_Gizi.pdf`).
>
> Masukan dan rekomendasi perbaikan dari Bapak/Ibu sangat berarti bagi peningkatan keamanan dan ketepatan gizi sistem kami. Terima kasih banyak atas waktu dan bantuannya.

### C. Jika Konsultasi Dilakukan Tatap Muka / Zoom
- Lampirkan atau cetak `02_evidence_konsultasi/Evidence_Pasangan_Menu_Konsultasi_NutriScale.pdf`.
- Di halaman terakhir (Halaman 12) sudah tersedia **5 Poin Diskusi Klinis Prioritas** (Diet Cair P-01, Porsi Sayur P-03 s.d. P-05, Ambang Gula Diabetes U-05/U-06, Susu Rendah Lemak MPASI 8 bln B-01, dan Camilan Default) serta **Lembar Pengesahan / Berita Acara** yang bisa ditandatangani langsung.
- Gunakan folder `03_katalog_makanan_referensi/` apabila stakeholder bertanya *"produk makanan apa saja yang tersedia di database aplikasi atau data latih AI?"*.

---

## 4. Tahap 3 — Pengumpulan & Pengarsipan Evidence

Setelah stakeholder selesai mengisi Google Form, kumpulkan bukti (*evidence*) berikut untuk dokumentasi proyek:

1. **Screenshot Bukti Google Form** (minimal 2–3 tangkapan layar):
   - Tampilan awal form & salah satu halaman kasus.
   - Tab **Responses (Jawaban)** di Google Form yang menampilkan grafik ringkasan respon stakeholder.
2. **Export Hasil Jawaban dari Google Sheets**:
   - Buka **Link Google Sheets Rekap Jawaban** (yang dihasilkan skrip).
   - Klik **File → Download → Comma Separated Values (.csv)** dan juga **PDF (.pdf)**.
   - Simpan kedua file tersebut dengan nama jelas, misalnya `Hasil_Validasi_Stakeholder_NutriScale.csv` dan `.pdf`.
3. **Arsipkan Bersama Evidence Output Mesin**:
   - Gabungkan file hasil jawaban stakeholder dengan seluruh file di folder `02_evidence_konsultasi/` (`Evidence_Pasangan_Menu_Konsultasi_NutriScale.pdf`, `evidence_output_engine_20_kasus.json`, dan `evidence_ringkasan_20_kasus.csv`) serta foto/scan Lembar Pengesahan jika ada sesi tatap muka.
4. **Kirim Kembali ke Tim AI**:
   - Kirim file `.csv` hasil jawaban stakeholder ke tim agar semua catatan pada kolom **"Rekomendasi perbaikan"** bisa segera ditindaklanjuti pada aturan filter keamanan (`model.py` / `bahaya.py`) maupun katalog Supabase.

---

## 5. Troubleshooting Singkat

- **Skrip berhenti karena belum diberi izin**: Ulangi klik **Run**, pastikan melewati tahap *Advanced → Go to ... (unsafe) → Allow*.
- **Ingin membuat ulang form**: Cukup jalankan ulang fungsi `buatFormKonsultasiNutriScale` (akan membuat form & spreadsheet baru di Google Drive; form lama bisa dihapus manual di Google Drive).
- **File `.csv` berantakan saat dibuka di Excel**: File `evidence_ringkasan_20_kasus.csv` sudah disimpan dengan format `UTF-8 with BOM`, jadi bisa langsung dibuka di Microsoft Excel. Jika pemisah koma tidak otomatis terpecah (tergantung pengaturan regional Windows), gunakan menu Excel: **Data → From Text/CSV → Delimiter: Comma**.
