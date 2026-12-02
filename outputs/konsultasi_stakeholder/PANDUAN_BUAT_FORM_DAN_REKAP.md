# Panduan Membuat Google Form & Menggunakan Paket Evidence Konsultasi Stakeholder NutriScale

Seluruh file paket konsultasi tersimpan di folder `outputs/konsultasi_stakeholder/`:

| File | Fungsi |
| :--- | :--- |
| `buat_google_form_konsultasi_nutriscale.gs` | Skrip Google Apps Script untuk membuat Google Form (20 kasus + 4 bagian kategori) & Google Sheets rekap jawaban secara otomatis. |
| `Evidence_Pasangan_Menu_Konsultasi_NutriScale.pdf` | Dokumen evidence resmi (PDF landscape) berisi matriks 20 kasus, detail pasangan menu 5 sesi + gizi, poin diskusi klinis, dan lembar pengesahan stakeholder. |
| `evidence_output_engine_20_kasus.json` | Bukti rekaman mentah (*machine-verifiable*) input profil + output aktual NutriScale AI Engine beserta timestamp & commit hash. |
| `evidence_ringkasan_20_kasus.csv` | Tabel ringkasan 20 kasus (UTF-8 BOM, siap dibuka di Excel/Google Sheets) dengan kolom siap rekap hasil validasi stakeholder. |

---

## Cara Membuat Google Form Otomatis (~1 Menit)

1. Buka [https://script.new](https://script.new) dan login menggunakan akun Google Anda.
2. Hapus seluruh kode bawaan (`function myFunction() { ... }`) di editor.
3. Buka file `buat_google_form_konsultasi_nutriscale.gs`, lalu **Select All (`Ctrl+A`) → Copy (`Ctrl+C`) → Paste (`Ctrl+V`)** ke editor Apps Script.
4. Tekan **`Ctrl+S`** untuk menyimpan dan beri nama proyek (mis. `Form Konsultasi NutriScale`).
5. Pastikan fungsi yang terpilih di toolbar atas adalah **`buatFormKonsultasiNutriScale`**, lalu klik **Run (Jalankan)**.
6. Saat muncul dialog izin (*Authorization required*):
   - Klik **Review Permissions** → pilih akun Google Anda.
   - Jika muncul peringatan *Google hasn't verified this app*, klik **Advanced** → **Go to Form Konsultasi NutriScale (unsafe)** → **Allow** (ini aman karena skrip berjalan murni di akun Google Anda sendiri).
7. Setelah selesai (~5–10 detik), lihat **Execution Log** di bagian bawah editor. Akan muncul 3 link langsung:
   - **Link Isi Form (untuk Stakeholder)** — bagikan ke ahli gizi / stakeholder.
   - **Link Edit Form** — untuk mengecek tampilan atau menambah logo/header jika perlu.
   - **Link Google Sheets Rekap Jawaban** — otomatis terhubung dengan Google Form untuk bukti (*evidence*) hasil konsultasi.

---

## Struktur Evaluasi di Google Form

Setiap kasus dari ke-20 variasi (`U-01` s.d. `P-05`) menampilkan **Kartu Detail Kasus** (Kategori, Profil, Input Alergi/Pantangan + Filter Aktif Engine, Target vs Aktual Harian, dan Pasangan Output 5 Sesi + Gizi), diikuti 3 pertanyaan standar:

1. **Keamanan terhadap alergi, pantangan, dan kondisi pasien** *(Wajib)*:
   - `Aman (0 pelanggaran)`
   - `Perlu perhatian`
   - `Tidak aman (ada bahan yang seharusnya diblokir)`
2. **Kesesuaian pasangan output makanan & porsi gizi** *(Wajib)*:
   - `Sudah sesuai`
   - `Belum sesuai`
3. **Rekomendasi perbaikan** *(Teks Paragraf)*:
   - Diisi apabila memilih `Belum sesuai` (atau jika ada catatan bahan pengganti / porsi / aturan medis).

---

## Cara Mengarsipkan Evidence Setelah Konsultasi

1. Setelah stakeholder mengisi Google Form, buka **Google Sheets Rekap Jawaban** → *File → Download → CSV / PDF*.
2. Simpan bersama `Evidence_Pasangan_Menu_Konsultasi_NutriScale.pdf` dan `evidence_output_engine_20_kasus.json` sebagai bukti lengkap (*input → output aktual AI → hasil validasi stakeholder*).
3. Jika konsultasi dilakukan tatap muka / Zoom, halaman terakhir PDF juga menyediakan **Lembar Pengesahan / Berita Acara** yang dapat ditandatangani.
