# Pj1 RET503 — Deteksi dan Identifikasi Wajah Menggunakan YOLO

**Nama:** Ester Aprilyani Pandiangan  
**NIM:** 4222401026  
**Mata Kuliah:** RET503 — Computer Vision and Deep Learning

## 1. Gambaran Umum Proyek

Proyek praktik ini menguji model deteksi objek YOLO26n pada dataset wajah dengan dua kelas, yaitu **Asra** dan **Ester**. Model memprediksi kotak pembatas (*bounding box*) di sekitar wajah, kemudian memberikan label kelas untuk setiap wajah yang terdeteksi.

Proyek ini merupakan purwarupa pembelajaran dengan ruang lingkup terbatas. Model belum dapat dianggap sebagai sistem pengenalan wajah umum dan belum divalidasi untuk penggunaan nyata atau untuk orang di luar dua subjek yang terdapat dalam dataset.

## 2. Dataset

Dataset sumber berisi 100 gambar yang diambil menggunakan kamera, terdiri dari 50 gambar Asra dan 50 gambar Ester. YuNet digunakan untuk menghasilkan anotasi awal lokasi wajah dalam bentuk *bounding box*. Satu gambar Asra (`Asra_20261001_sesi1_terang_034.png`) tidak berhasil dideteksi secara otomatis, sehingga kotaknya dibuat secara manual.

Anotasi disimpan dalam format YOLO dan diperiksa menggunakan program validasi anotasi proyek. Hasil pemeriksaan yang dijalankan menunjukkan **0 masalah anotasi**.

### Pemetaan kelas

| ID Kelas | Nama Kelas |
|---:|---|
| 0 | Asra |
| 1 | Ester |

### Pembagian dataset

Dataset dibagi secara *stratified* agar jumlah gambar setiap kelas seimbang pada masing-masing bagian.

| Bagian Dataset | Asra | Ester | Total |
|---|---:|---:|---:|
| Pelatihan (*train*) | 35 | 35 | 70 |
| Validasi (*validation*) | 10 | 10 | 20 |
| Pengujian (*test*) | 5 | 5 | 10 |
| **Total** | **50** | **50** | **100** |

Gambar wajah merupakan data pribadi. Oleh karena itu, gambar mentah, hasil pratinjau anotasi, dan berkas bobot model tidak disertakan dalam repositori publik ini. Hasil eksperimen yang dicantumkan di bawah diperoleh secara lokal menggunakan dataset tersebut.

## 3. Konfigurasi Eksperimen

- **Model:** YOLO26n.
- **Pustaka deteksi:** Ultralytics 8.4.250.
- **Python:** 3.11.9.
- **PyTorch:** 2.14.1+cpu.
- **OpenCV:** 5.1.0.
- **Perangkat keras:** CPU Intel Core i7-1260P generasi ke-12. CUDA tidak tersedia, sehingga seluruh eksperimen dijalankan menggunakan CPU.
- **Jumlah epoch:** 10 untuk setiap eksperimen.
- **Ukuran batch:** 4.
- **Seed acak:** 0, dengan pengaturan deterministik diaktifkan pada skrip pelatihan.
- **Ukuran gambar dasar:** 416 piksel.

### Rancangan eksperimen

| Eksperimen | Inisialisasi Model | Perubahan Konfigurasi | Tujuan |
|---|---|---|---|
| **E1 — Pretrained** | Bobot YOLO26n yang telah dilatih pada COCO | Tidak ada; `imgsz=416` | Menjadi hasil dasar (*baseline*) dengan pembelajaran transfer (*transfer learning*). |
| **E2 — Scratch** | Arsitektur YOLO26n dengan bobot awal acak | Tanpa bobot pretrained; `imgsz=416` | Membandingkan pelatihan dari awal tanpa pembelajaran transfer. |
| **E3 — Tuning** | Bobot YOLO26n pretrained pada COCO | Hanya ukuran gambar diubah menjadi `imgsz=640` | Menguji pengaruh ukuran masukan gambar yang lebih besar. |

Ketiga eksperimen menggunakan 10 epoch dan ukuran batch 4. Karena perangkat yang digunakan tidak menyediakan CUDA, pelatihan dijalankan menggunakan CPU. Jumlah epoch dibuat 10 menyesuaikan kemampuan perangkat dan waktu pengerjaan. Dengan demikian, hasil ini **bukan** hasil pelatihan 30 epoch.

### Grafik hasil pelatihan

Grafik berikut dibuat dari berkas `results.csv` asli yang dihasilkan Ultralytics. Keduanya ditampilkan langsung di halaman README agar hasil eksperimen dapat dilihat tanpa membuka berkas secara terpisah.

**E1 — Pretrained**

![Grafik hasil pelatihan E1 — Pretrained](YOLO/YOLO/hasil_praktik/E1_pretrained/results.png)

**E3 — Tuning**

![Grafik hasil pelatihan E3 — Tuning](YOLO/YOLO/hasil_praktik/E3_tuning/results.png)

## 4. Hasil Validasi

Metrik berikut merupakan hasil evaluasi pada data validasi yang dicatat oleh program perbandingan eksperimen.

| Metrik | E1 — Pretrained | E2 — Scratch | E3 — Tuning |
|---|---:|---:|---:|
| mAP50 | 1.000 | 0.001 | 1.000 |
| mAP50-95 | 0.770 | 0.000 | **0.805** |
| Precision | 0.980 | 0.000 | 0.923 |
| Recall | 1.000 | 0.050 | 0.981 |
| Waktu inferensi (ms/gambar) | 23.8 | 20.2 | 49.1 |
| Perkiraan FPS dari waktu inferensi | 42.0 | 49.5 | 20.4 |
| Waktu pelatihan (menit) | 1.7 | 2.2 | 3.7 |

Perkiraan FPS pada tabel dihitung secara sederhana dari `1000 / waktu inferensi (ms)`. Angka tersebut merupakan perkiraan berdasarkan waktu inferensi per gambar, bukan pengukuran FPS menyeluruh pada aplikasi kamera secara langsung.

E3 memperoleh mAP50-95 validasi tertinggi. Nilai yang tercatat pada CSV adalah 0.8055 dan ditampilkan sebagai 0.805 pada laporan teks karena pembulatan. Berdasarkan aturan pemilihan model pada program, E3 dipilih sebagai model terbaik.

### Hasil validasi untuk setiap kelas pada E3

Evaluasi tambahan berikut dilakukan pada bagian validasi, bukan pada bagian pengujian (*test*).

| Kelas | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| Asra | 1.000 | 0.963 | 1.000 | 0.797 |
| Ester | 0.845 | 1.000 | 1.000 | 0.814 |

Hasil ini menunjukkan bahwa kelas Asra memiliki precision lebih tinggi, sedangkan kelas Ester memiliki recall dan mAP50-95 sedikit lebih tinggi pada data validasi. Jumlah data validasi hanya 10 gambar untuk setiap kelas, sehingga hasil per kelas perlu ditafsirkan secara hati-hati.

## 5. Hasil Pengujian Akhir

Setelah model dipilih berdasarkan nilai mAP50-95 pada data validasi, model E3 diuji satu kali menggunakan data pengujian yang telah dipisahkan.

| Metrik | Hasil Data Pengujian |
|---|---:|
| mAP50 | 0.972 |
| mAP50-95 | 0.782 |

Hasil pengujian ini berasal dari proses eksperimen utama. Evaluasi per kelas yang dijelaskan pada bagian sebelumnya menggunakan data validasi dan tidak menjalankan ulang pengujian pada data test.

## 6. Analisis dan Pembahasan

**E1 — Pretrained.** E1 memperoleh mAP50 sebesar 1.000 dan mAP50-95 sebesar 0.770 pada data validasi. Precision mencapai 0.980 dan recall 1.000. Penggunaan bobot pretrained memberikan hasil awal yang kuat untuk dataset kecil ini.

**E2 — Scratch.** E2 memperoleh mAP50 sebesar 0.001 dan mAP50-95 sebesar 0.000, dengan recall 0.050. Dalam konfigurasi pelatihan CPU selama 10 epoch ini, model dengan inisialisasi bobot acak belum berhasil mempelajari kedua kelas wajah secara memadai. Hasil tersebut menunjukkan bahwa konfigurasi scratch memerlukan pelatihan yang lebih lama atau strategi pelatihan berbeda. Hasil ini tidak membuktikan bahwa pelatihan dari awal selalu tidak sesuai.

**E3 — Tuning.** Perubahan ukuran gambar dari 416 menjadi 640 meningkatkan mAP50-95 validasi dari 0.770 pada E1 menjadi 0.805 pada E3. Namun, precision E3 (0.923) dan recall (0.981) sedikit lebih rendah daripada E1. Waktu inferensi E3 juga lebih lama, yaitu 49.1 ms/gambar dibandingkan 23.8 ms/gambar pada E1. Sesuai aturan pemilihan model berdasarkan mAP50-95 validasi, E3 dipilih sebagai model terbaik. Hasil pengujian E3 adalah mAP50 0.972 dan mAP50-95 0.782.

**Perbandingan antar kelas.** Pada data validasi, Asra memperoleh precision lebih tinggi (1.000), sedangkan Ester memperoleh recall lebih tinggi (1.000) dan mAP50-95 sedikit lebih tinggi (0.814 dibandingkan 0.797). Perbandingan ini hanya didasarkan pada 10 gambar validasi untuk setiap kelas.

## 7. Keterbatasan

1. Dataset hanya berisi 100 gambar dari dua subjek. Karena itu, hasil tidak dapat digeneralisasikan ke orang lain.
2. Gambar berasal dari satu sesi pengambilan yang tercatat dan kondisi pengambilan yang relatif terbatas. Pembagian acak dari sesi yang sama dapat menghasilkan perkiraan kinerja yang terlalu optimistis apabila gambar antarbagiannya memiliki kemiripan visual.
3. Model dilatih selama 10 epoch menggunakan CPU karena keterbatasan perangkat dan waktu. Khususnya, eksperimen E2 — Scratch kemungkinan belum memperoleh pelatihan yang cukup.
4. Anotasi awal dihasilkan menggunakan YuNet, kemudian satu wajah yang tidak terdeteksi otomatis diberi kotak secara manual. Pemeriksaan format anotasi melaporkan 0 masalah, tetapi pemeriksaan visual menyeluruh terhadap seluruh 100 kotak tetap diperlukan sebelum menyatakan semua anotasi sempurna.
5. Nilai validasi dan pengujian merupakan hasil awal pada dataset kecil ini, bukan bukti bahwa sistem siap digunakan untuk kontrol akses di dunia nyata.
6. Waktu inferensi diukur pada lingkungan CPU saat eksperimen. Kinerja FPS dan latensi pada kamera serta perangkat penerapan sebenarnya masih perlu diuji secara langsung.

## 8. Reproduksibilitas dan Berkas Lokal

Skrip untuk persiapan data, pembuatan anotasi, pemeriksaan anotasi, pembagian dataset secara *stratified*, dan pelatihan disertakan dalam folder proyek. Untuk mengulang eksperimen, dataset asli harus tersedia secara lokal dan lokasi folder pada skrip persiapan harus disesuaikan dengan komputer yang digunakan.

Pasang pustaka yang diperlukan (`ultralytics`, `opencv-python`, dan `PyYAML`) pada lingkungan Python yang digunakan. Setelah dataset disiapkan, periksa label, buat pembagian dataset, lalu jalankan skrip perbandingan pelatihan.

Perintah yang digunakan untuk eksperimen ini:

```powershell
python 06_latih_bandingkan.py --nim 4222401026 --nama "Ester Aprilyani Pandiangan" --epochs 10 --batch 4 --device cpu
```

Program perbandingan menghasilkan berkas `hasil_praktik_4222401026.txt` dan `hasil_praktik_4222401026.csv`. Grafik E1 dan E3 disimpan sebagai `results.png` berdasarkan data dari `results.csv`. Berkas CSV dan SVG asli tetap disertakan sebagai keluaran pendukung.

## 9. Kesimpulan

Pada purwarupa deteksi dua kelas dengan 100 gambar ini, E3 (YOLO26n pretrained dengan ukuran gambar 640) memperoleh mAP50-95 validasi tertinggi, yaitu 0.805, serta mAP50-95 pengujian sebesar 0.782. E1 juga menunjukkan hasil yang kuat, sedangkan E2 — Scratch belum belajar secara memadai dalam 10 epoch.

Hasil ini menunjukkan manfaat penggunaan bobot pretrained untuk eksperimen awal pada dataset kecil. Namun, pengumpulan data tambahan dari beberapa sesi, kondisi pencahayaan, jarak, ekspresi, dan lebih banyak subjek masih diperlukan sebelum kemampuan model pada penggunaan nyata dapat dinilai.
