# Tugas P10B: Fraud Detection dengan MLP dari Nol

NIM: 251572010014
Nama: Muhammad Ikhsan Azis

## Konfigurasi (lembar parameter)
| Parameter | Nilai |
|---|---|
| Hidden layer | 1 layer, 12 neuron |
| Aktivasi hidden / output | ReLU / sigmoid |
| Learning rate / momentum | 0.05 / 0.9 |
| Batch / maks. epoch / patience | 64 / 100 / 10 |
| Seed | 42 |

## Cara menjalankan
Taruh `transaksi_fraud.csv` di folder ini, lalu jalankan satu perintah:

    pip install -r requirements.txt && python main.py

Program menjalankan gradient check, melatih dua model, menyimpan `hasil/`, dan memperbarui README ini.

## Metode
- `transaction_id` dibuang; `amount_idr` ditransformasi log(1+x); `merchant_category` dan `channel` di-one-hot; standardisasi di-fit hanya pada data latih.
- Split stratified 70/15/15 dengan seed 42. Data uji hanya dipakai sekali di akhir.
- Jaringan, forward pass, backpropagation, dan SGD momentum (v = beta v + g; theta = theta - eta v) ditulis sendiri dengan NumPy. Inisialisasi He.
- Data tidak seimbang: class weight pada loss (bobot kelas fraud = jumlah sah / jumlah fraud = 18.1). Dipilih karena tidak menambah atau menduplikasi data latih.
- Ambang keputusan dipilih di data validasi (F1 maksimum), bukan di data uji.
- Gradient checking numerik pada jaringan kecil: selisih relatif 2.05e-10 (batas 1e-5).

## Hasil di data uji
| Model | Precision | Recall | F1 | PR-AUC | Ambang | Epoch |
|---|---|---|---|---|---|---|
| beta = 0,9 | 0,6463 | 0,6795 | 0,6625 | 0,7042 | 0,8321 | 13 |
| beta = 0 (tanpa momentum) | 0,6567 | 0,5641 | 0,6069 | 0,6983 | 0,9582 | 17 |

Confusion matrix (beta = 0,9, baris = sebenarnya, kolom = prediksi):

|  | pred sah | pred fraud |
|---|---|---|
| sah | 1393 | 29 |
| fraud | 25 | 53 |

![Kurva loss latih dan validasi](hasil/loss.png)

## Analisis
**Pengaruh momentum.** Loss latih beta = 0,9 turun di bawah 0,40 pada epoch 2, beta = 0 pada epoch 4. Kurva latih dengan momentum lebih bergelombang (kenaikan terbesar antar epoch 0.092 berbanding 0.005), karena kecepatan v menumpuk arah gradien dan bisa melewati titik minimum. Loss validasi terbaik: 0,6093 di epoch 3 (beta = 0,9) berbanding 0,4904 di epoch 7 (beta = 0), jadi dilihat dari loss validasi, model tanpa momentum lebih baik. Di data uji F1 0,6625 (momentum) berbanding 0,6069 (tanpa), PR-AUC 0,7042 berbanding 0,6983. Data uji hanya memuat 78 transaksi fraud dan hanya satu seed, jadi selisih F1 setara beberapa transaksi dan sebaiknya tidak dianggap pasti. Lihat hasil/loss.png.

**Pengaruh arsitektur dan aktivasi.** Jaringan 1 hidden layer dengan 12 neuron ReLU cukup kecil. Pada epoch terbaik loss latih 0,3742 dan loss validasi 0,6093 (selisih 0,2350). Setelah epoch itu loss validasi naik menjadi 0,8244 sementara loss latih terus turun, tanda model mulai menghafal data latih (overfitting), sehingga early stopping dengan patience 10 menghentikan latihan di epoch 13. ReLU tidak jenuh seperti sigmoid sehingga gradiennya tetap mengalir, dan inisialisasi He menjaga varians aktivasi. Class weight membuat kesalahan pada kelas fraud (sekitar 5% data) dihitung lebih berat; ini juga membuat nilai loss lebih besar dan lebih berisik dibanding BCE biasa.

**Kesalahan model yang paling sering.** Pada data uji ada 25 false negative dan 29 false positive (ambang 0,8321 dipilih dari F1 maksimum di data validasi). Jumlah false positive sedikit lebih banyak, artinya ada transaksi sah yang ikut ditandai fraud. Dari sisi fraud yang lolos, dibanding fraud yang terdeteksi, false negative paling berbeda pada amount_to_avg_ratio (rata-rata 2.50 berbanding 7.91) dan amount_idr (rata-rata 636260.00 berbanding 2156250.94), artinya pola transaksinya lebih mirip transaksi sah.

Contoh false negative (selengkapnya di `hasil/false_negative.csv`):

| transaction_id | amount_idr | hour | merchant_category | channel | distance_from_home_km | is_foreign | amount_to_avg_ratio | new_device | failed_pin_24h |
|---|---|---|---|---|---|---|---|---|---|
| TX005874 | 686100 | 1 | fashion | pos | 0.7 | 0 | 3.4 | 0 | 0 |
| TX006809 | 1009400 | 16 | fuel | online | 522.1 | 1 | 3.21 | 0 | 0 |
| TX000581 | 343000 | 14 | fuel | online | 5.1 | 0 | 3.03 | 0 | 0 |

## Kesimpulan
Dari tugas ini saya membuat model deteksi fraud dengan 1 hidden layer berisi 12 neuron ReLU, dengan backpropagation dan momentum yang ditulis sendiri. Di data uji, model dengan momentum (β = 0,9) mendapat precision 0,65, recall 0,68, F1 0,66, dan PR-AUC 0,70. Artinya, dari 78 transaksi fraud, 53 berhasil terdeteksi dan 25 lolos, sedangkan 29 transaksi sah salah ditandai sebagai fraud.

Momentum membuat loss latih turun lebih cepat, tetapi kurvanya lebih naik turun dan loss validasinya lebih tinggi dibanding tanpa momentum (0,61 berbanding 0,49). Di sisi lain, F1 di data uji lebih baik dengan momentum (0,66 berbanding 0,61), sementara PR-AUC keduanya hampir sama. Jadi menurut saya momentum belum bisa disebut pasti lebih unggul, apalagi saya hanya mencoba satu seed.

Kelemahan model ini ada pada fraud yang polanya mirip transaksi biasa, yaitu nominalnya lebih kecil dan tidak jauh di atas rata-rata belanja pemilik kartu. Model juga mulai overfitting setelah epoch ke-3. Ke depannya bisa dicoba learning rate yang lebih kecil atau regularisasi, lalu diuji dengan beberapa seed.
