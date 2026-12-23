"""Mengisi README.md otomatis dari hasil run (tabel, confusion matrix, false negative, draf analisis)."""
import numpy as np

NUM = ["amount_idr", "hour", "distance_from_home_km", "is_foreign", "card_age_days",
       "txn_count_24h", "amount_to_avg_ratio", "new_device", "failed_pin_24h"]


def f4(x):
    return f"{x:.4f}".replace(".", ",")


def tabel_md(rows, head):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


PAT = 10


def analisis(res, df):
    m, n = res["momentum"], res["tanpa_momentum"]
    a = []
    # --- momentum
    def pertama(h, batas):
        for i, v in enumerate(h["train"], 1):
            if v < batas:
                return i
        return None

    def lonjakan(h):
        d = np.diff(h["train"])
        return float(d.max()) if len(d) else 0.0

    hm, hn = m["hist"], n["hist"]
    pm, pn = pertama(hm, 0.40), pertama(hn, 0.40)
    n_fraud = m["confusion_matrix"][1][0] + m["confusion_matrix"][1][1]
    s = (f"Loss latih beta = 0,9 turun di bawah 0,40 pada epoch {pm}" if pm else "Loss latih beta = 0,9 tidak turun di bawah 0,40")
    s += (f", beta = 0 pada epoch {pn}. " if pn else ", beta = 0 tidak pernah. ")
    s += (f"Kurva latih dengan momentum lebih bergelombang (kenaikan terbesar antar epoch {lonjakan(hm):.3f} "
          f"berbanding {lonjakan(hn):.3f}), karena kecepatan v menumpuk arah gradien dan bisa melewati titik minimum. ")
    s += (f"Loss validasi terbaik: {f4(m['val_loss'])} di epoch {m['best_epoch']} (beta = 0,9) berbanding "
          f"{f4(n['val_loss'])} di epoch {n['best_epoch']} (beta = 0)"
          + (", jadi tanpa momentum generalisasinya lebih baik. " if n["val_loss"] < m["val_loss"] - 0.02 else
             ", jadi momentum generalisasinya lebih baik. " if m["val_loss"] < n["val_loss"] - 0.02 else ", hampir sama. "))
    s += (f"Di data uji F1 {f4(m['f1'])} (momentum) berbanding {f4(n['f1'])} (tanpa), PR-AUC {f4(m['pr_auc'])} berbanding {f4(n['pr_auc'])}. "
          f"Data uji hanya memuat {n_fraud} transaksi fraud dan hanya satu seed, jadi selisih F1 setara beberapa transaksi dan sebaiknya tidak dianggap pasti. Lihat hasil/loss.png.")
    a.append(s)
    # --- arsitektur
    last = hm["val"][-1]
    naik = last - m["val_loss"]
    a.append(f"Jaringan 1 hidden layer dengan 12 neuron ReLU cukup kecil. Pada epoch terbaik loss latih {f4(m['train_loss'])} "
             f"dan loss validasi {f4(m['val_loss'])} (selisih {f4(m['val_loss'] - m['train_loss'])}). "
             + (f"Setelah epoch itu loss validasi naik menjadi {f4(last)} sementara loss latih terus turun, tanda model mulai menghafal data latih "
                f"(overfitting), sehingga early stopping dengan patience {PAT} menghentikan latihan di epoch {m['epochs']}. " if naik > 0.05 else
                "Loss validasi tidak naik jauh setelah epoch terbaik, jadi tidak ada overfitting berarti. ")
             + "ReLU tidak jenuh seperti sigmoid sehingga gradiennya tetap mengalir, dan inisialisasi He menjaga varians aktivasi. "
             "Class weight membuat kesalahan pada kelas fraud (sekitar 5% data) dihitung lebih berat; ini juga membuat nilai loss lebih besar dan lebih berisik dibanding BCE biasa.")
    # --- false negative
    fraud = df[df.y == 1]
    tp, fn = fraud[fraud.pred == 1], fraud[fraud.pred == 0]
    cm = m["confusion_matrix"]
    kalimat = (f"Pada data uji ada {cm[1][0]} false negative dan {cm[0][1]} false positive "
               f"(ambang {f4(m['threshold'])} dipilih dari F1 maksimum di data validasi). ")
    if len(fn) and len(tp):
        sd = df[NUM].std().replace(0, 1)
        diff = ((fn[NUM].mean() - tp[NUM].mean()) / sd)
        k = diff.abs().sort_values(ascending=False).index[:2]
        kalimat += ("Dibanding fraud yang terdeteksi, false negative paling berbeda pada "
                    + " dan ".join(f"{c} (rata-rata {fn[c].mean():.2f} berbanding {tp[c].mean():.2f})" for c in k)
                    + ", artinya pola transaksinya lebih mirip transaksi sah.")
    a.append(kalimat)
    return a, fn, tp


def tulis_readme(res, df, cfg):
    m, n = res["momentum"], res["tanpa_momentum"]
    teks, fn, tp = analisis(res, df)
    cm = m["confusion_matrix"]
    kolom = ["transaction_id", "amount_idr", "hour", "merchant_category", "channel",
             "distance_from_home_km", "is_foreign", "amount_to_avg_ratio", "new_device", "failed_pin_24h"]
    contoh = fn[kolom].head(3).round(2).astype(str).values.tolist() if len(fn) else []
    md = f"""# Tugas P10B: Fraud Detection dengan MLP dari Nol

NIM: 251572010014
Nama: Muhammad Ikhsan Azis

## Konfigurasi (lembar parameter)
{tabel_md([["Hidden layer", "1 layer, 12 neuron"], ["Aktivasi hidden / output", "ReLU / sigmoid"],
           ["Learning rate / momentum", f"{cfg['lr']} / {cfg['beta']}"],
           ["Batch / maks. epoch / patience", f"{cfg['batch']} / {cfg['max_epoch']} / {cfg['patience']}"],
           ["Seed", cfg['seed']]], ["Parameter", "Nilai"])}

## Cara menjalankan
Taruh `transaksi_fraud.csv` di folder ini, lalu jalankan satu perintah:

    pip install -r requirements.txt && python main.py

Program menjalankan gradient check, melatih dua model, menyimpan `hasil/`, dan memperbarui README ini.

## Metode
- `transaction_id` dibuang; `amount_idr` ditransformasi log(1+x); `merchant_category` dan `channel` di-one-hot; standardisasi di-fit hanya pada data latih.
- Split stratified 70/15/15 dengan seed 42. Data uji hanya dipakai sekali di akhir.
- Jaringan, forward pass, backpropagation, dan SGD momentum (v = beta v + g; theta = theta - eta v) ditulis sendiri dengan NumPy. Inisialisasi He.
- Data tidak seimbang: class weight pada loss (bobot kelas fraud = jumlah sah / jumlah fraud = {res['pos_weight']:.1f}). Dipilih karena tidak menambah atau menduplikasi data latih.
- Ambang keputusan dipilih di data validasi (F1 maksimum), bukan di data uji.
- Gradient checking numerik pada jaringan kecil: selisih relatif {res['gradient_check']:.2e} (batas 1e-5).

## Hasil di data uji
{tabel_md([[nm, f4(r['precision']), f4(r['recall']), f4(r['f1']), f4(r['pr_auc']), f4(r['threshold']), r['epochs']]
           for nm, r in (("beta = 0,9", m), ("beta = 0 (tanpa momentum)", n))],
          ["Model", "Precision", "Recall", "F1", "PR-AUC", "Ambang", "Epoch"])}

Confusion matrix (beta = 0,9, baris = sebenarnya, kolom = prediksi):

{tabel_md([["sah", cm[0][0], cm[0][1]], ["fraud", cm[1][0], cm[1][1]]], ["", "pred sah", "pred fraud"])}

![Kurva loss latih dan validasi](hasil/loss.png)

## Analisis
**Pengaruh momentum.** {teks[0]}

**Pengaruh arsitektur dan aktivasi.** {teks[1]}

**Kesalahan model yang paling sering.** {teks[2]}

Contoh false negative (selengkapnya di `hasil/false_negative.csv`):

{tabel_md(contoh, kolom) if contoh else "(tidak ada false negative)"}
"""
    with open("README.md", "w", encoding="utf-8") as fh:
        fh.write(md)
