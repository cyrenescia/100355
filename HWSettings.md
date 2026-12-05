# HWSettings — Control Panel Training LoRA

Panduan awal untuk setting Control Panel V29–V32 di satu GPU Colab. Nilai ini dibuat sebagai preset aman untuk koleksi kecil/menengah; ini bukan jaminan akurasi terbaik. Pilih checkpoint berdasarkan validasi dan hasil inference, bukan train loss saja.

> Angka GPU adalah spesifikasi produk. Colab dapat memberi GPU atau VRAM yang berbeda dari pilihan sebelumnya; gunakan nama GPU dan VRAM yang dicetak oleh cell training saat Prepare Profile.

## 1. Cocokkan GPU dan precision

| GPU runtime | Compute capability | VRAM nominal | Weight Precision | AMP Precision |
|---|---:|---:|---|---|
| T4 | 7.5 | 16 GB | FP16 | FP16 |
| L4 | 8.9 | 24 GB | BF16 | BF16 |
| A100 | 8.0 | 40 atau 80 GB | BF16 | BF16 |
| G4 / RTX PRO 6000 Blackwell | 12.0 | 96 GB untuk GPU penuh; G4 juga punya opsi fractional | BF16 | BF16 |
| H100 | 9.0 | Umumnya 80 GB | BF16 | BF16 |

BF16 native tersedia mulai compute capability 8.0; T4 7.5 karena itu memakai FP16. L4 8.9, A100 8.0, H100 9.0, dan RTX PRO 6000 Blackwell 12.0 mendukung BF16. [NVIDIA CUDA GPU list](https://developer.nvidia.com/cuda/gpus), [NVIDIA BF16 support matrix](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html)

Pilih **Auto** untuk kedua precision control. Notebook memeriksa dukungan BF16 di runtime. Preset tabel memakai dtype sama pada Weight Precision dan AMP Precision; keduanya adalah kontrol terpisah, jadi kombinasi lain hanya dipakai jika memang disengaja. Control Panel saat ini tidak menawarkan FP8, jadi H100 tetap gunakan BF16. [PyTorch BF16 detection](https://docs.pytorch.org/docs/stable/generated/torch.cuda.is_bf16_supported.html)

G4 adalah seri mesin Google Cloud dengan RTX PRO 6000 Blackwell, bukan nama chip tunggal; sebagian tipe G4 menggunakan fractional GPU. A100 juga ada dalam varian 40/80 GB. Pakai VRAM yang dilaporkan runtime jika angkanya berbeda dari tabel. Ketersediaan accelerator Colab berubah-ubah. [Spesifikasi GPU Google Cloud](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines), [FAQ Colab tentang ketersediaan GPU](https://research.google.com/colaboratory/faq.html)

## 2. Batch Size dan Grad Acc per hardware

Di Control Panel ini **Batch Size adalah effective batch**. Untuk satu GPU:

`micro-batch = Batch Size ÷ Grad Acc`

Gunakan effective batch 16 sebagai baseline supaya hasil antar-GPU lebih mudah dibandingkan dengan run T4 sebelumnya. GPU yang lebih besar menjalankan micro-batch lebih besar dengan Grad Acc lebih kecil, sambil mempertahankan effective batch.

| GPU / VRAM yang terdeteksi | Batch Size | Grad Acc | Micro-batch | Precision |
|---|---:|---:|---:|---|
| T4 / sampai 16 GB | 16 | 16 | 1 | FP16 / FP16 |
| L4 / sekitar 24 GB | 16 | 8 | 2 | BF16 / BF16 |
| A100 40 GB | 16 | 4 | 4 | BF16 / BF16 |
| A100 80 GB, H100 80 GB, G4 penuh 96 GB | 16 | 2 | 8 | BF16 / BF16 |

G4 menyediakan fractional GPU 12, 24, dan 48 GB, selain GPU penuh 96 GB. Gunakan micro-batch 1 pada 12 GB, 2 pada 24 GB, 4 pada 48 GB, dan 8 pada 96 GB. Fractional 12 GB lebih ketat daripada T4 16 GB; bila OOM pada micro-batch 1, Control Panel tidak bisa mengecilkannya lagi—gunakan alokasi GPU lebih besar atau kurangi kebutuhan memori lewat konfigurasi model. Kalau OOM pada tier lain, turunkan satu tingkat micro-batch dengan menaikkan Grad Acc dan biarkan Batch Size tetap 16.

Screenshot V30 menunjukkan Batch Size 64 / Grad Acc 16, artinya micro-batch 4 dan effective batch 64. Itu empat kali effective batch baseline di atas dan berpotensi berat untuk T4. Jika memang ingin mempertahankan effective batch 64, pemetaan awalnya T4 64/64, L4 64/32, A100 40 GB 64/16, dan GPU 80 GB ke atas 64/8. Untuk koleksi kecil, mulai dari effective batch 16; uji batch lebih besar hanya jika metrik validasi mendukungnya.

**Num Workers:** mulai dari 0 untuk dataset yang dibaca dari Google Drive. Coba 2 hanya jika log menunjukkan GPU sering menunggu data dan CPU/RAM masih longgar. Worker bukan knob VRAM GPU.

**Dataset Dir** harus menunjuk dataset MMRS yang sudah tervalidasi. Simpan tiap style/model di **Output Root** terpisah agar adapter dan checkpoint tidak tertukar; gunakan **Run Name** unik, misalnya `v30-set3-t4-pilot1`. **Gamemode** harus cocok dengan isi dataset; V30 hanya mendukung osu!standard.

## 3. Setting model untuk pilot dataset kecil

Untuk koleksi sekitar 5–20 mapset, pakai nilai awal berikut. Pilih row model, lalu gabungkan dengan row GPU di atas.

| Model | Total Steps awal | Warmup | Eval Every | Eval Steps | Catatan |
|---|---:|---:|---:|---:|---|
| V29 | 500 | 25 | 100 | 20 | V29.1; empat gamemode tersedia |
| V30 | 800 | 40 | 100 | 40 | Hanya osu!standard. Pada log Set-3, test loss naik dari 1.08 ke 1.20 antara step 1200–1400; 1600 langkah bukan default aman untuk semua koleksi |
| V31 | 800 | 40 | 100 | 20 | Empat gamemode tersedia |
| V32 | 500 | 25 | 100 | 20 | V32 control default 200 adalah smoke test; config LoRA memakai target module V32 sendiri |

Setting umum:

- **Validation Percent:** 22% (rentang praktis 20–25%). Pada 10 mapset, ini menyisakan sekitar 3 mapset untuk validasi.
- **Checkpoint Every:** 100 langkah.
- **Keep Checkpoints:** 8 agar beberapa checkpoint terbaik masih tersedia.
- **Gamemode:** pastikan mode itu benar-benar ada di dataset. V30 hanya standard.
- **Warmup:** sekitar 5% dari Total Steps untuk run baru; jangan ubah saat resume.
- Step budget tidak ditentukan oleh GPU. GPU lebih cepat mengurangi waktu per step; ia tidak membenarkan menambah langkah tanpa melihat validasi.

Jika dataset jauh lebih besar, mulai dari budget pilot yang sama, amati kurva validasi, lalu rencanakan budget baru. Jangan hanya memperpanjang Total Steps saat resume: scheduler state ikut dimuat dari checkpoint. Mengganti horizon bisa membuat learning rate mencapai nol lalu naik lagi, seperti yang terlihat pada log Set-3.

## 4. Mengurangi overfit dan memilih checkpoint

1. Bandingkan **test/validation loss dan accuracy**, bukan train accuracy saja. Train accuracy yang terus naik bisa bersamaan dengan generalisasi yang memburuk.
2. Dengan Eval Every 100, hentikan run bila validation loss memburuk dua evaluasi berturut-turut dan accuracy yang penting stagnan atau turun. Pakai checkpoint dengan validasi terbaik, bukan otomatis checkpoint terakhir.
3. Pakai mapset berbeda untuk train dan validasi. Jika kolom **Validation Mapset IDs** dikosongkan, notebook mempertahankan split lama berdasarkan BeatmapSetId terurut dan mengambil bagian akhir; bila ID berkorelasi dengan tahun atau tingkat kesulitan, split ini bisa bias. Untuk split yang lebih representatif, masukkan ID validasi eksplisit yang mewakili style dan tingkat kesulitan. Jumlah ID harus sesuai Validation Percent, dan daftar yang sama perlu dipakai saat resume.
4. Uji adapter terpilih pada lagu/mapset yang tidak dipakai training dengan seed dan parameter inference yang sama. Ini memberi pembanding style yang lebih berguna daripada train loss.
5. Kalau hasil imbang, bandingkan seed berbeda dalam run baru. Mengubah GPU atau batch tidak otomatis menghindari local minimum; validasi, data beragam, learning rate, dan stopping point lebih menentukan overfit.

## 5. Config yang tidak terlihat di Control Panel

Hardware table hanya mengatur memori dan precision. **Learning rate tidak ada sebagai widget** dan masih datang dari YAML:

| Profile | Optimizer / base LR saat ini | Implikasi |
|---|---|---|
| V29 + LoRA | mewarisi V29: AdamWScale, base LR 1e-2 | Berbeda jauh dari profile LoRA lain |
| V30 LoRA | Muon, base LR 4e-4; secondary LR 1e-4 | Profile LoRA khusus |
| V31 + LoRA | Muon, base LR 1e-2; secondary mengikuti default | Berbeda dari V30/V32 |
| V32 LoRA | Muon, base LR 4e-4; secondary LR 1e-4 | Profile LoRA khusus |

Notebook hanya menambahkan enable_lora pada config V29/V31; ia tidak mengganti learning rate dasar V29/V31. Jadi hasil lintas versi belum setara hanya karena batch/precision sudah disamakan. Sebelum run final V29/V31, buat LoRA-specific config atau Hydra override dan bandingkan beberapa learning rate pada pilot pendek dengan split/seed yang sama. Angka 4e-4 dari V30/V32 bisa menjadi salah satu titik pembanding, bukan nilai optimal yang sudah terbukti untuk V29/V31.

Saat resume, pertahankan base model, dataset/split, Total Steps, Batch Size, Grad Acc, precision, serta optimizer/YAML run asal. Bila pindah GPU, jangan ubah batch settings pada checkpoint yang sama kecuali memang menerima perubahan urutan micro-batch dan memvalidasi ulang.

## Rujukan konfigurasi repository

- [V29 train config](configs/train/v29.yaml), [V30](configs/train/v30.yaml), [V31](configs/train/v31.yaml), [V32](configs/train/v32.yaml)
- [LoRA V30](configs/train/lora.yaml), [LoRA V32](configs/train/lora_v32.yaml)
- Micro-batch dihitung dari `optim.batch_size // optim.grad_acc` di [model_utils.py](osuT5/osuT5/utils/model_utils.py); Accelerator menggunakan `grad_acc` sebagai accumulation steps.

> Catatan: preset ini adalah starting point konservatif untuk satu GPU. Pastikan nama GPU, VRAM, native BF16, serta peak memory dari runtime aktual sebelum memutuskan micro-batch final.

