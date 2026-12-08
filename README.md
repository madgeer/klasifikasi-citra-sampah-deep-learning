# Klasifikasi Citra Sampah Multi-Kelas dengan Transfer Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C)
![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E)
![License](https://img.shields.io/badge/License-MIT-green)

Proyek *Deep Learning* dan *Computer Vision* end-to-end untuk **klasifikasi 10 kategori citra sampah**, membandingkan model *baseline* Custom CNN (dari awal) terhadap 6 arsitektur *pretrained* (MobileNetV2, EfficientNet-B0, ResNet-50, ViT-Base, Swin-Base, dan ConvNeXt-Base) dengan penerapan **Balanced Class-Weighted Cross-Entropy Loss** untuk menangani ketimpangan jumlah data (*class imbalance*).

> 📄 **Laporan Penelitian & Analisis Lengkap:** [docs/laporan.md](docs/laporan.md)

---

## Ringkasan Pencapaian

- **Test Accuracy 97,80%** dan **F1-Macro 97,32%** dicapai oleh **`facebook/convnext-base-224-22k`** pada 1.226 citra uji (hanya 27 kesalahan prediksi dari 1.226 citra).
- **Recall 100% pada kelas minoritas kritis**: limbah berbahaya (`battery` / B3) dan sampah organik (`biological`) terdeteksi tanpa satu pun *false negative* pada data uji menggunakan ConvNeXt-Base.
- **Evaluasi komparatif yang adil (*apple-to-apple*)** pada 7 arsitektur mulai dari CNN buatan sendiri, CNN ringan, *Pure Vision Transformer*, *Hierarchical Vision Transformer*, hingga *Modern Pure CNN*.
- **Pipeline training & inferensi modular** (`src/`) dengan deteksi otomatis presisi `FP16`/`BF16`, augmentasi citra *on-the-fly*, dan ekspor visualisasi otomatis.

---

## Hasil Benchmark (Test Set — 1.226 Citra Uji)

Seluruh model *pretrained* di-*fine-tune* selama 10 *epoch* pada *stratified split* yang identik (`SEED=42`) menggunakan `WeightedTrainer`.

| # | Model | Paradigma | Test Accuracy | Test F1-Macro | Test F1-Weighted | Test Loss | Notebook |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | Custom CNN (Scratch) | Baseline CNN | 82,22% | — | — | — | [01_baseline_custom_cnn.ipynb](notebooks/01_baseline_custom_cnn.ipynb) |
| 2 | `google/mobilenet_v2_1.0_224` | Lightweight CNN | 86,95% | 86,14% | 87,22% | 0,4424 | [02_mobilenet_v2.ipynb](notebooks/02_mobilenet_v2.ipynb) |
| 3 | `google/efficientnet-b0` | Compound-Scaled CNN | 91,92% | 91,34% | 92,00% | 0,2768 | [03_efficientnet_b0.ipynb](notebooks/03_efficientnet_b0.ipynb) |
| 4 | `microsoft/resnet-50` | Residual CNN | 92,41% | 91,57% | 92,48% | 0,2790 | [04_resnet50.ipynb](notebooks/04_resnet50.ipynb) |
| 5 | `google/vit-base-patch16-224-in21k` | Pure Vision Transformer | 97,15% | 96,68% | 97,14% | 0,1494 | [05_vit_base.ipynb](notebooks/05_vit_base.ipynb) |
| 6 | `microsoft/swin-base-patch4-window7-224-in22k` | Hierarchical Transformer | 97,55% | 97,03% | 97,55% | 0,1067 | [06_swin_base.ipynb](notebooks/06_swin_base.ipynb) |
| 7 | **`facebook/convnext-base-224-22k`** | **Modern Pure CNN** | **97,80%** | **97,32%** | **97,79%** | **0,0921** | [07_convnext_base.ipynb](notebooks/07_convnext_base.ipynb) |

### Temuan Utama

- **Terbaik Secara Akurasi — `ConvNeXt-Base` (97,80%):** *Spatial inductive bias* dengan konvolusi *depthwise* $7 \times 7$ sangat efektif menangkap detail tekstur material sampah (misalnya serat `cardboard` vs `paper`, serta pantulan `glass` vs `plastic`).
- **Transformer Terbaik — `Swin-Base` (97,55%):** Mekanisme *shifted-window hierarchical attention* mengungguli `ViT-Base` dan meraih **F1-Score 100%** pada kelas `biological` dan `clothes`.
- **Tercepat & Paling Efisien — `ViT-Base` (97,15%):** Waktu *training* tercepat (~15,7 menit di NVIDIA Tesla T4) dengan *throughput* inferensi tertinggi (**253,3 citra/detik**), cocok untuk sistem konveyor berkecepatan tinggi.

---

## Visualisasi Hasil (`ConvNeXt-Base`)

### Distribusi Kelas & Bobot Penalti (*Balanced Class Weights*)
![Distribusi Kelas](assets/class_distribution.png)

### Kurva Training & Validation
![Kurva Training](assets/training_curves_convnext.png)

### Confusion Matrix (Test Set)
![Confusion Matrix](assets/confusion_matrix_convnext.png)

### Contoh Hasil Prediksi (Inferensi)
![Contoh Prediksi](assets/prediction_sample_convnext.png)

---

## Dataset & Metodologi

- **Dataset (`standardized_256`):** 12.259 citra RGB berukuran 256×256 yang terbagi dalam 10 kelas: `battery`, `biological`, `cardboard`, `clothes`, `glass`, `metal`, `paper`, `plastic`, `shoes`, dan `trash`.
- **Pembagian Data (*Stratified Split*):** 80% Train (9.807), 10% Validation (1.226), dan 10% Test (1.226) dengan `SEED = 42`.
- **Augmentasi Data Latih (*On-the-Fly*):** `RandomRotation(15)`, `RandomResizedCrop(224, scale=(0.8, 1.0))`, `RandomHorizontalFlip()`, `ColorJitter(0.2, 0.2, 0.2)`, serta normalisasi kanal RGB sesuai standar masing-masing model *pretrained*.
- **Penanganan *Class Imbalance*:** Menggunakan `WeightedTrainer` dengan *Balanced Class-Weighted Cross-Entropy Loss* ($w_c = \frac{N_{\text{train}}}{K \cdot N_c}$), sehingga kelas minoritas (`trash`: `2,706`, `biological`: `1,754`, `battery`: `1,622`) mendapat penalti gradien hingga 4,2× lebih besar dibanding kelas mayoritas (`clothes`: `0,648`).

---

## Struktur Proyek

```text
.
├── assets/                          # Grafik hasil eksperimen untuk tampilan README
├── docs/
│   └── laporan.md                   # Laporan penelitian & analisis eksperimen lengkap
├── notebooks/                       # Notebook eksperimen berurutan (01 s/d 07)
│   ├── 01_baseline_custom_cnn.ipynb
│   ├── 02_mobilenet_v2.ipynb
│   ├── 03_efficientnet_b0.ipynb
│   ├── 04_resnet50.ipynb
│   ├── 05_vit_base.ipynb
│   ├── 06_swin_base.ipynb
│   └── 07_convnext_base.ipynb
├── src/                             # Skrip modular untuk training & inferensi
│   ├── __init__.py
│   ├── config.py                    # Konfigurasi model, path, hyperparameter, dan presisi GPU
│   ├── dataset.py                   # Stratified split, augmentasi, dan data collator
│   ├── train.py                     # Fine-tuning WeightedTrainer, evaluasi & visualisasi
│   └── predict.py                   # Inferensi satu gambar beserta grafik Top-K probabilitas
├── data/                            # Folder dataset lokal (diabaikan oleh git)
│   └── standardized_256/            # 10 subfolder kelas sampah
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

---

## Cara Menjalankan

### 1. Instalasi Dependensi

```bash
pip install -r requirements.txt
```

### 2. Siapkan Dataset

Letakkan folder dataset di dalam `data/standardized_256/` dengan struktur subfolder sesuai nama kelas:

```text
data/standardized_256/
├── battery/
├── biological/
├── cardboard/
├── clothes/
├── glass/
├── metal/
├── paper/
├── plastic/
├── shoes/
└── trash/
```

### 3. Jalankan Training

Secara default, training menggunakan `facebook/convnext-base-224-22k`. Model dapat diganti di `src/config.py` atau lewat environment variable `MODEL_NAME`:

```bash
# Training model default (ConvNeXt-Base)
python -m src.train

# Atau pilih model pretrained lain yang didukung
MODEL_NAME="microsoft/swin-base-patch4-window7-224-in22k" python -m src.train
```

Bobot model akhir dan seluruh grafik evaluasi otomatis tersimpan di folder `outputs/`.

### 4. Jalankan Prediksi (Inferensi Satu Gambar)

```bash
python -m src.predict path/ke/gambar_sampah.jpg
```

---

## Lisensi

Proyek ini dirilis di bawah lisensi [MIT License](LICENSE).
