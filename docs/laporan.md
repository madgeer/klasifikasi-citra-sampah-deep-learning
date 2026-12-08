# Laporan Penelitian & Eksperimen: Klasifikasi Citra Sampah Multi-Kelas Berbasis Transfer Learning (*ViT-Base*, *Swin-Base*, dan *ConvNeXt-Base*)

---

## BAB I. PENDAHULUAN

Pertumbuhan populasi dan aktivitas konsumsi masyarakat modern telah meningkatkan volume timbulan sampah harian secara drastis, baik dari sektor rumah tangga, komersial, maupun industri. Salah satu hambatan terbesar dalam pengelolaan sampah dan ekonomi sirkular (*circular economy*) bukanlah ketiadaan teknologi daur ulang, melainkan **kegagalan pemilahan sampah sejak dari sumbernya maupun di fasilitas pemrosesan akhir**. Pemilahan sampah secara manual oleh tenaga manusia memiliki keterbatasan kapasitas, kecepatan yang rendah, ketidakstabilan akurasi akibat kelelahan (*fatigue*), serta risiko kesehatan dan keselamatan kerja yang tinggi akibat paparan limbah berbahaya (seperti pecahan kaca, logam tajam, limbah biologis membusuk, hingga bahan berbahaya dan beracun/B3 seperti baterai bekas).

Perkembangan teknologi *Deep Learning* dan *Computer Vision* membuka peluang besar untuk mengotomatisasi proses identifikasi dan pemilahan sampah secara cepat, konsisten, dan akurat. Melalui pendekatan *Transfer Learning*, model jaringan saraf tiruan mendalam (*Deep Neural Networks*) yang telah dilatih pada jutaan citra objek dunia nyata (*pretrained models*) dapat diadaptasi (*fine-tuned*) untuk mengenali berbagai kategori material sampah secara spesifik.

Meskipun demikian, pengembangan sistem klasifikasi sampah yang andal di dunia nyata menghadapi tiga tantangan utama:
1. **Kesesuaian Domain Model Pretrain (*Source-to-Target Domain Similarity*):** Model *pretrained* harus dipilih dari sumber pelatihan (*source domain*) yang mencakup representasi fitur visual objek sehari-hari dan tekstur material yang relevan dengan karakteristik visual sampah (*target domain*).
2. **Ketimpangan Distribusi Data (*Class Imbalance*):** Di dunia nyata, frekuensi kemunculan jenis sampah sangat timpang—sampah tekstil (`clothes`), kaca (`glass`), dan plastik (`plastic`) jauh lebih melimpah dibandingkan limbah spesifik seperti baterai (`battery`), sampah organik (`biological`), maupun residu campuran (`trash`). Tanpa penanganan khusus pada fungsi *loss*, model cenderung bias terhadap kelas mayoritas dan gagal mendeteksi kelas minoritas yang justru sering kali lebih kritis (seperti limbah B3 `battery`).
3. **Pemilihan Paradigma Arsitektur (*Vision Transformer vs Convolutional Neural Network*):** Diperlukan evaluasi komparatif yang adil (*apple-to-apple*) antara paradigma *Pure Vision Transformer* (`ViT`), *Hierarchical Vision Transformer* (`Swin Transformer`), dan *Modern Pure Convolutional Neural Network* (`ConvNeXt`) untuk menentukan arsitektur mana yang paling optimal dalam menyeimbangkan ketajaman ekstraksi fitur tekstur material dan efisiensi waktu komputasi.

---

## BAB II. TUJUAN

Tujuan dari pengembangan sistem dan eksperimen ini dirancang untuk menjawab kebutuhan teknis sekaligus kebutuhan implementasi di dunia nyata:

1. **Otomatisasi Pemilahan Sampah di Dunia Nyata:** Membangun model klasifikasi citra sampah yang mampu mengidentifikasi **10 kategori material sampah** (`battery`, `biological`, `cardboard`, `clothes`, `glass`, `metal`, `paper`, `plastic`, `shoes`, dan `trash`) dengan akurasi di atas 97% agar siap diintegrasikan pada sistem pemilah sampah otomatis di dunia nyata.
2. **Deteksi Andal pada Limbah Kritis & Minoritas:** Menjamin sensitivitas (*recall*) yang tinggi pada kategori sampah yang jumlah datanya sedikit tetapi berdampak besar terhadap lingkungan, khususnya limbah berbahaya **`battery` (B3)** dan sampah organik **`biological`**, melalui penerapan *Class-Weighted Cross-Entropy Loss*.
3. **Evaluasi Komparatif Tiga Arsitektur Pretrain ImageNet-21k/22k:** Membandingkan performa *fine-tuning* tiga arsitektur modern yang sama-sama di-*pretrain* pada dataset skala besar ImageNet-21k/22k (~14 juta citra objek nyata), yaitu:
   * **`google/vit-base-patch16-224-in21k`** (*Pure Vision Transformer*),
   * **`microsoft/swin-base-patch4-window7-224-in22k`** (*Hierarchical Vision Transformer*), dan
   * **`facebook/convnext-base-224-22k`** (*Modern Pure CNN*),
   guna menemukan model terbaik dari segi akurasi klasifikasi maupun kecepatan pemrosesan.

---

## BAB III. MANFAAT (IMPLEMENTASI DUNIA NYATA)

Hasil dari penelitian dan model klasifikasi ini memberikan manfaat nyata pada berbagai sektor pengelolaan lingkungan dan industri:

### 1. Otomatisasi Fasilitas Daur Ulang (*Material Recovery Facility* / MRF) & *Smart Trash Bin*
* **Sabuk Konveyor Pemilah Otomatis:** Model dapat dipasang pada kamera di atas jalur konveyor (*conveyor belt*) pabrik pengolahan sampah yang terhubung dengan lengan robotik atau aktuator pneumatik (*air-jet sorter*) untuk memisahkan material daur ulang berkecepatan tinggi (kecepatan inferensi mencapai **167–253 gambar/detik**).
* **Tempat Sampah Pintar (*Smart Waste Bin*) di Ruang Publik:** Dapat diimplementasikan pada tempat sampah pintar di kampus, bandara, pusat perbelanjaan, dan perkantoran untuk membuka katup tong sampah secara otomatis sesuai jenis sampah yang diletakkan pengguna.

### 2. Pencegahan Pencemaran Limbah B3 & Kebakaran TPA (Kelas `battery`)
* Baterai bekas (`battery`) mengandung logam berat beracun (merkuri, timbal, kadmium, litium) yang dapat mencemari air tanah jika ikut tertimbun di Tempat Pemrosesan Akhir (TPA), serta sering memicu kebakaran hebat di fasilitas daur ulang akibat korsleting baterai *lithium-ion* yang tergencet mesin pemadat.
* Kemampuan model mendeteksi kelas `battery` dengan **Recall hingga 98,67%–100,00%** sangat krusial untuk memisahkan limbah B3 sejak dini sebelum masuk ke jalur penghancur atau penimbunan.

### 3. Optimalisasi Pengolahan Kompos, Biogas, dan *Zero-Waste* (Kelas `biological`)
* Sampah organik (`biological`) yang tercampur dengan plastik atau kaca akan merusak kualitas pupuk kompos dan menghambat reaktor biogas. Sebaliknya, sampah organik yang mengotori kertas/kardus akan menurunkan nilai jual daur ulang kertas.
* Dengan **Recall mencapai 98,57%–100,00%** pada kelas `biological`, sistem dapat memisahkan sampah organik secara murni untuk diolah menjadi pupuk kompos, pakan maggot (*Black Soldier Fly*), atau energi biogas, sekaligus mengurangi emisi gas metana di TPA.

### 4. Peningkatan Nilai Ekonomi Sirkular (*Circular Economy*)
* Memisahkan material bernilai ekonomi tinggi seperti **`plastic`**, **`glass`**, **`metal`**, **`paper`**, dan **`cardboard`** secara presisi sehingga meningkatkan kemurnian bahan baku daur ulang (*recyclate purity*) bagi industri manufaktur.
* Memisahkan limbah tekstil dan alas kaki (**`clothes`** dan **`shoes`** yang berhasil dikenali dengan F1-Score **99,32%–100,00%**) agar dapat disalurkan ke jalur daur ulang serat tekstil (*upcycling/downcycling*) dan tidak membebani TPA.

### 5. Perlindungan Kesehatan dan Keselamatan Kerja (K3) Petugas Sampah
* Mengurangi kontak fisik langsung pekerja pemilah sampah dengan pecahan kaca (`glass`), kaleng/logam berkarat (`metal`), limbah medis/residu (`trash`), dan sampah biologis yang membusuk.

---

## BAB IV. METODOLOGI & EKSPERIMEN

### 4.1 Karakteristik Dataset (`standardized_256`)
Dataset yang digunakan adalah **`standardized_256`** yang terdiri dari **12.259 citra berwarna (RGB)** yang telah distandardisasi ke resolusi **256×256 piksel** dan terbagi ke dalam **10 kelas**. Dataset dibagi secara **Stratified Split** dengan rasio **80% Train (9.807 citra)**, **10% Validation (1.226 citra)**, dan **10% Test (1.226 citra)** menggunakan `SEED = 42` agar proporsi setiap kelas di ketiga *split* identik:

| No | Kelas Sampah | Total Citra | Train (80%) | Validation (10%) | Test (10%) | Persentase | Bobot Loss (`Balanced`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `clothes` | 1.892 | 1.513 | 189 | 190 | 15,43% | 0,648 |
| 2 | `glass` | 1.736 | 1.389 | 173 | 174 | 14,16% | 0,706 |
| 3 | `plastic` | 1.597 | 1.277 | 160 | 160 | 13,03% | 0,768 |
| 4 | `shoes` | 1.449 | 1.159 | 145 | 145 | 11,82% | 0,846 |
| 5 | `cardboard` | 1.411 | 1.129 | 141 | 141 | 11,51% | 0,869 |
| 6 | `paper` | 1.336 | 1.069 | 134 | 133 | 10,90% | 0,918 |
| 7 | `metal` | 930 | 744 | 93 | 93 | 7,59% | 1,318 |
| 8 | `battery` *(Minoritas)* | 756 | 605 | 76 | 75 | 6,17% | **1,622** |
| 9 | `biological` *(Minoritas)* | 699 | 559 | 70 | 70 | 5,70% | **1,754** |
| 10 | `trash` *(Minoritas Terkecil)* | 453 | 363 | 45 | 45 | 3,70% | **2,706** |
| — | **Total** | **12.259** | **9.807** | **1.226** | **1.226** | **100,00%** | — |

### 4.2 Tahapan Preprocessing & Augmentasi Citra
Seluruh model menerima input citra berukuran **224×224 piksel**. Proses transformasi dilakukan secara *on-the-fly* di setiap *epoch*:
1. **Transformasi Data Latih (`train_transforms`):**
   * `RandomRotation(15)`: Memutar citra 256×256 hingga $\pm 15^\circ$ sebelum dipotong (*crop*), sehingga sudut hitam sisa rotasi tereliminasi pada tahap *crop*.
   * `RandomResizedCrop(224, scale=(0.8, 1.0))`: Memotong area acak 80%–100% dari citra 256×256 lalu mengubah ukurannya ke 224×224.
   * `RandomHorizontalFlip()`: Membalik citra secara horizontal dengan probabilitas 50%.
   * `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)`: Mensimulasikan variasi kondisi pencahayaan dan bayangan kamera di dunia nyata.
   * `ToTensor()` & `Normalize(mean, std)`: Menormalisasi nilai piksel sesuai statistik kanal RGB masing-masing model *pretrained*.
2. **Transformasi Data Validasi & Uji (`val_transforms`):**
   * `Resize((224, 224))` $\rightarrow$ `ToTensor()` $\rightarrow$ `Normalize(mean, std)` (tanpa augmentasi acak agar evaluasi konsisten dengan kondisi inferensi).

### 4.3 Penanganan *Class Imbalance* (`WeightedTrainer`)
Untuk mengatasi ketimpangan jumlah data (rasio `clothes` terhadap `trash` sebesar **4,18 : 1**), fungsi *loss* standar diganti menggunakan **Balanced Class-Weighted Cross-Entropy Loss**:
$$w_c = \frac{N_{\text{train}}}{K \cdot N_c}$$
di mana $N_{\text{train}} = 9.807$, $K = 10$ kelas, dan $N_c$ adalah jumlah sampel kelas ke-$c$. Dengan mekanisme ini, kesalahan prediksi pada kelas minoritas `trash` ($w = 2{,}706$), `biological` ($w = 1{,}754$), dan `battery` ($w = 1{,}622$) memberikan penalti gradien 2,5× hingga 4,2× lebih besar dibandingkan kelas mayoritas `clothes` ($w = 0{,}648$).

### 4.4 Rasionalisasi Pemilihan Model Pretrain (Domain ImageNet-21k/22k)
Ketiga model yang diuji dipilih karena seluruhnya telah di-*pretrain* pada dataset **ImageNet-21k / ImageNet-22k (~14,2 juta citra dengan 21.843 kelas objek dunia nyata)**. Pemilihan *source domain* ImageNet-21k/22k sangat tepat karena objek-objek rumah tangga seperti botol plastik, pecahan kaca, kaleng logam, kardus, kertas, pakaian, sepatu, baterai, hingga buah/sayuran organik sudah tercakup di dalam 21.843 kategori tersebut. Selain itu, penggunaan tiga arsitektur berukuran `-base` (~86–88 juta parameter) yang sama-sama berasal dari ImageNet-21k/22k menjamin perbandingan yang adil (*apple-to-apple*).

### 4.5 Konfigurasi Hyperparameter Eksperimen
Seluruh model dilatih menggunakan metode **End-to-End Full Fine-Tuning** pada GPU **NVIDIA Tesla T4 (15 GB VRAM)** dengan konfigurasi seragam:
* **Optimizer:** `AdamW` (`weight_decay = 0.01`)
* **Learning Rate:** `5e-5` dengan *Linear Learning Rate Decay*
* **Warmup Ratio:** `0.1` (10% langkah pertama / Epoch 1 untuk menstabilkan inisialisasi *classification head* 10 kelas)
* **Effective Batch Size:** **`64`** (`per_device_train_batch_size = 64` pada ViT & Swin; `per_device_train_batch_size = 32` + `gradient_accumulation_steps = 2` pada ConvNeXt) $\rightarrow$ menghasilkan tepat **154 langkah pembaruan bobot per epoch** (**1.540 total steps** untuk 10 epoch) pada ketiga model.
* **Jumlah Epoch:** `10 Epoch`
* **Presisi Komputasi:** *Mixed Precision* `FP16` (`FP16=True` pada Tensor Core Tesla T4).

---

## BAB V. HASIL DAN ANALISIS

### 5.1 Perbandingan Performa Keseluruhan pada Test Set (1.226 Citra Uji)

Tabel berikut merangkum hasil evaluasi akhir ketiga model pada **1.226 citra Test Set** yang belum pernah dilihat selama *training* maupun *validation*:

| Metrik Evaluasi | 1. `ViT-Base` (`in21k`)<br>*(Pure Vision Transformer)* | 2. `Swin-Base` (`in22k`)<br>*(Hierarchical Transformer)* | 3. `ConvNeXt-Base` (`22k`)<br>*(Modern Pure CNN)* | Model Terbaik |
| :--- | :---: | :---: | :---: | :--- |
| **Test Accuracy** | 97,15% *(1.191 / 1.226)* | 97,55% *(1.196 / 1.226)* | **`97,80%` *(1.199 / 1.226)*** | **ConvNeXt-Base** |
| **Jumlah Prediksi Salah (dari 1.226)** | 35 citra | 30 citra | **27 citra** | **ConvNeXt-Base** |
| **Test F1-Macro** | 96,68% | 97,03% | **`97,32%`** | **ConvNeXt-Base** |
| **Test F1-Weighted** | 97,14% | 97,55% | **`97,79%`** | **ConvNeXt-Base** |
| **Test Macro Precision** | 96,79% | 96,90% | **`97,38%`** | **ConvNeXt-Base** |
| **Test Macro Recall** | 96,61% | 97,20% | **`97,28%`** | **ConvNeXt-Base** |
| **Test Loss** | 0,1494 | 0,1067 | **`0,0921`** | **ConvNeXt-Base** |
| **Total Waktu Training (10 Epoch)** | **941,9 detik (~15,7 menit)** | 1.192,4 detik (~19,8 menit) | 1.481,9 detik (~24,7 menit) | **ViT-Base (Tercepat)** |
| **Kecepatan Inferensi Test Set** | **253,3 citra/detik** (4,84 dtk) | 167,6 citra/detik (7,31 dtk) | 195,9 citra/detik (6,26 dtk) | **ViT-Base (Tercepat)** |

---

### 5.2 Perbandingan Perkembangan Konvergensi Selama Training (Epoch 1 s/d 10)

| Epoch | `ViT-Base`<br>Val Loss / Val Acc / Val F1-Macro | `Swin-Base`<br>Val Loss / Val Acc / Val F1-Macro | `ConvNeXt-Base`<br>Val Loss / Val Acc / Val F1-Macro |
| :---: | :---: | :---: | :---: |
| **1** | 0,7990 / 92,17% / 91,08% | **0,1776 / 95,19% / 94,74%** | 0,2233 / 94,45% / 94,30% |
| **2** | 0,3558 / 94,21% / 93,03% | 0,1388 / 95,84% / 94,93% | **0,1066 / 96,57% / 95,87%** |
| **3** | 0,2457 / 95,27% / 94,18% | 0,1158 / **97,23%** / 96,59% | **0,1091** / 96,90% / **96,65%** |
| **4** | 0,1911 / 96,08% / 95,54% | **0,1056 / 97,23% / 96,90%** | 0,1159 / 97,15% / 96,69% |
| **5** | 0,1755 / 96,17% / 95,29% | 0,1247 / 97,06% / 96,50% | 0,1163 / **97,31% / 96,71%** |
| **6** | 0,1692 / 95,76% / 95,08% | 0,1216 / 97,15% / 96,63% | **0,1150 / 97,39% / 97,07%** |
| **7** | 0,1578 / 96,57% / 95,65% | 0,1337 / **97,39% / 96,92%** | 0,1173 / 97,31% / 96,83% |
| **8** | 0,1609 / 96,41% / 95,53% | 0,1356 / **97,47% / 97,04%** | 0,1232 / 97,31% / 96,94% |
| **9** | 0,1487 / 96,90% / 96,30% | 0,1398 / **97,47%** / 96,94% | 0,1310 / 97,39% / **96,95%** |
| **10** | 0,1470 / 96,74% / 96,00% | 0,1366 / **97,72% / 97,37%** | 0,1312 / 97,39% / 96,95% |

**Temuan Kurva Konvergensi:**
* **`Swin-Base` dan `ConvNeXt-Base` konvergen jauh lebih cepat di epoch-epoch awal** dibandingkan `ViT-Base`. Pada **Epoch 2**, `ConvNeXt-Base` sudah mencapai Validation Loss **`0,1066`** dengan akurasi **`96,57%`**, sedangkan `ViT-Base` baru mencapai level tersebut di Epoch 7.
* Ketiga model memiliki *Test Loss* yang lebih rendah dibandingkan *Validation Loss* akhirnya (`0,1494` pada ViT; `0,1067` pada Swin; `0,0921` pada ConvNeXt), yang membuktikan bahwa kombinasi augmentasi (`RandomRotation`, `RandomResizedCrop`, `RandomHorizontalFlip`, `ColorJitter`) dan `weight_decay = 0.01` berhasil mencegah *overfitting*.

---

### 5.3 Perbandingan Detail Per Kelas pada Test Set (Precision, Recall, dan F1-Score)

| Kelas Sampah | Support (Test) | `ViT-Base`<br>Prec / Rec / **F1** | `Swin-Base`<br>Prec / Rec / **F1** | `ConvNeXt-Base`<br>Prec / Rec / **F1** | Analisis Per Kelas |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`battery`** *(Minoritas - B3)* | 75 | 94,87% / 98,67% / **96,73%** | 97,37% / 98,67% / **98,01%** | 98,68% / **100,00%** / **`99,34%`** | **ConvNeXt mendeteksi 100% baterai tanpa ada yang terlewat.** |
| **`biological`** *(Minoritas)* | 70 | **100,00%** / 98,57% / **99,28%** | **100,00% / 100,00% / `100,00%`** | 98,59% / **100,00%** / **99,29%** | **Swin sempurna 100%; ConvNeXt Recall 100%.** |
| **`cardboard`** | 141 | 97,84% / 96,45% / **97,14%** | 97,18% / 97,87% / **97,53%** | **97,87% / 97,87% / `97,87%`** | **ConvNeXt unggul dalam membedakan tekstur kardus vs kertas.** |
| **`clothes`** | 190 | 98,96% / **100,00%** / **99,48%** | **100,00% / 100,00% / `100,00%`** | **100,00% / 100,00% / `100,00%`** | **Swin & ConvNeXt menebak 190/190 pakaian dengan sempurna.** |
| **`glass`** | 174 | 97,66% / 95,98% / **96,81%** | **98,82%** / 96,55% / **97,67%** | 98,27% / **97,70%** / **`97,98%`** | **ConvNeXt paling akurat membedakan pantulan kaca vs plastik.** |
| **`metal`** | 93 | 94,74% / 96,77% / **95,74%** | 93,81% / **97,85%** / **`95,79%`** | 94,74% / 96,77% / **95,74%** | **Ketiga model sangat konsisten (~95,8%).** |
| **`paper`** | 133 | **97,64%** / 93,23% / **95,38%** | 97,62% / 92,48% / **94,98%** | 96,92% / **94,74%** / **`95,82%`** | **ConvNeXt memiliki Recall tertinggi pada kertas (94,74%).** |
| **`plastic`** | 160 | 94,55% / **97,50%** / **96,00%** | **95,71% / 97,50% / `96,59%`** | 95,68% / 96,88% / **96,27%** | **Swin sedikit lebih unggul pada variasi bentuk plastik.** |
| **`shoes`** | 145 | 98,64% / **100,00%** / **99,32%** | 99,32% / **100,00%** / **99,66%** | **100,00% / 100,00% / `100,00%`** | **ConvNeXt sempurna 100% pada 145 sampel sepatu.** |
| **`trash`** *(Paling Sedikit)* | 45 | **93,02%** / 88,89% / **`90,91%`** | 89,13% / **91,11%** / **90,11%** | **93,02%** / 88,89% / **`90,91%`** | **Seluruh model mencapai F1 > 90% meski hanya 45 sampel uji.** |

---

### 5.4 Analisis Mendalam: Mengapa `ConvNeXt-Base > Swin-Base > ViT-Base`?

Hasil eksperimen menunjukkan peningkatan performa yang sangat konsisten:
$$\text{ViT-Base } (97{,}15\%) < \text{Swin-Base } (97{,}55\%) < \text{ConvNeXt-Base } (97{,}80\%)$$
serta penurunan *Test Loss* yang signifikan:
$$\text{ViT-Base } (0{,}1494) \rightarrow \text{Swin-Base } (0{,}1067) \rightarrow \text{ConvNeXt-Base } (0{,}0921)$$

Secara teoritis dan empiris, fenomena ini dapat dijelaskan oleh tiga faktor utama:

1. **Peran *Spatial Inductive Bias* pada Klasifikasi Material Sampah:**
   * Dalam klasifikasi sampah, perbedaan antar-kelas sering kali terletak pada **tekstur lokal permukaan** (misalnya serat bergelombang pada `cardboard` vs permukaan halus pada `paper`, atau kilap silinder pada `battery` vs `metal`, serta transparansi `glass` vs `plastic`).
   * **`ViT-Base`** langsung memecah citra menjadi *patch* berukuran cukup besar ($16 \times 16$ piksel) tanpa operasi konvolusi lokal, sehingga membutuhkan lebih banyak *epoch* untuk mempelajari hubungan spasial jarak dekat antar-piksel.
   * **`Swin-Base`** memperbaiki kelemahan ViT dengan memulai dari *patch* kecil berukuran **$4 \times 4$ piksel** dan menggunakan *Shifted Window Self-Attention* secara bertingkat (*hierarchical*), sehingga akurasinya meningkat ke **97,55%**.
   * **`ConvNeXt-Base`** memiliki *inductive bias* konvolusi murni (*translation equivariance* dan *locality*) yang dipadukan dengan desain modern (*Depthwise Separable Convolution* berukuran besar **$7 \times 7$** dan *Inverted Bottleneck*). Kombinasi ini memungkinkan `ConvNeXt-Base` menangkap detail tekstur tepi/permukaan material secara sangat tajam sekaligus memiliki bidang pandang (*receptive field*) yang luas, menjadikannya model paling akurat (**97,80%**).

2. **Efektivitas *Balanced Class-Weighted Loss* pada Kelas Minoritas:**
   * Tanpa pembobotan kelas, kelas `battery` (6,17% data), `biological` (5,70% data), dan `trash` (3,70% data) umumnya mengalami penurunan *recall* yang parah.
   * Dengan `WeightedTrainer`, pada model terbaik (`ConvNeXt-Base`), kelas **`battery` (75 citra uji)** dan **`biological` (70 citra uji)** justru berhasil mencapai **Recall `100,00%`** (seluruh sampel berhasil dikenali tanpa satu pun *false negative*), sementara kelas terkecil **`trash` (45 citra uji)** tetap mencapai **F1-Score `90,91%`** (dan Recall mencapai **91,11%** pada `Swin-Base`).

3. **Trade-off Kecepatan Komputasi vs Ketelitian Akurasi:**
   * Meskipun `ConvNeXt-Base` meraih akurasi tertinggi (**97,80%**), operasi *depthwise convolution* $7 \times 7$ pada *feature map* resolusi tinggi membutuhkan waktu *training* paling lama (**24,7 menit**) dan memori aktivasi paling besar.
   * Sebaliknya, **`ViT-Base`** memiliki struktur matriks seragam yang sangat efisien di GPU Tensor Core, sehingga waktu *training*-nya **paling cepat (15,7 menit)** dan kecepatan inferensinya paling tinggi (**253,3 citra/detik**), dengan selisih akurasi hanya **0,65%** di bawah `ConvNeXt-Base`.

---

## BAB VI. KESIMPULAN

Berdasarkan seluruh rangkaian eksperimen pada dataset **`standardized_256`** (12.259 citra, 10 kelas sampah), dapat ditarik kesimpulan sebagai berikut:

1. **Kesesuaian Model Pretrain ImageNet-21k/22k:** Ketiga model yang di-*pretrain* pada dataset ImageNet-21k/22k terbukti memiliki kesesuaian domain (*domain similarity*) yang sangat tinggi dengan objek sampah rumah tangga, di mana ketiganya mampu melampaui **Test Accuracy > 97%** dan **F1-Macro > 96,6%** hanya dalam 10 *epoch fine-tuning*.
2. **Model Terbaik Secara Akurasi & F1-Score:** **`facebook/convnext-base-224-22k`** (*Modern Pure CNN*) merupakan model terbaik secara keseluruhan dengan **Test Accuracy `97,80%`**, **Test F1-Macro `97,32%`**, **Test F1-Weighted `97,79%`**, dan **Test Loss terendah `0,0921`**, serta mencapai skor sempurna (**F1 100,00%**) pada kelas `clothes` dan `shoes`, dan **Recall 100,00%** pada kelas limbah B3 `battery` serta sampah organik `biological`.
3. **Model Transformer Terbaik:** Dari keluarga Vision Transformer, **`microsoft/swin-base-patch4-window7-224-in22k`** (*Hierarchical Vision Transformer*) mengungguli `ViT-Base` dengan **Test Accuracy `97,55%`** dan **Test F1-Macro `97,03%`**, serta mencapai skor sempurna (**F1 100,00%**) pada kelas `biological` dan `clothes`.
4. **Model Terbaik Secara Efisiensi Waktu & Kecepatan Inferensi:** **`google/vit-base-patch16-224-in21k`** menyelesaikan *training* paling cepat (**15,7 menit**) dan memiliki *throughput* inferensi tertinggi (**253,3 citra/detik**) dengan **Test Accuracy `97,15%`**.
5. **Rekomendasi Implementasi Dunia Nyata:**
   * Untuk **fasilitas pemilahan sampah (MRF) yang memprioritaskan ketelitian maksimal dan keamanan pemisahan limbah B3 (`battery`)**, direkomendasikan menggunakan **`ConvNeXt-Base`** atau **`Swin-Base`**.
   * Untuk **sistem berkecepatan tinggi (*high-throughput conveyor*) atau perangkat dengan keterbatasan memori GPU**, **`ViT-Base`** merupakan pilihan paling efisien dengan akurasi yang tetap sangat kompetitif (**97,15%**).
