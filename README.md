# Review Paper dan GitHub: Klasifikasi Cacat Permukaan Lembaran Baja Menggunakan CNN

**Nama:** Jaenudin  
**NPM:** 1052600025  
**Mata kuliah:** Implementasi Kecerdasan Buatan – Pertemuan 11  
**Jenis data:** Gambar (image)  
**Bidang penerapan:** Manufaktur dan Quality Control

---

## 1. Permasalahan

Dalam industri manufaktur, kualitas permukaan material perlu diperiksa agar produk memenuhi standar. Pemeriksaan visual yang sepenuhnya mengandalkan manusia dapat memerlukan waktu dan berisiko menghasilkan penilaian yang tidak konsisten, terutama ketika jumlah produk yang diperiksa banyak. Pada lembaran baja, cacat permukaan dapat muncul dalam bentuk retakan halus, bercak, lubang atau cekungan kecil, kerak hasil proses penggulungan, inklusi material, dan goresan.

Permasalahan yang dibahas dalam review ini adalah bagaimana mengklasifikasikan jenis cacat pada permukaan lembaran baja secara otomatis berdasarkan gambar. Salah satu pendekatan yang dapat digunakan adalah Deep Learning, khususnya *Convolutional Neural Network* (CNN) dengan *transfer learning*. Sistem semacam ini berpotensi membantu petugas Quality Control mempercepat pemeriksaan dan memperoleh klasifikasi yang lebih konsisten. Hasil prediksi tetap perlu diverifikasi sesuai prosedur mutu perusahaan.

**Jenis data:** gambar permukaan lembaran baja (citra *grayscale*).

## 2. Identitas Paper dan Repositori

| Informasi | Keterangan |
|---|---|
| Judul paper | Pengendalian Kualitas Produksi Lembaran Baja Melalui Klasifikasi Jenis Cacat Permukaan Menggunakan CNN |
| Penulis | Dina Indarti dan Asep Mohamad Noor |
| Tahun | 2023 |
| Publikasi | *Jurnal Rekayasa Sistem Industri*, Volume 12, Nomor 2, halaman 165–172 |
| DOI | [https://doi.org/10.26593/jrsi.v12i2.5862.165-172](https://doi.org/10.26593/jrsi.v12i2.5862.165-172) |
| Repositori GitHub acuan | [KovidG/steel-surface-defect-classification](https://github.com/KovidG/steel-surface-defect-classification) |
| Notebook | `notebooks/Steel_Surface_Defect_Classification.ipynb` |
| Dataset NEU yang digunakan dalam uji coba | [NEU Surface Defect Database – Kaggle](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database) |
| Dataset tambahan pada repositori | [GC10 – Defects location for metal surface](https://www.kaggle.com/datasets/zhangyunsheng/defects-class-and-location) |

**Hubungan paper dan repositori:** repositori GitHub yang dipilih merupakan implementasi independen untuk permasalahan klasifikasi cacat permukaan baja. Repositori tersebut bukan repositori resmi penulis paper dan bukan reproduksi persis eksperimen paper. Paper membandingkan lima arsitektur CNN pralatih, yaitu ResNet50, VGG-16, VGG-19, Inception V3, dan Xception. Sementara itu, repositori menggunakan ResNet-50 dan menambahkan pengujian lintas dataset dengan GC10. Karena itu, hasil paper, hasil repositori, dan hasil uji coba mandiri perlu dibedakan.

## 3. Metode

Paper menggunakan **Convolutional Neural Network (CNN) dengan *transfer learning***. CNN merupakan jaringan saraf yang dirancang untuk mengolah citra. Lapisan konvolusi membantu mengambil ciri visual dari gambar, misalnya pola tekstur, garis, dan bentuk cacat. *Transfer learning* memanfaatkan model yang telah dilatih sebelumnya pada dataset besar, kemudian menyesuaikan bagian klasifikasinya untuk tugas baru. Pendekatan ini dapat membantu ketika jumlah citra khusus untuk suatu masalah relatif terbatas.

Penelitian membandingkan lima model pralatih, yaitu **ResNet50, VGG-16, VGG-19, Inception V3, dan Xception**. Model pralatih digunakan untuk ekstraksi fitur, sedangkan lapisan klasifikasi disesuaikan untuk menghasilkan prediksi enam kelas cacat.

Sebagai implementasi pendamping, repositori GitHub menggunakan **ResNet-50 dengan transfer learning**. Model dasar menggunakan bobot ImageNet tanpa lapisan klasifikasi bawaan (*include_top=False*), kemudian ditambahkan *Global Average Pooling*, *Dense* 512 neuron dengan aktivasi ReLU, *Dropout* 0,5, dan lapisan keluaran *Dense* 6 neuron dengan aktivasi softmax. Pelatihan dilakukan dalam dua tahap: melatih lapisan klasifikasi ketika sebagian besar lapisan dasar dibekukan, kemudian melakukan *fine-tuning* pada bagian akhir ResNet-50 dengan *learning rate* lebih kecil.

## 4. Alur Proses

### 4.1 Alur pada paper nasional

1. **Pengumpulan data:** penelitian menggunakan 1.800 citra *grayscale* dari NEU Metal Surface Defects Database. Setiap citra berukuran 200 × 200 piksel, dengan 300 citra untuk masing-masing dari enam kelas cacat.
2. **Pembagian data:** 1.152 citra digunakan untuk pelatihan, 288 untuk validasi, dan 360 untuk pengujian.
3. **Pra-pemrosesan:** label kelas diubah menggunakan *one-hot encoding*, citra dinormalisasi, dan data pelatihan diperbanyak melalui augmentasi. Augmentasi yang dijelaskan meliputi *width shift*, *height shift*, *shear*, *zoom*, serta pembalikan horizontal dan vertikal.
4. **Pemodelan:** lima arsitektur CNN pralatih digunakan sebagai dasar ekstraksi fitur. Lapisan klasifikasi disesuaikan untuk enam kelas cacat.
5. **Pelatihan dan validasi:** penelitian menggunakan optimizer Adam dengan *learning rate* 0,0001, *categorical cross-entropy* sebagai fungsi *loss*, serta membandingkan 10, 25, 50, dan 100 *epoch*.
6. **Evaluasi:** 360 citra uji digunakan untuk memperoleh *confusion matrix*, akurasi, presisi, *recall*, dan F1-score.

Enam kelas cacat yang diklasifikasikan adalah:

- **Crazing:** retakan atau garis halus pada permukaan.
- **Inclusion:** inklusi atau material asing pada material.
- **Patches:** bercak pada permukaan.
- **Pitted surface:** permukaan dengan lubang atau cekungan kecil.
- **Rolled-in scale:** kerak atau oksida yang terbawa pada permukaan saat proses penggulungan.
- **Scratches:** goresan pada permukaan.

### 4.2 Alur pada repositori GitHub

Repositori menggunakan notebook Google Colab berbasis TensorFlow/Keras. Secara umum, alurnya adalah mengunduh dataset NEU dan GC10, menyiapkan citra, mengubah ukuran citra menjadi 224 × 224 piksel, mengubah citra *grayscale* menjadi tiga kanal jika diperlukan, lalu menerapkan fungsi *preprocessing* khusus ResNet-50. Data pelatihan diberi augmentasi berupa rotasi, pergeseran, dan *horizontal flip*.

Setelah itu, ResNet-50 dengan bobot ImageNet digunakan sebagai *backbone*. Pada tahap pertama, lapisan dasar dibekukan dan lapisan klasifikasi dilatih. Pada tahap kedua, sebagian lapisan akhir *backbone* dibuka untuk *fine-tuning* dengan *learning rate* lebih kecil. Repositori juga menyediakan pengujian lintas dataset pada subset gambar kelas *inclusion* dari GC10.

### 4.3 Penyesuaian pada uji coba mandiri

Tautan NEU yang digunakan pada konfigurasi awal notebook tidak dapat diakses ketika uji coba dilakukan. Oleh karena itu, digunakan dataset NEU alternatif dari Kaggle milik Kaustubh Dixit. Dataset yang berhasil diunduh memiliki folder `train` dan `validation`, dengan enam kategori cacat pada masing-masing bagian. Pemeriksaan folder menunjukkan 240 gambar per kategori pada bagian `train` dan 60 gambar per kategori pada bagian `validation`, sehingga totalnya 1.800 gambar.

Karena struktur folder dataset alternatif berbeda dari struktur yang diharapkan notebook, jalur direktori dan konfigurasi *ImageDataGenerator* disesuaikan. Penyesuaian ini dilakukan agar gambar dapat dibaca oleh model ResNet-50. Dengan demikian, eksperimen Colab yang dilakukan merupakan uji coba mandiri yang telah disesuaikan, bukan reproduksi persis seluruh konfigurasi asli repositori.

## 5. Hasil Penelitian dan Hasil Uji Coba

### 5.1 Hasil paper nasional

Pada pengujian terhadap 360 citra, paper melaporkan hasil berikut:

| Model | Akurasi | Presisi | Recall | F1-score |
|---|---:|---:|---:|---:|
| ResNet50 | 69% | 76% | 69% | 66% |
| VGG-16 | 97% | 97% | 97% | 97% |
| VGG-19 | 95% | 95% | 95% | 95% |
| Inception V3 | 95% | 95% | 95% | 95% |
| Xception | **98%** | **98%** | **98%** | **98%** |

Berdasarkan hasil tersebut, Xception menjadi model dengan kinerja pengujian terbaik pada eksperimen paper. Nilai 98% merupakan hasil penelitian pada dataset dan skenario pengujian tersebut, bukan jaminan kinerja yang sama pada produk atau lingkungan pabrik lain.

### 5.2 Hasil yang dilaporkan repositori GitHub

README repositori GitHub melaporkan akurasi validasi dan pengujian NEU sebesar 100% pada pembagian data yang digunakan oleh pemilik repositori. Untuk pengujian lintas dataset, model yang dilatih menggunakan NEU diterapkan pada 216 gambar kelas *inclusion* dari GC10 tanpa pelatihan ulang. Repositori melaporkan 85 prediksi yang sesuai dengan kelas *inclusion* atau sekitar 39,4%. Pengujian GC10 tersebut merupakan pengujian lintas dataset pada satu kelas, bukan evaluasi klasifikasi penuh untuk seluruh sepuluh kelas GC10.

Hasil repositori ini berbeda dari hasil paper nasional dan juga perlu dibedakan dari hasil uji coba mandiri yang dilakukan dalam tugas ini.

### 5.3 Hasil uji coba mandiri di Google Colab

Pada uji coba mandiri, notebook dijalankan menggunakan Google Colab dengan model ResNet-50 dan dataset NEU alternatif. Proses yang berhasil dilakukan meliputi autentikasi Kaggle, pengunduhan dataset, pemeriksaan struktur folder, penyesuaian *data generator*, pelatihan tahap pertama, *fine-tuning*, dan evaluasi.

Pada tahap pertama, pelatihan berhenti pada *epoch* ke-8 karena mekanisme *EarlyStopping*. Bobot model dikembalikan ke *epoch* terbaik, yaitu *epoch* ke-3. Setelah itu, dilakukan *fine-tuning* dengan membuka 30 lapisan terakhir ResNet-50 menggunakan *learning rate* yang lebih kecil.

Berdasarkan *Classification Report* yang tampil pada Colab, evaluasi mencakup **72 gambar pengujian**, dengan 12 gambar untuk masing-masing dari enam kelas. Hasil yang ditampilkan adalah:

| Metrik | Hasil pada laporan uji |
|---|---:|
| Akurasi | 100% |
| Precision per kelas | 100% |
| Recall per kelas | 100% |
| F1-score per kelas | 100% |
| Jumlah gambar yang dievaluasi | 72 |

*Confusion matrix* menunjukkan 12 prediksi benar pada setiap kelas dan tidak memperlihatkan kesalahan klasifikasi pada 72 sampel yang diuji. Hasil 100% ini hanya berlaku pada sampel pengujian yang ditampilkan dalam eksperimen Colab, bukan jaminan bahwa model akan memperoleh hasil yang sama pada data lain atau kondisi produksi nyata.

### 5.4 Kelebihan

- Penelitian membahas masalah nyata dalam Quality Control manufaktur, yaitu pengenalan cacat visual pada lembaran baja.
- Enam jenis cacat diklasifikasikan sehingga hasilnya lebih informatif daripada sekadar membedakan produk baik dan rusak.
- Paper membandingkan lima arsitektur CNN pralatih menggunakan metrik evaluasi yang jelas.
- *Transfer learning* memungkinkan pemanfaatan fitur dari model yang telah dilatih sebelumnya.
- Repositori GitHub menyediakan notebook yang mencakup pemuatan data, *preprocessing*, pelatihan, *fine-tuning*, dan evaluasi sehingga dapat dipelajari serta dicoba kembali.

## 6. Keterbatasan

Berikut merupakan penilaian kritis berdasarkan ruang lingkup dan hasil eksperimen yang dilaporkan:

- Dataset paper berjumlah 1.800 citra *grayscale* dan hanya mencakup enam jenis cacat pada lembaran baja. Hasilnya belum otomatis berlaku untuk jenis material atau produk lain.
- Pengujian pada paper menggunakan dataset NEU. Paper tidak melaporkan pengujian eksternal pada citra yang diperoleh dari pabrik, kamera, atau kondisi pencahayaan yang berbeda.
- Penerapan *real-time* menggunakan kamera atau sensor dibahas sebagai kemungkinan pengembangan, tetapi paper tidak melaporkan implementasi langsung pada lini produksi.
- Kinerja antararsitektur tidak sama. ResNet50 memperoleh akurasi pengujian 69%, sedangkan Xception mencapai 98%. Pemilihan arsitektur berpengaruh terhadap hasil.
- Repositori GitHub pendamping bukan implementasi resmi penulis paper. Notebook dan dataset memerlukan penyesuaian, termasuk ketika tautan dataset awal tidak dapat diakses.
- Hasil lintas dataset yang dilaporkan repositori turun menjadi 39,4% pada subset *inclusion* GC10. Hal ini menunjukkan tantangan ketika model diterapkan pada data dengan karakteristik kamera, pencahayaan, latar, atau tampilan cacat yang berbeda.
- Hasil 100% pada 72 gambar dalam uji coba mandiri perlu ditafsirkan secara hati-hati karena jumlah sampel yang dievaluasi terbatas. Pengujian dengan data eksternal yang lebih beragam tetap diperlukan.

## 7. Insight

Dari paper dan repositori ini, saya memahami bahwa Deep Learning dapat membantu proses Quality Control dengan mengenali pola cacat pada citra. Saya juga memahami bahwa *transfer learning* dapat digunakan ketika jumlah data khusus relatif terbatas. Namun, pemilihan model tidak cukup hanya berdasarkan akurasi pelatihan; hasil pada data uji dan kemampuan model menghadapi data baru juga perlu diperhatikan.

Hal yang menarik dari perbandingan paper dan repositori adalah bahwa kinerja model dapat berbeda ketika diuji pada dataset yang berbeda. Repositori melaporkan hasil tinggi pada NEU, tetapi hasil pengujian lintas dataset pada subset GC10 lebih rendah. Artinya, model yang bekerja baik pada satu dataset belum tentu langsung sesuai untuk kondisi produksi lain. Dalam penerapan Quality Control, gambar perlu mewakili variasi produk, kamera, sudut pengambilan, pencahayaan, dan kondisi permukaan yang sebenarnya.

Konsep ini relevan untuk pengembangan inspeksi visual pada produk manufaktur lain, termasuk peralatan rumah tangga. Namun, model dalam paper ini dilatih untuk cacat permukaan lembaran baja. Penerapannya pada kulkas tetap memerlukan dataset gambar kulkas, penyesuaian kelas cacat, pelatihan atau *fine-tuning*, serta pengujian tersendiri. Paper ini tidak membuktikan bahwa modelnya sudah dapat mendeteksi cacat pada kulkas.

## 8. Dokumentasi Uji Coba di Google Colab

**Repositori yang dicoba:** [KovidG/steel-surface-defect-classification](https://github.com/KovidG/steel-surface-defect-classification)  
**Notebook:** `notebooks/Steel_Surface_Defect_Classification.ipynb`  
**Tautan Google Colab:** [Buka notebook di Google Colab](https://colab.research.google.com/github/KovidG/steel-surface-defect-classification/blob/main/notebooks/Steel_Surface_Defect_Classification.ipynb)

Uji coba berhasil dilakukan dengan penyesuaian sumber dataset NEU dan struktur folder. Dokumentasi hasil yang diperoleh ditampilkan berikut ini.

### 8.1 Grafik Training dan Validation Accuracy

### Dokumentasi Hasil Google Colab

#### 1. Grafik Training & Validation Accuracy
![Grafik Accuracy](grafik_accuracy.png)

#### 2. Grafik Training & Validation Loss
![Grafik Loss](grafik_loss.png)

#### 3. Classification Report
![Classification Report](classification_report.png)

#### 4. Confusion Matrix
![Confusion Matrix](confusion_matrix.png)

## 9. Sumber

1. Indarti, D., & Noor, A. M. (2023). Pengendalian kualitas produksi lembaran baja melalui klasifikasi jenis cacat permukaan menggunakan CNN. *Jurnal Rekayasa Sistem Industri, 12*(2), 165–172. https://doi.org/10.26593/jrsi.v12i2.5862.165-172
2. KovidG. (n.d.). *Steel Surface Defect Classification and Cross-Dataset Generalization* [Repositori GitHub]. https://github.com/KovidG/steel-surface-defect-classification
3. Dixit, K. (n.d.). *NEU Surface Defect Database* [Dataset]. Kaggle. https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database
4. zhangyunsheng. (n.d.). *Defects location for metal surface (GC10)* [Dataset]. Kaggle. https://www.kaggle.com/datasets/zhangyunsheng/defects-class-and-location
