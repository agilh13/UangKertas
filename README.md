# Klasifikasi Nominal Uang Kertas Rupiah Menggunakan ResNet50

## Deskripsi

Proyek Computer Vision untuk klasifikasi nominal uang kertas Rupiah emisi 2022 menggunakan Transfer Learning ResNet50 dan Histogram Equalization.

## Dataset

Dataset: Uang Emisi 2022 Baru (Kaggle)

Kelas:

* Rp1.000
* Rp2.000
* Rp5.000
* Rp10.000
* Rp20.000
* Rp50.000
* Rp100.000

## Metode

* Histogram Equalization
* Transfer Learning ResNet50
* Evaluasi menggunakan:

  * Accuracy
  * Precision
  * Recall
  * F1-Score
  * Confusion Matrix

## Struktur Folder

src/

* 01_prepare_dataset.py
* 02_train.py
* 03_evaluate.py

results/

* evaluasi_he
* evaluasi_nohe
* resnet50_he
* resnet50_nohe

## Hasil

Akurasi tanpa Histogram Equalization: 99.49%

Akurasi dengan Histogram Equalization: 98.98%
