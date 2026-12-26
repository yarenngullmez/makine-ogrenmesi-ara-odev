# Müşteri Ayrılma (Churn) Tahmini

Türkiye Yapay Zeka Akademisi Makine Öğrenmesi ara ödevi.

## Amaç

Müşteri bilgilerine bakarak müşterinin ayrılıp ayrılmayacağını tahmin etmek (`churn`: 0 = kalır, 1 = ayrılır).

## Dosyalar

- `musteri_churn.py`: tüm akış
- `musteri_churn.csv`: 500 satırlık yapay veri seti (silinirse kod yeniden oluşturur)
- `requirements.txt`: gerekli kütüphaneler

## Çalıştırma

```bash
pip install -r requirements.txt
python musteri_churn.py
```

## Yapılanlar

- Eksik `yas` ve `gelir` değerleri train verisinin medyanı ile dolduruldu.
- `sehir` ve `uyelik_tipi` sütunlarına one-hot encoding uygulandı.
- `destek_talebi_var_mi` ve `yeni_musteri_mi` (ilk 12 ay) öznitelikleri üretildi.
- Veri %60 train, %20 validation, %20 test olarak `stratify` ile bölündü.
- Sayısal sütunlar `StandardScaler` ile ölçeklendi. Ölçekleyici yalnızca train verisinden öğrenildi.

## Sonuçlar

Validation:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Logistic Regression** | 0.790 | 0.667 | 0.688 | **0.677** |
| Decision Tree | 0.750 | 0.590 | 0.719 | 0.648 |
| KNN (k=7) | 0.730 | 0.632 | 0.375 | 0.471 |

Test (Logistic Regression):

| Accuracy | Precision | Recall | F1 |
|---|---|---|---|
| 0.770 | 0.696 | 0.500 | 0.582 |

## Yorum

En iyi sonucu Logistic Regression verdi. Bence sebebi verinin yapısı: destek talebi arttıkça ayrılma artıyor, abonelik süresi uzadıkça azalıyor. Böyle düz ilişkilerde bu model iyi çalışıyor.

Modeli seçerken accuracy yerine F1-score'a baktım, çünkü kalan müşteri sayısı (%68) ayrılandan (%32) fazla.

Model testte ayrılan 32 müşterinin 16'sını bulabildi, yani recall düşük kaldı. Veriyi kendim oluşturduğum için gerçek veride sonuçlar farklı çıkabilir.
