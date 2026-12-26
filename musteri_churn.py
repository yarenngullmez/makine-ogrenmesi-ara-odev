"""
Makine Öğrenmesi Ara Ödev - Müşteri Ayrılma (Churn) Tahmini

Amaç:
    - Bir müşterinin ayrılıp ayrılmayacağını tahmin eden basit bir sınıflandırma akışı kurmak
    - Hedef değişken: churn (0 = kalır, 1 = ayrılır)

Plan/Program:
    1. Veri setinin hazırlanması ve incelenmesi
    2. Eksik değer kontrolü
    3. Öznitelik üretme ve one-hot encoding
    4. Train, validation ve test kümelerine ayırma
    5. Eksik değerlerin doldurulması ve ölçekleme
    6. Modellerin eğitilmesi ve validation üzerinde karşılaştırılması
    7. Seçilen modelin test verisi ile değerlendirilmesi ve yorum

Kullanılan kütüphaneler:
    numpy, pandas, scikit-learn

Çalıştırma:
    pip install -r requirements.txt
    python musteri_churn.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
pd.set_option("display.width", 120, "display.max_columns", None)  # tabloda tüm sütunlar görünsün
VERI_YOLU = Path(__file__).parent / "musteri_churn.csv"


def veri_olustur(n=500):
    """Hazır veri seti olmadığı için kendi müşteri verimizi oluşturuyoruz."""
    rng = np.random.default_rng(RANDOM_STATE)

    df = pd.DataFrame({
        "yas": rng.integers(18, 70, n),
        "gelir": rng.normal(45000, 12000, n).clip(20000, 90000).round(-2),
        "abonelik_suresi": rng.integers(1, 61, n),  # ay
        "destek_talebi_sayisi": rng.poisson(1.5, n),
        "sehir": rng.choice(["İstanbul", "Ankara", "İzmir", "Bursa"], n, p=[0.4, 0.25, 0.2, 0.15]),
        "uyelik_tipi": rng.choice(["Temel", "Standart", "Premium"], n, p=[0.45, 0.35, 0.2]),
    })

    # çok destek talebi açan daha kolay ayrılsın, eski ve premium müşteriler daha çok kalsın
    skor = (
        -0.6
        + 0.8 * df["destek_talebi_sayisi"]
        - 0.06 * df["abonelik_suresi"]
        - 0.00002 * (df["gelir"] - 45000)
        + df["uyelik_tipi"].map({"Temel": 0.6, "Standart": 0.0, "Premium": -0.9})
    )
    olasilik = 1 / (1 + np.exp(-skor))
    df["churn"] = rng.binomial(1, olasilik)  # biraz rastgelelik olsun

    # eksik değer doldurmayı gösterebilmek için bazı değerleri siliyoruz
    df["yas"] = df["yas"].astype(float)
    df.loc[rng.choice(n, 15, replace=False), "yas"] = np.nan
    df.loc[rng.choice(n, 25, replace=False), "gelir"] = np.nan
    return df


def metrikleri_hesapla(y_gercek, y_tahmin):
    return {
        "accuracy": accuracy_score(y_gercek, y_tahmin),
        "precision": precision_score(y_gercek, y_tahmin, zero_division=0),
        "recall": recall_score(y_gercek, y_tahmin, zero_division=0),
        "f1": f1_score(y_gercek, y_tahmin, zero_division=0),
    }


# 1. Veri setinin hazırlanması ve incelenmesi
if not VERI_YOLU.exists():
    veri_olustur().to_csv(VERI_YOLU, index=False, encoding="utf-8-sig")

df = pd.read_csv(VERI_YOLU, encoding="utf-8-sig")

print("--- Veri inceleme ---")
print(df.head())
print(f"\nSatır sayısı: {df.shape[0]}, sütun sayısı: {df.shape[1]}")
print(f"\nHedef değişken dağılımı:\n{df['churn'].value_counts()}")
print(f"\nHedef değişken oranları:\n{df['churn'].value_counts(normalize=True).round(3)}")

# 2. Eksik değer kontrolü
# doldurmayı veriyi böldükten sonra yapıyoruz (adım 5)
print(f"\n--- Eksik değer sayıları ---\n{df.isnull().sum()}")

# 3. Öznitelik üretme ve one-hot encoding
df["destek_talebi_var_mi"] = (df["destek_talebi_sayisi"] > 0).astype(int)
df["yeni_musteri_mi"] = (df["abonelik_suresi"] <= 12).astype(int)  # ilk 1 yıl

X = df.drop(columns=["churn"])
y = df["churn"]

X = pd.get_dummies(X, columns=["sehir", "uyelik_tipi"], drop_first=True, dtype=int)
print(f"\n--- Dönüşüm sonrası öznitelikler ---\n{X.columns.tolist()}")

# 4. Veriyi %60 train, %20 validation, %20 test olarak ayır
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train_val
)
print(f"\nTrain: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

# 5. Eksik değerlerin doldurulması ve ölçekleme
# medyanı ve scaler'ı sadece train verisinden öğreniyoruz, test verisini görmemesi lazım
sayisal_sutunlar = ["yas", "gelir", "abonelik_suresi", "destek_talebi_sayisi"]

medyanlar = X_train[sayisal_sutunlar].median()
X_train = X_train.fillna(medyanlar)
X_val = X_val.fillna(medyanlar)
X_test = X_test.fillna(medyanlar)
kalan_eksik = sum(int(kume.isnull().sum().sum()) for kume in [X_train, X_val, X_test])
print(f"Doldurma sonrası eksik değer: {kalan_eksik}")

scaler = StandardScaler()
X_train[sayisal_sutunlar] = scaler.fit_transform(X_train[sayisal_sutunlar])
X_val[sayisal_sutunlar] = scaler.transform(X_val[sayisal_sutunlar])
X_test[sayisal_sutunlar] = scaler.transform(X_test[sayisal_sutunlar])

# 6. Modellerin eğitilmesi ve validation üzerinde karşılaştırılması
modeller = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN (k=7)": KNeighborsClassifier(n_neighbors=7),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE),  # bonus
}

val_sonuclari = {}
for isim, model in modeller.items():
    model.fit(X_train, y_train)
    val_sonuclari[isim] = metrikleri_hesapla(y_val, model.predict(X_val))

val_tablosu = pd.DataFrame(val_sonuclari).T.sort_values("f1", ascending=False)
print(f"\n--- Validation sonuçları ---\n{val_tablosu.round(3)}")

# kalan müşteri sayısı daha fazla, accuracy yanıltabilir. o yüzden F1'e göre seçiyoruz
en_iyi_isim = val_tablosu.index[0]
en_iyi_model = modeller[en_iyi_isim]
print(f"\nSeçilen model: {en_iyi_isim}")

# 7. Seçilen modelin test verisi ile değerlendirilmesi
y_test_tahmin = en_iyi_model.predict(X_test)
test_sonucu = metrikleri_hesapla(y_test, y_test_tahmin)
cm = confusion_matrix(y_test, y_test_tahmin)

print("\n--- Test sonuçları ---")
print(f"Confusion matrix (satır: gerçek, sütun: tahmin):\n{cm}")
for metrik, deger in test_sonucu.items():
    print(f"{metrik}: {deger:.3f}")

# karşılaştırmak için: hiç model kullanmayıp herkese kalır deseydik
print(f"Herkese 'kalır' deseydik accuracy: {(y_test == 0).mean():.3f}")

# 8. Kısa yorum
nedenler = {
    "Logistic Regression": (
        "Bence sebebi verinin yapısı: destek talebi arttıkça ayrılma artıyor,\n"
        "abonelik süresi uzadıkça azalıyor. Böyle düz ilişkilerde bu model iyi çalışıyor."
    ),
    "KNN (k=7)": "Bence sebebi, birbirine benzeyen müşterilerin benzer davranması.",
    "Decision Tree": "Bence sebebi, destek talebi ve abonelik süresine göre basit kurallar kurabilmesi.",
}

print("\n--- Yorum ---")
print(f"En iyi model {en_iyi_isim} oldu (validation F1: {val_tablosu['f1'].iloc[0]:.3f}).")
print(nedenler[en_iyi_isim])
print(f"Testte ayrılan {cm[1].sum()} müşterinin {cm[1, 1]} tanesini bulabildi, {cm[1, 0]} tanesini kaçırdı.")
print("Veriyi kendim oluşturduğum için gerçek veride sonuçlar farklı çıkabilir.")
