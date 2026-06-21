# train_models.py
import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

print("=== [ADIM 1] Orijinal Veri Seti Yukleniyor ===")
DATA_PATH = r"C:\Users\pc\Desktop\polar-risk-route-ai-main\arctic_advanced_dataset.csv"
df = pd.read_csv(DATA_PATH)

# Veri tiplerini guvenceye alıyoruz
df["date"] = pd.to_datetime(df["date"])
df["ice_type"] = df["ice_type"].astype(str)

print("=== [ADIM 2] Verideki Karakter Hataları Duzeltiliyor ===")
# Verideki 'yuksek', 'orta', 'dusuk' degerlerini hocanın arayuzunun bekledigi formata ceviriyoruz
mapping = {"dusuk": "Düşük", "orta": "Orta", "yuksek": "Yüksek"}
df["risk_class"] = df["risk_class"].map(mapping)

# Girdi Özellikleri (Hocanın app.py dosyasındaki 16 parametre ile birebir aynı)
num_cols = [
    "lat", "lon", "ice_concentration", "ice_thickness", "wind_speed",
    "temperature", "visibility", "ice_drift_speed", "ice_drift_direction",
    "wave_height", "current_speed", "current_direction", 
    "melting_rate", "accident_history_score", "ship_density"
]
cat_cols = ["ice_type"]

X = df[num_cols + cat_cols]
y_score = df["risk_score"]  # Regresyon hedefi (0-100 arası skor)
y_class = df["risk_class"]  # Sınıflandırma hedefi (Dusuk/Orta/Yuksek)

print("=== [ADIM 3] Orijinal Ön İsleme ve Pipeline Yapısı Kuruluyor ===")
# Eksik verileri medyan ile dolduran ve kategorik verileri encode eden ColumnTransformer hattı
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median'))]), num_cols),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), 
                          ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat_cols)
    ]
)

# 1. Model: Sayısal skor tahmini yapacak Regresyon Hattı
score_pipeline = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('model', RandomForestRegressor(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1))
])

# 2. Model: Risk sınıfı tahmini yapacak Sınıflandırma Hattı
class_pipeline = Pipeline(steps=[
    ('preprocess', preprocessor),
    ('model', RandomForestClassifier(n_estimators=50, max_depth=12, random_state=42, n_jobs=-1))
])

print("=== [ADIM 4] Yapay Zeka Modelleri Sıfırdan Egitiliyor ===")
score_pipeline.fit(X, y_score)
print("- Risk Skor Modeli eğitildi.")
class_pipeline.fit(X, y_class)
print("- Risk Sınıf Modeli eğitildi.")

print("=== [ADIM 5] Modeller .joblib Olarak Diske Kaydediliyor ===")
# Hocanın app.py kodunda yuklemeye calıstığı iki orijinal dosya ismiyle kaydediyoruz
joblib.dump(score_pipeline, "risk_score_model.joblib")
joblib.dump(class_pipeline, "risk_class_model.joblib")

print("\n==> BAŞARILI: Modeller sıfırdan eğitildi ve hocanın sistemine %100 uyumlu hale getirildi!")