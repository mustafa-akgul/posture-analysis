import pandas as pd
import pickle
from load_and_prepare_data import load_and_prepare_data

model = 'ensemble'
data = 'k'
model_path = f"fixed_ensemble_posture_model.pkl"
test_df_path = f"datasets/{data}.csv"

# Veri yükleme
test_df = load_and_prepare_data(test_df_path, require_label=False)
if test_df is None:
    print("Dosya yüklenemedi. Lütfen dosya yolunu kontrol edin.")
    exit()

print("\n--- Optimize edilmiş modeli yükleme ---")
with open(model_path, "rb") as f:
    model_package = pickle.load(f)

# Kaydedilmiş nesneleri yükleme
ensemble_model = model_package['ensemble_model']
rf_pipeline = model_package['rf_pipeline']
feature_selector = model_package['feature_selector']
label_encoder = rf_pipeline.label_encoder

# Özellik çıkarımı ve ön işleme (pipeline ile)
X_test_scaled = rf_pipeline.prepare_features(
    test_df, apply_augmentation=False, is_training=False
)

# Özellik seçimi
X_test_selected = feature_selector.transform(X_test_scaled)

# Ensemble modeli ile tahmin yapma
predictions_encoded = ensemble_model.predict(X_test_selected)

# Tahminleri sayısal etiketlerden metin etiketlerine dönüştürme
predictions_labels = label_encoder.inverse_transform(predictions_encoded)

print("\nTahmin Sonuçları:")
print(predictions_labels)

# Tahminleri yeni bir dosyaya kaydetme
predictions_df = pd.DataFrame(predictions_labels, columns=['predicted_label'])
predictions_df.to_csv(f"predictions/{data}_{model}_predictions.csv", index=False)
print(f"\nTahminler 'predictions/{data}_{model}_predictions.csv' dosyasına kaydedildi.")