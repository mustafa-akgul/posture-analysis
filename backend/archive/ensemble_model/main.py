from load_and_prepare_data import load_and_prepare_data
from posture_pipeline import PostureClassificitionPipeline
from optuna_parameter import OptunaHyperparameter


train_filepath = "datasets/new_dataset_x.csv"
test_filepath = "datasets/test_x.csv" 

# Eğitim verisi etiketli olmalı
train_data = load_and_prepare_data(train_filepath, require_label=True) 
# Test verisi etiketsiz olmalı
test_data = load_and_prepare_data(test_filepath, require_label=True) 

if train_data is None:
    print("There was a problem loading the training data. Please check the file values and size.")
    exit() # Eğitim verisi yüklenemezse programdan çık

#random forest optimization
rf_optimizer = OptunaHyperparameter(train_data,test_data,model_type='rf')
rf_optimizer.optimize(n_trials=50)
best_rf_params = rf_optimizer.get_best_params()

# En iyi RF parametreleriyle final modelin eğitimi
final_rf_pipeline = PostureClassificitionPipeline(
    window_size=best_rf_params['window_size'],
    stride=best_rf_params['stride'], # Düzeltme burada
    noise_factor=best_rf_params['noise_factor']
)
final_rf_pipeline.fit(train_data, apply_augmentation=True,**best_rf_params)

print("\n--- Final Random Forest Model Testing ---")
final_rf_results = final_rf_pipeline.predict(test_data, model_type='rf', apply_augmentation=False, return_metrics=True)
print("\nEn İyi Parametrelerle Random Forest Sonuçları:")
print(f"Accuracy: {final_rf_results['accuracy']:.4f}")
print("Classification Report:\n", final_rf_results['classification_report'])

final_rf_model_save_path = "optimized_rf_posture_pipeline.pkl"
final_rf_pipeline.save_pipeline(final_rf_model_save_path)
print(f"\nOptimize Edilmiş Random Forest Pipeline şuraya kaydedildi: {final_rf_model_save_path}")


#xgboot optimizer
xgb_optimizer = OptunaHyperparameter(train_data, test_data, model_type='xgb')
xgb_optimizer.optimize(n_trials=50)
best_xgb_params = xgb_optimizer.get_best_params()

# En iyi XGBoost parametreleriyle final modelin eğitimi
final_xgb_pipeline = PostureClassificitionPipeline(
    window_size=best_xgb_params['window_size'],
    stride=best_xgb_params['stride'], # Düzeltme burada
    noise_factor=best_xgb_params['noise_factor']
)
final_xgb_pipeline.fit(train_data, apply_augmentation=True,**best_xgb_params)

print("\n--- Final XGBoost Model Testing ---")
final_xgb_results = final_xgb_pipeline.predict(test_data, model_type='xgb', apply_augmentation=False, return_metrics=True)
print("\nEn İyi Parametrelerle XGBoost Sonuçları:")
print(f"Accuracy: {final_xgb_results['accuracy']:.4f}")
print("Classification Report:\n", final_xgb_results['classification_report'])

final_xgb_model_save_path = "optimized_xgb_posture_pipeline.pkl"
final_xgb_pipeline.save_pipeline(final_xgb_model_save_path)
print(f"\nOptimize Edilmiş XGBoost Pipeline şuraya kaydedildi: {final_xgb_model_save_path}")
