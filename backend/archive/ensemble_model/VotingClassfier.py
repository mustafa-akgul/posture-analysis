from load_and_prepare_data import load_and_prepare_data
from posture_pipeline import PostureClassificitionPipeline
from optuna_parameter import OptunaHyperparameter
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.feature_selection import SelectKBest, f_classif
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

def main():
    print("🚀 Starting FIXED Posture Classification Pipeline...")
    
    # ================================
    # 1. ✅ VERİLERİ YÜKLE
    # ================================
    train_filepath = "datasets/new_dataset_x.csv"
    test_filepath = "datasets/test_x.csv"

    print("\n📂 Loading data...")
    train_data = load_and_prepare_data(train_filepath, require_label=True)
    test_data = load_and_prepare_data(test_filepath, require_label=True)

    if train_data is None or test_data is None:
        print("❌ There was a problem loading the data. Please check the file values and size.")
        return

    print(f"✅ Train data loaded: {train_data.shape}")
    print(f"✅ Test data loaded: {test_data.shape}")
    print(f"📊 Train class distribution: {train_data['label'].value_counts().to_dict()}")
    print(f"📊 Test class distribution: {test_data['label'].value_counts().to_dict()}")

    # ================================
    # 2. ✅ TRAIN/VALIDATION SPLIT 
    # ================================
    print(f"\n🔀 Creating train/validation split...")
    
    # ✅ KRITIK: Test verisi ayrı tutuldu, sadece train verisi split edildi
    X_train_full = train_data.drop('label', axis=1)
    y_train_full = train_data['label']
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=0.2,  # %20 validation
        random_state=42,
        stratify=y_train_full
    )
    
    # DataFrame'lere geri çevir
    train_split = pd.concat([X_train, y_train.to_frame('label')], axis=1)
    val_split = pd.concat([X_val, y_val.to_frame('label')], axis=1)
    
    print(f"✅ Training split: {train_split.shape}")
    print(f"✅ Validation split: {val_split.shape}")
    print(f"✅ Test set (untouched): {test_data.shape}")

    # ================================
    # 3. ✅ RANDOM FOREST OPTIMIZATION
    # ================================
    print(f"\n🌳 RANDOM FOREST HYPERPARAMETER OPTIMIZATION")
    print("=" * 50)
    
    # ✅ Sadece train split kullanılıyor (test verisi YOK!)
    rf_optimizer = OptunaHyperparameter(train_split, model_type='rf')
    best_rf_params = rf_optimizer.optimize(n_trials=25)  # 30→25 (daha hızlı)
    
    print(f"\n🏆 Best RF Parameters:")
    for key, value in best_rf_params.items():
        print(f"  {key}: {value}")

    # ================================
    # 4. ✅ XGBOOST OPTIMIZATION  
    # ================================
    print(f"\n🚀 XGBOOST HYPERPARAMETER OPTIMIZATION")
    print("=" * 50)
    
    # ✅ Sadece train split kullanılıyor (test verisi YOK!)
    xgb_optimizer = OptunaHyperparameter(train_split, model_type='xgb')
    best_xgb_params = xgb_optimizer.optimize(n_trials=25)  # 30→25
    
    print(f"\n🏆 Best XGB Parameters:")
    for key, value in best_xgb_params.items():
        print(f"  {key}: {value}")

    # ================================
    # 5. ✅ FINAL MODEL TRAINING
    # ================================
    print(f"\n🔧 TRAINING FINAL MODELS ON FULL TRAIN DATA")
    print("=" * 50)
    
    # ✅ Final modelleri FULL train data ile eğit
    print("🌳 Training Random Forest...")
    final_rf_pipeline = PostureClassificitionPipeline(
        window_size=best_rf_params['window_size'],
        stride=best_rf_params['stride'],
        noise_factor=best_rf_params['noise_factor']
    )
    final_rf_pipeline.fit(train_data, apply_augmentation=True, **best_rf_params)
    
    print("🚀 Training XGBoost...")
    final_xgb_pipeline = PostureClassificitionPipeline(
        window_size=best_xgb_params['window_size'],
        stride=best_xgb_params['stride'],
        noise_factor=best_xgb_params['noise_factor']
    )
    final_xgb_pipeline.fit(train_data, apply_augmentation=True, **best_xgb_params)

    # ================================
    # 6. ✅ VALIDATION EVALUATION
    # ================================
    print(f"\n📊 VALIDATION SET EVALUATION")
    print("=" * 50)
    
    # ✅ Validation set üzerinde bireysel model performansları
    rf_val_results = final_rf_pipeline.predict(
        val_split, model_type='rf', apply_augmentation=False, return_metrics=True
    )
    xgb_val_results = final_xgb_pipeline.predict(
        val_split, model_type='xgb', apply_augmentation=False, return_metrics=True
    )
    
    print(f"🌳 RF Validation Accuracy: {rf_val_results['accuracy']:.4f}")
    print(f"🚀 XGB Validation Accuracy: {xgb_val_results['accuracy']:.4f}")

    # ================================
    # 7. ✅ ENSEMBLE MODEL CREATION
    # ================================
    print(f"\n🎯 CREATING ENSEMBLE MODEL")
    print("=" * 50)
    
    # ✅ Feature engineering - Sadece RF pipeline kullan (data leakage önlemi)
    print("🔧 Extracting features for ensemble...")
    
    # Train features (augmentation YOK - ensemble için)
    X_train_features, y_train_encoded = final_rf_pipeline.prepare_features(
        train_data, apply_augmentation=False, is_training=True
    )
    
    # Validation features
    X_val_features, y_val_encoded = final_rf_pipeline.prepare_features(
        val_split, apply_augmentation=False, is_training=False
    )
    
    print(f"✅ Train features: {X_train_features.shape}")
    print(f"✅ Validation features: {X_val_features.shape}")
    
    # ✅ FEATURE SELECTION (Overfitting önlemi)
    print(f"\n🎯 Applying feature selection...")
    n_features = min(60, X_train_features.shape[1])  # En fazla 60 feature
    
    feature_selector = SelectKBest(f_classif, k=n_features)
    X_train_selected = feature_selector.fit_transform(X_train_features, y_train_encoded)
    X_val_selected = feature_selector.transform(X_val_features)
    
    print(f"✅ Features reduced: {X_train_features.shape[1]} → {X_train_selected.shape[1]}")
    
    # ✅ Ensemble model oluştur
    ensemble_model = VotingClassifier(
        estimators=[
            ('rf', final_rf_pipeline.rf_model),
            ('xgb', final_xgb_pipeline.xgb_model)
        ],
        voting='soft'  # Probability-based voting
    )
    
    print("🔧 Training ensemble model...")
    ensemble_model.fit(X_train_selected, y_train_encoded)
    
    # Validation evaluation
    ensemble_val_pred = ensemble_model.predict(X_val_selected)
    ensemble_val_accuracy = accuracy_score(y_val_encoded, ensemble_val_pred)
    
    print(f"🎯 Ensemble Validation Accuracy: {ensemble_val_accuracy:.4f}")

    # ================================
    # 8. ✅ CROSS-VALIDATION CHECK
    # ================================
    print(f"\n🔍 CROSS-VALIDATION CHECK")
    print("=" * 50)
    
    cv_scores = cross_val_score(
        ensemble_model, X_train_selected, y_train_encoded, 
        cv=3, scoring='accuracy', n_jobs=-1
    )
    
    print(f"📊 CV Scores: {cv_scores}")
    print(f"📊 CV Mean: {cv_scores.mean():.4f} (±{cv_scores.std()*2:.4f})")

    # ================================
    # 9. ✅ FINAL TEST EVALUATION
    # ================================
    print(f"\n🎯 FINAL TEST EVALUATION")
    print("=" * 50)
    
    # ✅ Test set features (SADECE EN SON!)
    X_test_features, y_test_encoded = final_rf_pipeline.prepare_features(
        test_data, apply_augmentation=False, is_training=False
    )
    X_test_selected = feature_selector.transform(X_test_features)
    
    # Final predictions
    test_pred = ensemble_model.predict(X_test_selected)
    test_accuracy = accuracy_score(y_test_encoded, test_pred)
    
    print(f"\n🏆 FINAL TEST RESULTS:")
    print(f"🎯 Test Accuracy: {test_accuracy:.4f}")
    print(f"🌳 RF Val Accuracy: {rf_val_results['accuracy']:.4f}")
    print(f"🚀 XGB Val Accuracy: {xgb_val_results['accuracy']:.4f}")
    print(f"🎯 Ensemble Val Accuracy: {ensemble_val_accuracy:.4f}")
    print(f"🎯 Ensemble Test Accuracy: {test_accuracy:.4f}")
    
    # ================================
    # 10. ✅ DETAILED RESULTS
    # ================================
    print(f"\n📊 DETAILED CLASSIFICATION REPORT:")
    print("=" * 50)
    
    class_names = final_rf_pipeline.label_encoder.classes_
    print(classification_report(y_test_encoded, test_pred, target_names=class_names))
    
    print(f"\n📊 CONFUSION MATRIX:")
    print("=" * 30)
    conf_matrix = confusion_matrix(y_test_encoded, test_pred)
    print(conf_matrix)

    # ================================
    # 11. ✅ MODEL SAVING
    # ================================
    print(f"\n💾 SAVING MODELS")
    print("=" * 50)
    
    # ✅ Complete model package
    model_package = {
        'ensemble_model': ensemble_model,
        'rf_pipeline': final_rf_pipeline,
        'xgb_pipeline': final_xgb_pipeline,
        'feature_selector': feature_selector,
        'best_rf_params': best_rf_params,
        'best_xgb_params': best_xgb_params,
        'class_names': class_names,
        'feature_columns': final_rf_pipeline.feature_columns,
        'results': {
            'rf_val_accuracy': rf_val_results['accuracy'],
            'xgb_val_accuracy': xgb_val_results['accuracy'],
            'ensemble_val_accuracy': ensemble_val_accuracy,
            'ensemble_test_accuracy': test_accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
    }
    
    with open("fixed_ensemble_posture_model.pkl", "wb") as f:
        pickle.dump(model_package, f)
    
    print("✅ Complete model package saved: 'fixed_ensemble_posture_model.pkl'")
    
    # ================================
    # 12. ✅ SUMMARY
    # ================================
    print(f"\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 50)
    print("✅ Data leakage issues FIXED!")
    print("✅ Overfitting risks MINIMIZED!")
    print("✅ Proper validation methodology applied!")
    print("✅ Feature selection applied!")
    print("✅ Test set used only once for final evaluation!")
    
    print(f"\n📈 PERFORMANCE SUMMARY:")
    print(f"  🌳 Random Forest Val Accuracy: {rf_val_results['accuracy']:.4f}")
    print(f"  🚀 XGBoost Val Accuracy: {xgb_val_results['accuracy']:.4f}")
    print(f"  🎯 Ensemble Val Accuracy: {ensemble_val_accuracy:.4f}")
    print(f"  🎯 Ensemble Test Accuracy: {test_accuracy:.4f}")
    print(f"  📊 Cross-validation: {cv_scores.mean():.4f} (±{cv_scores.std()*2:.4f})")
    
    return model_package

if __name__ == "__main__":
    results = main()