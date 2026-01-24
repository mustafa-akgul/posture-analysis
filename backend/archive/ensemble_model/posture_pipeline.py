import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle
from scipy.stats import skew, kurtosis
from scipy.signal import find_peaks
from collections import Counter
from sklearn.model_selection import train_test_split


class PostureClassificitionPipeline:
    def __init__(self, window_size=20, stride=6, noise_factor=0.1):
        self.window_size = window_size
        self.stride = stride
        self.noise_factor = noise_factor
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.rf_model = None
        self.xgb_model = None
        self.is_fitted = False
        self.feature_columns = None
    # modelin anlık değil pattern bazlı çalışması için sliding window yaklaşımı kullanılıyor. 
    def _sliding_window(self, df, apply_augmentation=True, has_labels=True):
        windows = []
        labels = []
        for start in range(0, len(df) - self.window_size + 1, self.stride):
            window = df.iloc[start:start + self.window_size].copy()

            if has_labels:
                dominant_label = window['label'].mode()[0]
                labels.append(dominant_label)
            else:
                labels.append(None)
            windows.append(window)

        print(f'Sliding window result : {len(windows)}')

        
        if apply_augmentation and has_labels:
            windows, labels = self._balanced_augment_data(windows, labels)
            print(f'After augmentation number of windows : {len(windows)}')
        elif apply_augmentation and not has_labels:
            print("Warning: Data augmentation skipped as no labels are available for this dataset for prediction.")

        return windows, labels
    
    # sınıf dengesine göre veri artırma yapılıyor.
    def _balanced_augment_data(self, windows, labels):
        
        label_counts = Counter(labels)
        max_count = max(label_counts.values())

        print(f"Original class distribution: {dict(label_counts)}")

        augmented_windows = []
        augmented_labels = []

        #gürültü ve ölçekleme artırma işlemleri yapılıyor.
        for window, label in zip(windows, labels):
            
            augmented_windows.append(window)
            augmented_labels.append(label)

            class_ratio = max_count / label_counts[label]
            if class_ratio > 1.2:  
                augment_count = min(int(class_ratio), 3)  

                for aug_idx in range(augment_count):
                    
                    if aug_idx == 0 or augment_count > 1:
                        noisy_window = window.copy()
                        for col in ['x', 'y', 'z']:
                            if col in window.columns:
                                noise_factor_adj = self.noise_factor * (1 + aug_idx * 0.1)
                                noise = np.random.normal(0, noise_factor_adj * window[col].std(), len(window))
                                noisy_window[col] += noise
                        augmented_windows.append(noisy_window)
                        augmented_labels.append(label)

                    
                    if aug_idx == 1 or augment_count > 2:
                        scaled_window = window.copy()
                        scale_factor = np.random.uniform(0.98, 1.02)
                        for col in ['x', 'y', 'z']:
                            if col in window.columns:
                                scaled_window[col] *= scale_factor
                        augmented_windows.append(scaled_window)
                        augmented_labels.append(label)

        
        final_counts = Counter(augmented_labels)
        print(f"After balanced augmentation: {dict(final_counts)}")
        
        return augmented_windows, augmented_labels
    
    # 3 Farklı eksende + Magnitude özellikleri ile 94 adet özellik çıkarılıyor.
    def _extract_features(self, windows, labels, has_labels=True):
        
        features_list = []
        for i, window in enumerate(windows):
            feat_dict = {}
            if has_labels and labels[i] is not None:
                feat_dict['label'] = labels[i]

            # 1- Temel özellikler
            for axis in ['x', 'y', 'z']:
                if axis in window.columns:
                    data = window[axis].values
                    if len(data) == 0:
                        continue

                    feat_dict[f'{axis}_mean'] = window[axis].mean()
                    feat_dict[f'{axis}_std'] = window[axis].std()
                    feat_dict[f'{axis}_min'] = window[axis].min()
                    feat_dict[f'{axis}_max'] = window[axis].max()
                    feat_dict[f'{axis}_median'] = window[axis].median()
                    feat_dict[f'{axis}_skew'] = skew(data) # asimetri ölçer (sağa sola eğik mi?)
                    feat_dict[f'{axis}_kurtosis'] = kurtosis(data) # hareketin sivriliğini ölçer (yumuşak mı sert mi?)
                    feat_dict[f'{axis}_mad'] = np.median(np.abs(data - np.median(data)))
                    feat_dict[f'{axis}_rms'] = np.sqrt(np.mean(data ** 2))

                    # Sıfır geçiş oranı: işaret değişimi sayısı / uzunluk (titreşim/kararsızlık göstergesi).
                    zcr = np.where(np.diff(np.sign(data)))[0]
                    feat_dict[f'{axis}_zcr'] = len(zcr) / len(data) if len(data) > 1 else 0

                    # Yayılım ölçüleri
                    feat_dict[f'{axis}_range'] = np.max(data) - np.min(data)
                    feat_dict[f'{axis}_iqr'] = np.percentile(data, 75) - np.percentile(data, 25)
                    feat_dict[f'{axis}_p90'] = np.percentile(data, 90)

                    # Hareket analizi
                    if len(data) > 2:
                        velocity = np.diff(data) * 50
                        feat_dict[f'{axis}_velocity_mean'] = np.mean(np.abs(velocity))
                        feat_dict[f'{axis}_velocity_std'] = np.std(velocity)

                        if len(velocity) > 1:
                            acceleration = np.diff(velocity) * 50
                            feat_dict[f'{axis}_accel_mean'] = np.mean(np.abs(acceleration))
                            feat_dict[f'{axis}_accel_std'] = np.std(acceleration)

                    # Sinyal kararlılığı
                    peaks, _ = find_peaks(np.abs(data), height=np.std(data))
                    feat_dict[f'{axis}_peak_count'] = len(peaks) / len(data)

                    if len(data) > 1:
                        diff_data = np.diff(data)
                        feat_dict[f'{axis}_variability'] = np.sum(np.abs(diff_data)) / len(data)

            # Magnitude özellikleri
            if all(col in window.columns for col in ['x', 'y', 'z']):
                magnitude = np.sqrt(window['x'] ** 2 + window['y'] ** 2 + window['z'] ** 2)

                feat_dict['magnitude_mean'] = magnitude.mean()
                feat_dict['magnitude_std'] = magnitude.std()
                feat_dict['magnitude_min'] = magnitude.min()
                feat_dict['magnitude_max'] = magnitude.max()
                feat_dict['magnitude_median'] = magnitude.median()
                feat_dict['magnitude_rms'] = np.sqrt(np.mean(magnitude ** 2))
                feat_dict['magnitude_range'] = np.max(magnitude) - np.min(magnitude)

                # Aktivite yoğunluğu 
                feat_dict['sma'] = np.sum(np.abs(window['x']) + np.abs(window['y']) + np.abs(window['z']))
                feat_dict['total_energy'] = np.sum(magnitude ** 2)

                # Postur eğim açıları **
                feat_dict['tilt_forward'] = np.arctan2(np.mean(window['x']), np.mean(window['z'])) * 180 / np.pi
                feat_dict['tilt_side'] = np.arctan2(np.mean(window['y']), np.mean(window['z'])) * 180 / np.pi

                # Salınım özellikleri
                dx = np.diff(window['x'])
                dy = np.diff(window['y'])
                path_length = np.sum(np.sqrt(dx ** 2 + dy ** 2))
                feat_dict['sway_path_length'] = path_length

                sway_area = (np.max(window['x']) - np.min(window['x'])) * (np.max(window['y']) - np.min(window['y']))
                feat_dict['sway_area'] = sway_area

            # Korelasyon özellikleri
            if all(col in window.columns for col in ['x', 'y', 'z']):
                feat_dict['corr_xy'] = np.corrcoef(window['x'], window['y'])[0, 1]
                feat_dict['corr_xz'] = np.corrcoef(window['x'], window['z'])[0, 1]
                feat_dict['corr_yz'] = np.corrcoef(window['y'], window['z'])[0, 1]

                # NaN değerleri 0 ile dolduruluyor
                for key in ['corr_xy', 'corr_xz', 'corr_yz']:
                    if np.isnan(feat_dict[key]):
                        feat_dict[key] = 0

            # FFT özellikleri 
            for axis in ['x', 'y', 'z']:
                if axis in window.columns and not window[axis].empty:
                    signal = window[axis].values
                    fft_features = self._calc_fft_features(signal)
                    feat_dict[f'{axis}_dom_freq'] = fft_features[0]
                    feat_dict[f'{axis}_spec_energy'] = fft_features[1]
                    feat_dict[f'{axis}_spec_centroid'] = fft_features[2]

                    # Kritik frekans bantları
                    fft_vals = np.fft.rfft(signal)
                    fft_freq = np.fft.rfftfreq(len(signal), d=1 / 50)
                    fft_magnitude = np.abs(fft_vals)

                    if len(fft_magnitude) > 0:
                        low_band = (fft_freq <= 2)
                        mid_band = (fft_freq > 2) & (fft_freq <= 8)
                        high_band = (fft_freq > 8) & (fft_freq <= 20)

                        feat_dict[f'{axis}_low_freq_power'] = np.sum(fft_magnitude[low_band] ** 2)
                        feat_dict[f'{axis}_mid_freq_power'] = np.sum(fft_magnitude[mid_band] ** 2)
                        feat_dict[f'{axis}_high_freq_power'] = np.sum(fft_magnitude[high_band] ** 2)

                        high_power = feat_dict[f'{axis}_high_freq_power']
                        feat_dict[f'{axis}_stability_ratio'] = feat_dict[f'{axis}_low_freq_power'] / (high_power + 1e-10)

            features_list.append(feat_dict)

        return pd.DataFrame(features_list)

    # Özellikler çıkarıldıktan sonra modelin eğitilmesi için veriler hazırlanıyor.
    def prepare_features(self, df, apply_augmentation=True, is_training=False):
        
        print(f"Preparing features for data: {df.shape}")

        df_clean = df.drop_duplicates().reset_index(drop=True)
        if df_clean.isnull().sum().sum() > 0:
            df_clean = df_clean.fillna(method='ffill').fillna(method='bfill')

        has_labels = 'label' in df_clean.columns
        windows, labels = self._sliding_window(df_clean, apply_augmentation, has_labels)
        features_df = self._extract_features(windows, labels, has_labels)

        if has_labels:
            X = features_df.drop('label', axis=1)
            y = features_df['label']

            
            if is_training or not self.is_fitted:
                y_encoded = self.label_encoder.fit_transform(y)
                X_scaled = self.scaler.fit_transform(X)
                self.feature_columns = X.columns.tolist()
            else:
                y_encoded = self.label_encoder.transform(y)
                X_scaled = self.scaler.transform(X)

            return X_scaled, y_encoded
        else:
            if not self.is_fitted:
                raise ValueError("Pipeline must be fitted first for inference!")
            X_scaled = self.scaler.transform(features_df)
            return X_scaled
    
    # Tek eksen sinyal için FFT tabanlı üç temel özellik hesaplar
    def _calc_fft_features(self, signal):
        
        if len(signal) < 4:
            return [0, 0, 0]

        fft_vals = np.fft.rfft(signal)
        fft_freq = np.fft.rfftfreq(len(signal), d=1 / 50)
        fft_magnitude = np.abs(fft_vals)

        if len(fft_magnitude) == 0 or np.sum(fft_magnitude) == 0:
            return [0, 0, 0]

        # Dominant frequency
        dominant_freq = fft_freq[np.argmax(fft_magnitude)]

        # Spectral energy
        spectral_energy = np.sum(fft_magnitude ** 2)

        # Spectral centroid
        spectral_centroid = np.sum(fft_freq * fft_magnitude) / np.sum(fft_magnitude)

        return dominant_freq, spectral_energy, spectral_centroid

    # Modelin eğitilmesi için ana fonksiyon
    def fit(self, df, apply_augmentation=True, **model_params):
        print(f"Basic level size : {df.shape}")
        df_clean = df.drop_duplicates().reset_index(drop=True)
        print(f"Size after cleaning: {df_clean.shape}")

        if df_clean.isnull().sum().sum() > 0:
            df_clean = df_clean.fillna(method='ffill').fillna(method='bfill')

        # Sliding window + özellik çıkarma
        windows, labels = self._sliding_window(df_clean, apply_augmentation, has_labels=True)
        features_df = self._extract_features(windows, labels, has_labels=True)

        X = features_df.drop('label', axis=1)
        y = features_df['label']

        self.feature_columns = X.columns.tolist()
        y_encoded = self.label_encoder.fit_transform(y)
        print(f"Classes: {list(self.label_encoder.classes_)}")
        print(f"Class distribution: {pd.Series(y).value_counts().to_dict()}")

        # 🔹 Train / Validation Split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y_encoded, test_size=0.2, stratify=y_encoded, random_state=42
        )

        # 🔹 Scaler sadece train'e fitlenir
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)

        # Random Forest Model
        rf_params = {
            'n_estimators': model_params.get('rf_n_estimators', 100),
            'max_depth': model_params.get('rf_max_depth', 10),
            'min_samples_split': model_params.get('rf_min_samples_split', 5),
            'min_samples_leaf': model_params.get('rf_min_samples_leaf', 2),
            'class_weight': model_params.get('rf_class_weight', None),
            'random_state': 42
        }
        self.rf_model = RandomForestClassifier(**rf_params)
        self.rf_model.fit(X_train_scaled, y_train)

        # XGBoost Model
        xgb_params = {
            'n_estimators': model_params.get('xgb_n_estimators', 100),
            'max_depth': model_params.get('xgb_max_depth', 6),
            'learning_rate': model_params.get('xgb_learning_rate', 0.1),
            'subsample': model_params.get('xgb_subsample', 1.0),
            'colsample_bytree': model_params.get('xgb_colsample_bytree', 1.0),
            'objective': 'multi:softprob',
            'num_class': len(self.label_encoder.classes_),
            'eval_metric': 'mlogloss',
            'use_label_encoder': False,
            'random_state': 42
        }
        self.xgb_model = XGBClassifier(**xgb_params)
        sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
        self.xgb_model.fit(X_train_scaled, y_train, sample_weight=sample_weights)

        # Opsiyonel: Validation ile performans kontrolü
        print("Validation Accuracy (RF):", self.rf_model.score(X_val_scaled, y_val))
        print("Validation Accuracy (XGB):", self.xgb_model.score(X_val_scaled, y_val))

        self.is_fitted = True
        print("Pipeline train is completed!")
        return self

    # Modelin tahmin yapması için ana fonksiyon
    def predict(self, df, model_type='rf', apply_augmentation=False, return_metrics=False):
       
        if not self.is_fitted:
            raise ValueError("Pipeline must be trained first.")
        print(f"Starting prediction ({model_type} with model)...")
        print(f"Test data size: {df.shape}")

        df_clean = df.drop_duplicates().reset_index(drop=True)
        has_labels_in_input = 'label' in df_clean.columns

        windows, labels = self._sliding_window(df_clean, apply_augmentation=False, has_labels=has_labels_in_input)

        if not windows:
            print("Kayan pencere oluşturulamadı, tahmin atlanıyor.")
            return {'predictions': [], 'probabilities': []}

        features_df = self._extract_features(windows, labels, has_labels=has_labels_in_input)

        X = features_df.drop('label', axis=1, errors='ignore')

        missing_features = set(self.feature_columns) - set(X.columns)
        if missing_features:
            print(f"Warning: features were missed: {missing_features}. Filling with 0.")
            for feature in missing_features:
                X[feature] = 0

        X = X[self.feature_columns]
        X_scaled = self.scaler.transform(X)

        if model_type == 'rf':
            model = self.rf_model
        elif model_type == 'xgb':
            model = self.xgb_model
        else:
            raise ValueError("Model type had to be 'rf' or 'xgb'!")

        y_pred_encoded = model.predict(X_scaled)
        y_pred_proba = model.predict_proba(X_scaled)
        y_pred = self.label_encoder.inverse_transform(y_pred_encoded)

        results = {
            'predictions': y_pred,
            'probabilities': y_pred_proba,
        }

        if has_labels_in_input and return_metrics:
            y_true = features_df['label']
            y_true_encoded = self.label_encoder.transform(y_true)

            results['true_labels'] = y_true.values
            results['accuracy'] = accuracy_score(y_true_encoded, y_pred_encoded)
            results['confusion_matrix'] = confusion_matrix(y_true_encoded, y_pred_encoded)
            results['classification_report'] = classification_report(
                y_true_encoded,
                y_pred_encoded,
                target_names=self.label_encoder.classes_
            )
            print(f"Prediction is completed. Accuracy: {results['accuracy']:.4f}")
        else:
            print("Prediction is completed. No ground truth labels provided or metrics not requested.")

        return results

    def save_pipeline(self, filepath):
        if not self.is_fitted:
            raise ValueError("Pipeline must be trained first!")
        pipeline_data = {
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'rf_model': self.rf_model,
            'xgb_model': self.xgb_model,
            'feature_columns': self.feature_columns,
            'window_size': self.window_size,
            'stride': self.stride,
            'noise_factor': self.noise_factor
        }
        with open(filepath, 'wb') as f:
            pickle.dump(pipeline_data, f)
        print(f"Pipeline is saved: {filepath}")

    def load_pipeline(self, filepath):
        with open(filepath, 'rb') as f:
            pipeline_data = pickle.load(f)
        self.scaler = pipeline_data['scaler']
        self.label_encoder = pipeline_data['label_encoder']
        self.rf_model = pipeline_data['rf_model']
        self.xgb_model = pipeline_data['xgb_model']
        self.feature_columns = pipeline_data['feature_columns']
        self.window_size = pipeline_data['window_size']
        self.stride = pipeline_data['stride']
        self.noise_factor = pipeline_data['noise_factor']
        self.is_fitted = True
        print(f"Pipeline is loaded: {filepath}")