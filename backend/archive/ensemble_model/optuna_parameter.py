import optuna
from optuna.pruners import MedianPruner
from sklearn.model_selection import StratifiedKFold
import numpy as np
from posture_pipeline import PostureClassificitionPipeline

class OptunaHyperparameter:
    def __init__(self, train_data, model_type='rf'):
        self.train_data = train_data
        self.model_type = model_type
        self.study = None
        self.best_params = None
        self.best_value = None

    def _objective(self, trial):
        window_size = trial.suggest_int('window_size', 15, 25, step=5)
        stride = trial.suggest_int('stride', 5, 10, step=1)
        noise_factor = trial.suggest_float('noise_factor', 0.05, 0.15, step=0.01)

        params = {}
        if self.model_type == 'rf':
            params['rf_n_estimators'] = trial.suggest_int('rf_n_estimators', 50, 150, step=25)
            params['rf_max_depth'] = trial.suggest_int('rf_max_depth', 6, 15, step=2)
            params['rf_min_samples_split'] = trial.suggest_int('rf_min_samples_split', 5, 15, step=2)
            params['rf_min_samples_leaf'] = trial.suggest_int('rf_min_samples_leaf', 2, 8, step=1)
            params['rf_class_weight'] = 'balanced'
        elif self.model_type == 'xgb':
            params['xgb_n_estimators'] = trial.suggest_int('xgb_n_estimators', 50, 150, step=25)
            params['xgb_max_depth'] = trial.suggest_int('xgb_max_depth', 3, 8, step=1)
            params['xgb_learning_rate'] = trial.suggest_float('xgb_learning_rate', 0.05, 0.2, step=0.01)
            params['xgb_subsample'] = trial.suggest_float('xgb_subsample', 0.7, 0.9, step=0.05)
            params['xgb_colsample_bytree'] = trial.suggest_float('xgb_colsample_bytree', 0.7, 0.9, step=0.05)

        labels = self.train_data['label']
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        cv_scores = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(self.train_data, labels)):
            train_fold = self.train_data.iloc[train_idx].reset_index(drop=True)
            val_fold = self.train_data.iloc[val_idx].reset_index(drop=True)

            pipeline = PostureClassificitionPipeline(
                window_size=window_size,
                stride=stride,
                noise_factor=noise_factor
            )
            pipeline.fit(train_fold, apply_augmentation=True, **params)
            results = pipeline.predict(
                val_fold,
                model_type=self.model_type,
                apply_augmentation=False,
                return_metrics=True
            )

            fold_acc = results['accuracy']
            cv_scores.append(fold_acc)

            trial.report(fold_acc, fold)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

            del pipeline

        mean_score = np.mean(cv_scores)
        std_score = np.std(cv_scores)

        if std_score > 0.1:
            penalty = std_score * 0.5
            return mean_score - penalty

        return mean_score

    def optimize(self, n_trials=30):
        print(f"\n--- 🚀 Optuna Optimization Started for {self.model_type.upper()} Model ---")
        print(f"Dataset shape: {self.train_data.shape}")

        self.study = optuna.create_study(
            direction='maximize',
            study_name=f'Simplified_Posture_{self.model_type.upper()}',
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10, interval_steps=1)
        )

        self.study.optimize(self._objective, n_trials=n_trials, show_progress_bar=True)

        self.best_params = self.study.best_params
        self.best_value = self.study.best_value

        print("\n--- ✅ Optimization Completed ---")
        print(f"🏆 Best CV Accuracy: {self.best_value:.4f}")
        print(f"📈 Best Trial: #{self.study.best_trial.number}")

        print("\n✨ Optimal Hyperparameters:")
        for key, value in self.best_params.items():
            print(f"  • {key}: {value}")

        return self.best_params
