import pandas as pd
import numpy as np

def load_and_prepare_data(filepath, require_label=True, check_balance=True, convert_dtypes=True, dropna_strategy="drop"):
    """
    CSV verisini yükler, gerekli sütunları kontrol eder, tip dönüşümü ve eksik değer işlemesini yapar.
    
    :param filepath: CSV dosya yolu
    :param require_label: Etiket sütunu zorunlu mu?
    :param check_balance: Sınıf dengesini kontrol et
    :param convert_dtypes: Sayısal sütunları otomatik float tipine dönüştür
    :param dropna_strategy: 'drop', 'mean', 'zero', None
    :return: Temizlenmiş DataFrame
    """
    df = pd.read_csv(filepath)
    print(f"[INFO] Data loaded successfully: {df.shape}")

    # Gerekli sütun kontrolü
    required_coords = ['x', 'y', 'z']
    requirement_columns = required_coords[:]
    if require_label:
        requirement_columns.append('label')
    
    missing_columns = [col for col in requirement_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # Tip dönüşümü
    if convert_dtypes:
        for col in required_coords:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Eksik değer işlemesi
    total_missing = df.isnull().sum().sum()
    if total_missing > 0:
        print(f"[WARNING] Found {total_missing} missing values.")
        if dropna_strategy == "drop":
            df = df.dropna()
        elif dropna_strategy == "mean":
            df = df.fillna(df.mean())
        elif dropna_strategy == "zero":
            df = df.fillna(0)
        print(f"[INFO] Missing values handled. New shape: {df.shape}")

    # Sınıf dağılımı
    if require_label:
        class_counts = df['label'].value_counts()
        print(f"[INFO] Class distribution:\n{class_counts}")
        if check_balance:
            imbalance_ratio = class_counts.max() / class_counts.min()
            if imbalance_ratio > 2:
                print(f"[WARNING] Significant class imbalance detected (max/min ratio = {imbalance_ratio:.2f})")

    return df
