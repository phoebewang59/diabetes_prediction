import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_clean_data(file_path, target_column='outcome'):
    """
    Load data and replace all zeros with the median of the column.
    """
    df = pd.read_csv(file_path)

    # Handle camelCase (e.g., bloodPressure -> blood_Pressure)
    df.columns = df.columns.str.replace(r'([a-z0-9])([A-Z])', r'\1_\2', regex=True)

    # Normalization, lowercase and strip out underscores, spaces, and dashes
    df.columns = df.columns.str.lower().str.replace(' ', '_').str.replace('-', '_')

    # Clean the target column in case the user passed it capitalized
    target_column = target_column.lower().replace(' ', '_').replace('-', '_')

    # Select all the numerical columns (ints, floats)
    numeric_cols = df.select_dtypes(include=[np.number]).columns.drop(target_column, errors='ignore')

    for col in numeric_cols:
        if (df[col] == 0).any() and df[col].median() > 0:
            # Replace 0 with NaN
            df[col] = df[col].replace(0, np.nan)

            # Replace NaN with the median
            df[col] = df[col].fillna(df[col].median())
    
    return df

def engineer_features(df):
    """
    Feature engineering.
    Translating physiological and clinical risk combinations into predictive features.
    """
    # Metabolic Risk Score (interaction feature)
    # High glucose is dangerous, but high glucose AND high blood pressure combined
    # multiply the risk of cardiovascular and diabetic complications.
    if 'glucose' in df.columns and 'blood_pressure' in df.columns:
        df['metabolic_risk_score'] = df['glucose'] * df['blood_pressure']
    
    # Binary Clinical Thresholds (categorical indicators)
    # In medicine, crossing a specific physiological threshold changes your risk profile instantly.
    # A BMI of 30+ is the official clinical threshold for obesity.
    if 'bmi' in df.columns:
        df['is_obese'] = (df['bmi'] >= 30).astype(int)
    
    # Insulin Efficiency proxy (ratio feature)
    # Insulin's job is to clear glucose from the blood. If a patient has high insulin
    # but STILL has high glucose, it strongly indicates insulin resistance.
    if 'glucose' in df.columns and 'insulin' in df.columns:
        df['insulin_glucose_ratio'] = df['insulin'] / (df['glucose'] + 1e-5)
    
    return df

def prepare_model_arrays(df, target_column='outcome'):
    """
    Split and Scale.
    Prepares clean, normalized arrays ready for Scikit-Learn training.
    """
    target_column = target_column.lower().replace(' ', '_').replace('-', '_')

    X = df.drop(columns=[target_column], errors='ignore')
    y = df[target_column]

    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Training shape: {X_train_scaled.shape}")
    return X_train_scaled, X_test_scaled, y_train, y_test, feature_names

if __name__ == "__main__":
    data_path = "data/diabetes.csv"
    test_df = load_and_clean_data(data_path)
    test_df = engineer_features(test_df)
    print("Columns after engineering:", test_df.columns.tolist())