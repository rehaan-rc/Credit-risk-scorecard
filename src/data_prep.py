import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_and_clean_data(filepath="cs-training.csv"):
    df = pd.read_csv(filepath)
    
    # Drop the unnamed index column if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
        
    # Rename target for clarity
    target_col = "SeriousDlqin2yrs"
    
    # Basic hygiene: remove impossible age values (e.g., age = 0)
    df = df[df["age"] >= 18].copy()
    
    # Cap extreme spikes at 99th percentile or realistic economic bounds
    # (Leave NaNs intact so optbinning treats them as a separate risk bin)
    df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(upper=5.0)
    df["DebtRatio"] = df["DebtRatio"].clip(upper=5.0)
    
    # Features & Target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Stratified 70/30 split BEFORE any binning to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    
    print(f"Train shape: {X_train.shape} | Default rate: {y_train.mean():.4%}")
    print(f"Test shape:  {X_test.shape} | Default rate: {y_test.mean():.4%}")
    return X_train, X_test, y_train, y_test

X_train, X_test, y_train, y_test = load_and_clean_data("cs-training.csv")
