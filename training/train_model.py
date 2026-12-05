"""
train_model.py
Trains an MLPClassifier on the landmark CSV dataset (126 features:
63 left-hand + 61q3 right-hand), evaluates it, and saves the model,
label encoder, and scaler for inference.

Run from inside the 'training' folder:
    python train_model.py
"""

import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

DATA_CSV = "../data/landmarks.csv"
MODELS_DIR = "../models"
OUTPUTS_DIR = "../outputs"


def main():
    if not os.path.exists(DATA_CSV):
        print(f"Could not find '{DATA_CSV}'.")
        print("Run preprocessing/extract_landmarks.py first.")
        return

    df = pd.read_csv(DATA_CSV)
    n_features = df.shape[1] - 1  # exclude label column

    print(f"Loaded {len(df)} samples, {df['label'].nunique()} classes, "
          f"{n_features} features per sample.")
    print("Class distribution:")
    print(df['label'].value_counts())

    X = df.drop("label", axis=1).values
    y = df["label"].values

    # Encode string labels (A, B, C, ...) to integers
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Standardize features (zero mean, unit variance)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}")

    # MLP architecture:
    # 126 inputs -> 128 -> 64 -> N classes
    # Slightly wider first layer than the single-hand version to
    # accommodate the larger 126-dim input space. Early stopping
    # prevents overfitting on a small dataset.
    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation='relu',
        solver='adam',
        alpha=0.0001,
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=42,
        verbose=False
    )

    print("\nTraining MLP model...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nTest Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Confusion matrix
    n_classes = len(le.classes_)
    fig_size = max(10, n_classes * 0.5)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(fig_size, fig_size))
    sns.heatmap(
        cm, annot=False,
        xticklabels=le.classes_, yticklabels=le.classes_,
        cmap='Blues'
    )
    plt.title(f"Confusion Matrix (Accuracy: {acc * 100:.2f}%)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()

    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    cm_path = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"Confusion matrix saved to '{cm_path}'")

    # Save model artifacts
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, os.path.join(MODELS_DIR, "isl_mlp_model.pkl"))
    joblib.dump(le, os.path.join(MODELS_DIR, "label_encoder.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    print(f"\nSaved model files to '{MODELS_DIR}/':")
    print("  - isl_mlp_model.pkl")
    print("  - label_encoder.pkl")
    print("  - scaler.pkl")


if __name__ == "__main__":
    main()
