import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

RANDOM_SEED = 42
N_SAMPLES = 400
DATASET_PATH = "dataset.csv"
MODEL_PATH = "model.pkl"


def generate_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create a synthetic loan-approval dataset and return it as a DataFrame."""
    rng = np.random.default_rng(seed)

    income = rng.integers(15000, 150000, n_samples)
    credit_score = rng.integers(300, 850, n_samples)
    loan_amount = rng.integers(1000, 60000, n_samples)

    loan_to_income = loan_amount / income
    score = (
        (credit_score - 300) / 550 * 0.6              
        + (1 - np.clip(loan_to_income, 0, 1)) * 0.4    
    )
    noise = rng.normal(0, 0.08, n_samples)
    approved = (score + noise > 0.55).astype(int)

    return pd.DataFrame({
        "Annual Income": income,
        "Credit Score": credit_score,
        "Loan Amount": loan_amount,
        "Approved": approved,
    })


def train_and_save_model(df: pd.DataFrame):
    """Train the RandomForest model on the dataset and persist it to disk."""
    feature_names = ["Annual Income", "Credit Score", "Loan Amount"]
    X = df[feature_names]
    y = df["Approved"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_SEED)
    model.fit(X_train, y_train)

    test_accuracy = accuracy_score(y_test, model.predict(X_test))
    print(f"Test accuracy: {test_accuracy:.4f}")

    joblib.dump(
        {"model": model, "feature_names": feature_names, "test_accuracy": test_accuracy},
        MODEL_PATH,
    )
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    dataset = generate_dataset()
    dataset.to_csv(DATASET_PATH, index=False)
    print(f"Dataset saved to {DATASET_PATH} ({len(dataset)} rows)")

    train_and_save_model(dataset)
