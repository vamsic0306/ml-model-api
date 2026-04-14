# model/train.py
import pickle
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

def train():
    # 1. Load dataset
    data = load_iris()
    X, y = data.data, data.target

    # 2. Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Train
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # 4. Evaluate
    preds = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")

    # 5. Save artifact
    os.makedirs("model", exist_ok=True)
    with open("model/iris_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Model saved → model/iris_model.pkl")

if __name__ == "__main__":
    train()