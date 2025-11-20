import json
import pickle
import sys

import pandas as pd
import yaml
from sklearn.metrics import accuracy_score


def load_params() -> dict:
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)


def validate_model() -> None:
    """
    Проверка качества модели:
    1. Читаем параметры, данные и модель.
    2. Пересчитываем accuracy.
    3. Сравниваем с accuracy_min из params.yaml.
    4. Выходим с кодом 0 или 1.
    """
    params = load_params()
    accuracy_min = float(params["accuracy_min"])

    # Загружаем обработанные данные
    df = pd.read_csv("data/processed/dataset.csv")
    X = df[["total_bill", "size"]]
    y_true = df["high_tip"]

    # Загружаем модель
    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)

    # Считаем accuracy
    y_pred = model.predict(X)
    accuracy = accuracy_score(y_true, y_pred)

    # Обновим metrics.json на всякий случай
    metrics = {
        "accuracy": float(accuracy),
        "dataset_rows": int(len(df)),
    }
    with open("metrics/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"Model accuracy: {accuracy:.4f}")
    print(f"Minimum required accuracy: {accuracy_min:.4f}")

    if accuracy < accuracy_min:
        print(f"Validation failed: accuracy {accuracy:.4f} < {accuracy_min:.4f}")
        sys.exit(1)
    else:
        print(f"Validation passed: accuracy {accuracy:.4f} >= {accuracy_min:.4f}")
        sys.exit(0)


if __name__ == "__main__":
    validate_model()
