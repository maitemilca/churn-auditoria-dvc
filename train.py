from __future__ import annotations

from pathlib import Path
import json

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("data/customers.csv")
PARAMS_PATH = Path("params.json")
METRICS_PATH = Path("metrics.json")


def load_inputs() -> tuple[pd.DataFrame, dict]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "No se encontró data/customers.csv. "
            "Debe recuperarse la versión correspondiente mediante DVC."
        )

    data = pd.read_csv(DATA_PATH)
    params = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
    return data, params


def train() -> dict[str, float | int]:
    data, params = load_inputs()

    x = data.drop(columns=["customer_id", "churn"])
    y = data["churn"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=params["model"]["C"],
                    max_iter=params["model"]["max_iter"],
                    solver=params["model"]["solver"],
                    random_state=params["random_state"],
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]

    return {
        "dataset_rows": int(len(data)),
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "f1_score": round(float(f1_score(y_test, predictions)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probabilities)), 4),
    }


def main() -> None:
    metrics = train()
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Entrenamiento finalizado")
    print(f"Filas del dataset: {metrics['dataset_rows']}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1-score: {metrics['f1_score']:.4f}")
    print(f"ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"Métricas guardadas en: {METRICS_PATH}")


if __name__ == "__main__":
    main()
