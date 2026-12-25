"""Train and use a classifier that flags suspicious network connections."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "sample_logs.csv"
MODEL_PATH = BASE_DIR / "models" / "threat_detector.joblib"

# Training and detection both read this list, so they always see the same features in the same order
FEATURES = ["duration", "protocol", "service", "flag", "src_bytes", "dst_bytes", "count", "srv_count"]


def load_features(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [name for name in FEATURES if name not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(missing)}")
    return df


def models() -> dict:
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
    }


def split(df: pd.DataFrame):
    return train_test_split(df[FEATURES], df["label"], test_size=0.3, random_state=42, stratify=df["label"])


def train(data_path=DATA_PATH, model_path=MODEL_PATH):
    """Fit the Random Forest on the training part only and save it."""
    X_train, _, y_train, _ = split(load_features(data_path))
    model = models()["Random Forest"].fit(X_train, y_train)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return model


def evaluate(model, data_path=DATA_PATH) -> None:
    X_train, X_test, y_train, y_test = split(load_features(data_path))
    predictions = model.predict(X_test)
    print(f"Held-out connections: {len(y_test)}, threats: {int(y_test.sum())}\n")
    print(classification_report(y_test, predictions, target_names=["normal", "threat"], digits=3))
    print(f"Confusion matrix (rows: actual, columns: predicted):\n{confusion_matrix(y_test, predictions)}\n")
    print("Five-fold cross-validation on the training part:")
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    for name, candidate in models().items():
        scores = cross_validate(candidate, X_train, y_train, cv=folds, scoring=("precision", "recall"))
        print(f"  {name}: precision {scores['test_precision'].mean():.3f}, recall {scores['test_recall'].mean():.3f}")


def detect(model, csv_path) -> pd.DataFrame:
    """Return the connections the model flags, most suspicious first."""
    df = load_features(csv_path)
    df["threat_probability"] = model.predict_proba(df[FEATURES])[:, 1]
    return df[df["threat_probability"] >= 0.5].sort_values("threat_probability", ascending=False)


def load_or_train():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else train()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="train and save the model")
    commands.add_parser("evaluate", help="score the model on held-out data")
    commands.add_parser("detect", help="flag suspicious connections in a CSV file").add_argument("csv")
    args = parser.parse_args()

    if args.command == "train":
        train()
        print(f"Model saved to {MODEL_PATH}")
    elif args.command == "evaluate":
        evaluate(load_or_train())
    else:
        flagged = detect(load_or_train(), args.csv)
        print(flagged.to_string() if len(flagged) else "No suspicious connections found")


if __name__ == "__main__":
    main()
