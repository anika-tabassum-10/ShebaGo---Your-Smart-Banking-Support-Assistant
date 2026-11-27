import argparse, json, sys
from pathlib import Path
import yaml
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)
from src.preprocess import prepare_data

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--run-name", default="tfidf_logreg_baseline")
    ap.add_argument("--c", type=float, default=None)
    ap.add_argument("--max-features", type=int, default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / args.config, encoding="utf-8"))
    data_dir = ROOT / cfg["paths"]["data_dir"] / "raw"
    df = prepare_data(data_dir / "primary_multilingual.csv", data_dir / "secondary_bankchat.csv")
    cap = args.max_samples or cfg["data"]["max_samples"]
    if len(df) > cap:
        # Stratified cap keeps all classes represented.
        df, _ = train_test_split(df, train_size=cap, random_state=cfg["project"]["random_state"],
                                 stratify=df.intent)
    X_train, X_test, y_train, y_test = train_test_split(
        df.text, df.intent, test_size=cfg["data"]["test_size"],
        random_state=cfg["project"]["random_state"], stratify=df.intent)
    c_value = args.c or cfg["training"]["c"]
    max_features = args.max_features or cfg["training"]["max_features"]

    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1,2),
            max_features=max_features, min_df=cfg["training"]["min_df"],
            max_df=cfg["training"]["max_df"], sublinear_tf=True,
            strip_accents=None, dtype="float32")),
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(2,5),
            max_features=max_features // 2, min_df=cfg["training"]["min_df"],
            sublinear_tf=True, dtype="float32"))
    ])
    model = Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(C=c_value, max_iter=cfg["training"]["max_iter"],
            class_weight="balanced", solver="liblinear", random_state=cfg["project"]["random_state"]))
    ])

    mlflow.set_tracking_uri(str(ROOT / "mlruns"))
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params({
            "model":"TF-IDF word+char ngrams + LogisticRegression",
            "C":c_value, "max_features_word":max_features,
            "max_features_char":max_features//2, "word_ngram":"1-2",
            "char_ngram":"2-5", "class_weight":"balanced",
            "max_iter":cfg["training"]["max_iter"], "train_rows":len(X_train),
            "test_rows":len(X_test), "dataset_rows_after_merge":len(df)
        })
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        acc = accuracy_score(y_test, pred)
        f1m = f1_score(y_test, pred, average="macro")
        f1w = f1_score(y_test, pred, average="weighted")
        mlflow.log_metrics({"accuracy":acc, "macro_f1":f1m, "weighted_f1":f1w})
        report = classification_report(y_test, pred, output_dict=True, zero_division=0)
        (ROOT/"artifacts").mkdir(exist_ok=True)
        with open(ROOT/"artifacts"/"classification_report.json","w",encoding="utf-8") as f:
            json.dump(report,f,ensure_ascii=False,indent=2)
        mlflow.log_artifact(str(ROOT/"artifacts"/"classification_report.json"))
        labels = sorted(df.intent.unique())
        cm = confusion_matrix(y_test, pred, labels=labels)
        fig, ax = plt.subplots(figsize=(12,10))
        ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=75, cmap="Blues", colorbar=False)
        fig.tight_layout()
        plot_path = ROOT/"artifacts"/"confusion_matrix.png"
        fig.savefig(plot_path, dpi=150); plt.close(fig)
        mlflow.log_artifact(str(plot_path))
        model_dir = ROOT / cfg["paths"]["model_dir"]
        model_dir.mkdir(exist_ok=True)
        model_path = model_dir / "she b ago_model.joblib".replace(" ","")
        joblib.dump({"pipeline":model, "threshold":cfg["training"]["confidence_threshold"],
                     "labels":labels, "version":"1.0"}, model_path, compress=3)
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.sklearn.log_model(model, artifact_path="sklearn_pipeline")
        print(f"Run: {args.run_name} | accuracy={acc:.4f} macro_f1={f1m:.4f} weighted_f1={f1w:.4f}")
        print(classification_report(y_test,pred,zero_division=0))
        print(f"Saved model: {model_path}")

if __name__ == "__main__":
    main()
