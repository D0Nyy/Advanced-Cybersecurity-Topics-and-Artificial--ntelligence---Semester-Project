import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from preprocess import clean_text, load_dataset

ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "emails.csv"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
RESULTS.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  max_df=0.95, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                   C=1.0, solver="liblinear")),
    ])

# Visualize the confusion matrix as a heatmap and save it to a file.
def plot_confusion(cm, labels, out_path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def top_features(pipe, n=20):
    feature_names = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_[0]
    top_spam = feature_names[np.argsort(coef)[-n:][::-1]].tolist()
    top_ham  = feature_names[np.argsort(coef)[:n]].tolist()
    return top_spam, top_ham


def main():
    rows = load_dataset(DATA_PATH)
    X = [clean_text(r["body"]) for r in rows]
    y = [r["label"] for r in rows]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42 # 42 keeps random predictable for reproducibility
    )

    pipe = build_pipeline()
    pipe.fit(X_tr, y_tr)
    cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="f1_macro")
    y_pred = pipe.predict(X_te)

    labels = sorted(set(y))
    metrics = {
        "n_train": len(X_tr),
        "n_test":  len(X_te),
        "accuracy":       float(accuracy_score(y_te, y_pred)),
        "precision_spam": float(precision_score(y_te, y_pred, pos_label="spam")),
        "recall_spam":    float(recall_score(y_te, y_pred, pos_label="spam")),
        "f1_spam":        float(f1_score(y_te, y_pred, pos_label="spam")),
        "f1_macro":       float(f1_score(y_te, y_pred, average="macro")),
        "cv_f1_macro_mean": float(cv_f1.mean()),
        "cv_f1_macro_std":  float(cv_f1.std()),
    }

    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS / "classification_report.txt").write_text(
        classification_report(y_te, y_pred, digits=4)
    )

    cm = confusion_matrix(y_te, y_pred, labels=labels)
    plot_confusion(cm, labels, RESULTS / "confusion_matrix.png")

    spam_feats, ham_feats = top_features(pipe)
    (RESULTS / "top_features.txt").write_text(
        "Top SPAM-indicative n-grams:\n"
        + "\n".join(f"  {f}" for f in spam_feats)
        + "\n\nTop HAM-indicative n-grams:\n"
        + "\n".join(f"  {f}" for f in ham_feats) + "\n"
    )

    joblib.dump(pipe, MODELS / "spam_classifier.joblib")

    print(f"Train / test: {len(X_tr)} / {len(X_te)}")
    print(f"Accuracy        : {metrics['accuracy']:.4f}")
    print(f"Precision (spam): {metrics['precision_spam']:.4f}")
    print(f"Recall    (spam): {metrics['recall_spam']:.4f}")
    print(f"F1        (spam): {metrics['f1_spam']:.4f}")
    print(f"F1 macro        : {metrics['f1_macro']:.4f}")
    print(f"5-fold CV F1 (macro): {metrics['cv_f1_macro_mean']:.4f} "
          f"+/- {metrics['cv_f1_macro_std']:.4f}")
    print(f"\nConfusion matrix:\n            {labels[0]:>8} {labels[1]:>8}")
    for lab, row in zip(labels, cm):
        print(f"    {lab:<8}{row[0]:>8} {row[1]:>8}")
    print(f"\nTop spam features: {', '.join(spam_feats[:10])}")
    print(f"Top ham  features: {', '.join(ham_feats[:10])}")


if __name__ == "__main__":
    main()
