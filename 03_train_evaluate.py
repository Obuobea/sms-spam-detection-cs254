"""O3 + O4 - Build TF-IDF pipelines, tune with 5-fold CV, evaluate on held-out data.

Two experiments:
  A) train on UCI only
  B) train on UCI + local synthetic messages
Each is evaluated on the UCI test set and on the local test set.

Run:  python 03_train_evaluate.py
"""
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

SEED = 42
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

uci_train = pd.read_csv("data/uci_train.csv")
uci_test = pd.read_csv("data/uci_test.csv")
loc_train = pd.read_csv("data/local_train.csv")
loc_test = pd.read_csv("data/local_test.csv")

TFIDF = TfidfVectorizer(lowercase=True, token_pattern=r"(?u)\b\w+\b")  # lowercasing + tokenisation

MODELS = {
    "Naive Bayes": (
        Pipeline([("tfidf", TFIDF), ("clf", MultinomialNB())]),
        {"tfidf__ngram_range": [(1, 1), (1, 2)],
         "tfidf__min_df": [1, 2],
         "clf__alpha": [0.05, 0.1, 0.5, 1.0]},
    ),
    "Logistic Regression": (
        Pipeline([("tfidf", TFIDF),
                  ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
        {"tfidf__ngram_range": [(1, 1), (1, 2)],
         "tfidf__min_df": [1, 2],
         "clf__C": [1, 10, 100],
         "clf__class_weight": [None, "balanced"]},
    ),
}

TARGETS = {"accuracy": 0.95, "recall": 0.90, "precision": 0.95}


def evaluate(model, df):
    y, pred = df["y"], model.predict(df["text"])
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred),
        "f1": f1_score(y, pred),
    }, pred


def run_experiment(tag, train_df):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, (pipe, grid) in MODELS.items():
        print(f"\n=== [{tag}] {name} ===")
        search = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1)
        search.fit(train_df["text"], train_df["y"])
        best = search.best_estimator_
        print("Best params:", search.best_params_)
        print(f"5-fold CV F1: {search.best_score_:.4f}")

        for test_name, test_df in [("UCI test", uci_test), ("Local test", loc_test)]:
            m, pred = evaluate(best, test_df)
            print(f"\n{test_name}:")
            print(classification_report(test_df["y"], pred, target_names=["ham", "spam"], digits=3))
            rows.append({"experiment": tag, "model": name, "test_set": test_name,
                         "cv_f1": search.best_score_, **m})

            cm = confusion_matrix(test_df["y"], pred)
            disp = ConfusionMatrixDisplay(cm, display_labels=["ham", "spam"])
            fig, ax = plt.subplots(figsize=(4, 4))
            disp.plot(ax=ax, colorbar=False)
            ax.set_title(f"{name}\n{tag} | {test_name}", fontsize=9)
            fig.tight_layout()
            safe = f"{tag}_{name}_{test_name}".replace(" ", "_")
            fig.savefig(f"results/cm_{safe}.png", dpi=150)
            plt.close(fig)

        joblib.dump(best, f"models/{tag}_{name.replace(' ', '_')}.joblib")
    return rows


def main():
    all_rows = []
    all_rows += run_experiment("A_uci_only", uci_train)
    combined = pd.concat([uci_train, loc_train], ignore_index=True)
    all_rows += run_experiment("B_uci_plus_local", combined)

    res = pd.DataFrame(all_rows)
    res.to_csv("results/metrics.csv", index=False)
    print("\n\n===== SUMMARY =====")
    print(res.round(3).to_string(index=False))

    # Check O4 targets on the UCI test set
    print("\nO4 target check (UCI test: acc>=95%, recall>=90%, precision>=95%)")
    for _, r in res[res["test_set"] == "UCI test"].iterrows():
        ok = (r["accuracy"] >= TARGETS["accuracy"] and r["recall"] >= TARGETS["recall"]
              and r["precision"] >= TARGETS["precision"])
        print(f"  {r['experiment']:<18} {r['model']:<20} {'PASS' if ok else 'not met'}")

    # Bar chart comparing F1 across models/experiments/test sets
    pivot = res.pivot_table(index=["experiment", "test_set"], columns="model", values="f1")
    ax = pivot.plot(kind="bar", figsize=(8, 4.5), ylim=(0.5, 1.0))
    ax.set_ylabel("Spam F1")
    ax.set_title("F1 by experiment and test set")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig("results/f1_comparison.png", dpi=150)

    # Model used by the demo app: Naive Bayes trained on UCI + local
    joblib.dump(joblib.load("models/B_uci_plus_local_Naive_Bayes.joblib"),
                "models/demo_model.joblib")
    print("\nSaved models/demo_model.joblib for the web demo.")


if __name__ == "__main__":
    main()
