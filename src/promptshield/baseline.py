"""Reference model: TF-IDF + logistic regression, trained on train only."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from .evaluate import choose_threshold, metrics_at

C_GRID = [0.1, 1.0, 10.0]  # small, recorded search


def positive_scores(pipe, texts):
    col = list(pipe.classes_).index(1)  # find class 1 instead of assuming its column
    return pipe.predict_proba(texts)[:, col]


def run_baseline(train, val, test=None, seed=42):
    xtr, ytr = [r["text"] for r in train], [r["label"] for r in train]
    xva, yva = [r["text"] for r in val], [r["label"] for r in val]
    best = None
    for c in C_GRID:
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("lr", LogisticRegression(C=c, max_iter=2000, class_weight="balanced", random_state=seed)),
        ]).fit(xtr, ytr)
        ap = average_precision_score(yva, positive_scores(pipe, xva))
        if best is None or ap > best[0]:
            best = (ap, c, pipe)
    _, c, pipe = best
    val_scores = positive_scores(pipe, xva)
    threshold = choose_threshold(yva, val_scores)
    result = {"model": "tfidf_logreg", "C": c, "search": C_GRID,
              "validation": metrics_at(yva, val_scores, threshold)}
    if test is not None:  # only once, after every choice above is frozen
        yte = [r["label"] for r in test]
        result["test"] = metrics_at(yte, positive_scores(pipe, [r["text"] for r in test]), threshold)
    return result
