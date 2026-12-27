"""Tune on dev, report once on test.

python -m emotion_retrieval.evaluate                 # run and write reports/
python -m emotion_retrieval.evaluate --check         # fail if below reports/results.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from .classifier import NeighbourVote
from .data import TAXONOMIES, load
from .retrieval import BM25Retriever, DenseRetriever, fuse

NEIGHBOURS = (5, 10, 20, 40, 80)
BALANCES = (0.0, 0.25, 0.5, 0.75, 1.0)
LEXICAL_WEIGHTS = (0.3, 0.5, 0.7)
LOGREG_C = (0.3, 1.0, 3.0)
TOLERANCE = 0.01


def macro_f1(y_true, y_pred) -> float:
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def paired_bootstrap(y_true, a, b, rounds: int = 1000, seed: int = 0) -> list[float]:
    """95% interval for Macro-F1(a) - Macro-F1(b), resampling the same test rows for both."""
    y_true, a, b = map(np.asarray, (y_true, a, b))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(rounds):
        i = rng.integers(0, len(y_true), len(y_true))
        diffs.append(macro_f1(y_true[i], a[i]) - macro_f1(y_true[i], b[i]))
    return [round(float(x), 4) for x in np.percentile(diffs, [2.5, 97.5])]


def head(hits, k):
    return hits[0][:, :k], hits[1][:, :k]


def run(data_dir: Path) -> dict:
    train, dev, test, removed = load(data_dir)
    k_max = max(NEIGHBOURS)
    bm25, dense = BM25Retriever().fit(train.texts), DenseRetriever().fit(train.texts)

    # Retrieval does not depend on the taxonomy, so it is done once per split.
    found: dict[tuple, dict] = {}
    for name, split in (("dev", dev), ("test", test)):
        lexical, semantic = bm25.search(split.texts, 100), dense.search(split.texts, 100)
        found["bm25", None, name] = lexical
        found["dense", None, name] = semantic
        for w in LEXICAL_WEIGHTS:
            found["hybrid", w, name] = fuse(lexical, semantic, k_max, w)

    vectorizer = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2)
    x_train, x_dev, x_test = (
        vectorizer.fit_transform(train.texts),
        vectorizer.transform(dev.texts),
        vectorizer.transform(test.texts),
    )

    results = {
        "sizes": {"train": len(train), "dev": len(dev), "test": len(test)},
        "leaking_rows_removed": removed,
        "taxonomies": {},
    }
    for taxonomy in TAXONOMIES:
        y_train, y_dev, y_test = (s.relabel(taxonomy) for s in (train, dev, test))
        predictions, settings = {}, {}

        majority = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
        predictions["majority"], settings["majority"] = majority.predict(x_test), {}

        for method in ("bm25", "dense", "hybrid"):
            best = (-1.0, {})
            for weight in LEXICAL_WEIGHTS if method == "hybrid" else (None,):
                for balance in BALANCES:
                    vote = NeighbourVote(y_train, balance)
                    for k in NEIGHBOURS:
                        score = macro_f1(y_dev, vote.predict(head(found[method, weight, "dev"], k)))
                        if score > best[0]:
                            best = (score, {"k": k, "balance": balance, "lexical_weight": weight})
            chosen = best[1]
            hits = head(found[method, chosen["lexical_weight"], "test"], chosen["k"])
            predictions[method] = NeighbourVote(y_train, chosen["balance"]).predict(hits)
            settings[method] = {k: v for k, v in chosen.items() if v is not None}

        best = (-1.0, None, None)
        for c in LOGREG_C:
            model = LogisticRegression(C=c, class_weight="balanced", max_iter=2000)
            model.fit(x_train, y_train)
            score = macro_f1(y_dev, model.predict(x_dev))
            if score > best[0]:
                best = (score, c, model)
        predictions["logistic_regression"] = best[2].predict(x_test)
        settings["logistic_regression"] = {"C": best[1]}

        stronger = max(("bm25", "dense"), key=lambda m: macro_f1(y_test, predictions[m]))
        results["taxonomies"][taxonomy] = {
            "classes": len(set(y_train)),
            "methods": {
                name: {
                    "macro_f1": round(macro_f1(y_test, p), 4),
                    "accuracy": round(accuracy_score(y_test, p), 4),
                    "settings": settings[name],
                }
                for name, p in predictions.items()
            },
            "hybrid_vs": stronger,
            "hybrid_gain_ci95": paired_bootstrap(
                y_test, predictions["hybrid"], predictions[stronger]
            ),
            "hybrid_vs_logreg_ci95": paired_bootstrap(
                y_test, predictions["hybrid"], predictions["logistic_regression"]
            ),
        }
    return results


def to_markdown(results: dict) -> str:
    lines = [
        "| Taxonomy | Method | Macro-F1 | Accuracy | Tuned settings |",
        "|---|---|---|---|---|",
    ]
    for taxonomy, block in results["taxonomies"].items():
        for method, m in block["methods"].items():
            settings = ", ".join(f"{k}={v}" for k, v in m["settings"].items()) or "none"
            lines.append(
                f"| {taxonomy} ({block['classes']}) | {method} | {m['macro_f1']:.3f} "
                f"| {m['accuracy']:.3f} | {settings} |"
            )
    return "\n".join(lines) + "\n"


def regressions(current: dict, baseline: dict, tolerance: float = TOLERANCE) -> list[str]:
    problems = []
    for taxonomy, block in baseline["taxonomies"].items():
        for method, expected in block["methods"].items():
            actual = current["taxonomies"][taxonomy]["methods"][method]["macro_f1"]
            if actual < expected["macro_f1"] - tolerance:
                problems.append(f"{taxonomy}/{method}: {actual:.4f} < {expected['macro_f1']:.4f}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--check", action="store_true", help="compare with the saved results")
    args = parser.parse_args()

    results = run(args.data)
    print(to_markdown(results))
    saved = args.reports / "results.json"
    if args.check:
        problems = regressions(results, json.loads(saved.read_text()))
        print("\n".join(problems) or "No regression.")
        return 1 if problems else 0
    args.reports.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(results, indent=2) + "\n")
    (args.reports / "results.md").write_text(to_markdown(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
