
import json
import time
import hashlib
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack

import phase7_15_text_improve as base

ROOT = base.ROOT

SRC = (
    ROOT / "models/candidates"
    / "phase7_15_resumed_20261225_085958"
)

OUT = (
    ROOT / "models/candidates"
    / ("phase7_16_" + datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    ))
)

TARGET = 0.90
NAMES = ["safe", "spam", "phishing", "scam"]

FILES = [
    "word_vectorizer.pkl",
    "char_vectorizer.pkl",
    "label_map.pkl",
    "logreg_unweighted.pkl",
    "calibrated_linearsvc.pkl",
    "training_metadata.json",
    "validation_checkpoint.json",
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )


def evaluate(y, pred):
    cm = np.bincount(
        4 * y + pred,
        minlength=16
    ).reshape(4, 4)

    tp = np.diag(cm).astype(float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)

    precision = np.divide(
        tp, predicted,
        out=np.zeros(4),
        where=predicted > 0
    )

    recall = np.divide(
        tp, support,
        out=np.zeros(4),
        where=support > 0
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(4),
        where=(precision + recall) > 0
    )

    accuracy = float(tp.sum() / cm.sum())

    macro_p = float(precision.mean())
    macro_r = float(recall.mean())
    macro_f1 = float(f1.mean())

    weighted_f1 = float(
        np.average(f1, weights=support)
    )

    values = np.concatenate([
        precision, recall, f1,
        [
            accuracy, macro_p, macro_r,
            macro_f1, weighted_f1
        ]
    ])

    return {
        "accuracy": accuracy,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "minimum_metric": float(values.min()),
        "metrics_below_90": int(
            np.sum(values < TARGET)
        ),
        "all_targets_pass": bool(
            np.all(values >= TARGET)
        ),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i])
            }
            for i, name in enumerate(NAMES)
        },
        "confusion_matrix": cm.tolist()
    }


def rank(m):
    return (
        int(m["all_targets_pass"]),
        m["minimum_metric"],
        -m["metrics_below_90"],
        m["macro_f1"],
        m["accuracy"]
    )


def predict(p, weights):
    return np.argmax(
        p * np.asarray(weights)[None, :],
        axis=1
    )


def tune(p, y, initial):
    weights = np.asarray(
        initial, dtype=float
    ).copy()

    best = evaluate(
        y, predict(p, weights)
    )

    grid = [
        0.10, 0.20, 0.35, 0.50,
        0.75, 1.0, 1.25, 1.5,
        2.0, 3.0, 4.0, 5.0,
        6.0, 8.0, 10.0, 12.0,
        15.0, 20.0, 30.0
    ]

    for _ in range(3):
        changed = False

        for cls in [1, 2, 3]:
            selected = weights.copy()

            for value in grid:
                trial = weights.copy()
                trial[cls] = value

                m = evaluate(
                    y, predict(p, trial)
                )

                if rank(m) > rank(best):
                    best = m
                    selected = trial
                    changed = True

            weights = selected

        if not changed:
            break

    return weights, best


def main():
    start = time.perf_counter()

    print("=" * 65)
    print("PHASE 7.16 - TEXT ENSEMBLE OPTIMIZATION")
    print("=" * 65)

    for name in FILES:
        assert (SRC / name).is_file(), name

    hashes = {
        name: sha256(SRC / name)
        for name in FILES
    }

    previous = json.loads(
        (SRC / "training_metadata.json")
        .read_text(encoding="utf-8")
    )

    data_hashes = previous["dataset_hashes"]

    for path, expected in data_hashes.items():
        assert sha256(Path(path)) == expected, (
            f"Dataset changed: {path}"
        )

    OUT.mkdir(parents=True, exist_ok=False)

    # Only load trusted locally trained artifacts.
    word = joblib.load(
        SRC / "word_vectorizer.pkl"
    )
    char = joblib.load(
        SRC / "char_vectorizer.pkl"
    )
    lr = joblib.load(
        SRC / "logreg_unweighted.pkl"
    )
    svc = joblib.load(
        SRC / "calibrated_linearsvc.pkl"
    )
    labels = joblib.load(
        SRC / "label_map.pkl"
    )

    assert labels == base.LABEL_MAP
    assert list(lr.classes_) == [0, 1, 2, 3]
    assert list(svc.classes_) == [0, 1, 2, 3]

    print("Model compatibility: PASS")
    print("Dataset hashes: PASS")

    def probabilities(texts):
        X = hstack([
            word.transform(texts),
            char.transform(texts)
        ], format="csr")

        assert X.shape[1] == 50000

        p1 = lr.predict_proba(X)
        p2 = svc.predict_proba(X)

        for p in [p1, p2]:
            assert np.isfinite(p).all()
            assert np.allclose(
                p.sum(axis=1), 1.0
            )

        return p1, p2

    print("\n[1] Loading validation dataset")

    va, yva = base.load_split("val")

    print("Generating validation probabilities")

    p_lr, p_svc = probabilities(va)

    baseline = evaluate(
        yva,
        predict(
            p_lr,
            previous["decision_weights"]
        )
    )

    assert np.isclose(
        baseline["macro_f1"],
        previous["validation"]["macro_f1"]
    ), "Baseline reproduction failed"

    print("Phase 7.15 baseline reproduced.")

    print(json.dumps(baseline, indent=2))

    best = {
        "lr_weight": 1.0,
        "svc_weight": 0.0,
        "decision_weights":
            previous["decision_weights"],
        "validation": baseline
    }

    results = []

    print("\n[2] Optimizing ensemble weights")

    for alpha in np.linspace(0, 1, 11):

        p = alpha * p_lr + (1 - alpha) * p_svc

        for initial in [
            [1, 1, 1, 1],
            [1, 8, 2, 1],
            [1, 10, 0.5, 1]
        ]:

            weights, m = tune(
                p, yva, initial
            )

            candidate = {
                "lr_weight": float(alpha),
                "svc_weight": float(1 - alpha),
                "decision_weights":
                    weights.tolist(),
                "validation": m
            }

            results.append(candidate)

            if rank(m) > rank(
                best["validation"]
            ):
                best = candidate

        print(
            f"LR={alpha:.2f} "
            f"SVC={1-alpha:.2f} "
            f"best minimum metric="
            f"{best['validation']['minimum_metric']:.4f} "
            f"macro F1="
            f"{best['validation']['macro_f1']:.4f}",
            flush=True
        )

        save_json(
            OUT / "optimization_checkpoint.json",
            {
                "best": best,
                "results": results
            }
        )

    print("\n[3] Final validation selection")

    save_json(
        OUT / "selected_validation.json",
        best
    )

    print(json.dumps(best, indent=2))

    print("\n[4] Evaluating selected configuration")

    te, yte = base.load_split("test")

    p1, p2 = probabilities(te)

    p = (
        best["lr_weight"] * p1
        + best["svc_weight"] * p2
    )

    pred = predict(
        p, best["decision_weights"]
    )

    test = evaluate(yte, pred)

    source_unchanged = all(
        sha256(SRC / name) == expected
        for name, expected in hashes.items()
    )

    datasets_unchanged = all(
        sha256(Path(path)) == expected
        for path, expected in data_hashes.items()
    )

    metadata = {
        "version": "7.16.0-candidate",
        "source_candidate": str(SRC),
        "model_type": "probability_ensemble",
        "feature_order": ["word", "char"],
        "n_features": 50000,
        "decision_rule":
            "argmax(weighted_probability * class_weight)",
        "lr_weight": best["lr_weight"],
        "svc_weight": best["svc_weight"],
        "decision_weights":
            best["decision_weights"],
        "validation": best["validation"],
        "test": test,
        "source_models_unchanged":
            source_unchanged,
        "datasets_unchanged":
            datasets_unchanged,
        "source_hashes": hashes,
        "dataset_hashes": data_hashes,
        "test_previously_exposed": True,
        "production_approved": False,
        "elapsed_seconds": round(
            time.perf_counter() - start, 2
        )
    }

    save_json(
        OUT / "training_metadata.json",
        metadata
    )

    print("\n" + "=" * 65)
    print("FINAL PHASE 7.16 RESULT")
    print("=" * 65)

    print(json.dumps(metadata, indent=2))

    passed = (
        best["validation"]["all_targets_pass"]
        and test["all_targets_pass"]
        and source_unchanged
        and datasets_unchanged
    )

    print(
        "ALL METRICS >= 90%:",
        "PASS" if passed else "FAIL"
    )

    print("Saved configuration:", OUT)
    print("No model retraining performed.")
    print("Production models untouched.")


if __name__ == "__main__":
    main()
