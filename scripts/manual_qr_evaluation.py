
import json
import time
import hashlib
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import joblib
import xgboost as xgb

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    classification_report,
)

from phase3_qr_model_training import build_feature_matrix


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/processed/phase6_8_training_ready/qr"
MODEL = ROOT / "models/candidates/phase3/qr"

LABEL_MAP = {
    "benign": 0,
    "malicious": 1,
    "tampered": 2,
}

LABEL_NAMES = ["benign", "malicious", "tampered"]

EXPECTED_COUNTS = {
    "train": 761,
    "val": 155,
    "test": 152,
}

START = time.perf_counter()


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def main():
    print("=" * 70)
    print("CYBER SHIELD AI - MANUAL QR MODEL EVALUATION")
    print("=" * 70)
    print("CPU only | No training | No production changes")

    required = [
        "qr_model.xgb",
        "tfidf_vectorizer.pkl",
        "struct_feature_names.pkl",
        "label_map.pkl",
        "selected_threshold.txt",
        "training_metadata.json",
    ]

    tracked = [MODEL / name for name in required]

    tracked += [
        DATA / f"qr_{split}.csv"
        for split in EXPECTED_COUNTS
    ]

    print("\n[1] Artifact and dataset verification")

    for path in tracked:
        if not path.is_file():
            raise FileNotFoundError(path)

    before = {
        path: sha256(path)
        for path in tracked
    }

    print("Required files: PASS")

    metadata = json.loads(
        (MODEL / "training_metadata.json").read_text(
            encoding="utf-8"
        )
    )

    threshold = float(
        (MODEL / "selected_threshold.txt").read_text().strip()
    )

    assert np.isclose(
        threshold,
        metadata["selected_threshold"]
    ), "Threshold mismatch"

    # Load only trusted, locally generated model artifacts.
    vectorizer = joblib.load(
        MODEL / "tfidf_vectorizer.pkl"
    )

    structural_names = joblib.load(
        MODEL / "struct_feature_names.pkl"
    )

    saved_label_map = joblib.load(
        MODEL / "label_map.pkl"
    )

    assert saved_label_map == LABEL_MAP, "Label map mismatch"

    model = xgb.Booster(params={"nthread": 4})
    model.load_model(str(MODEL / "qr_model.xgb"))
    model.set_param({"nthread": 4})

    assert len(vectorizer.vocabulary_) == 5000
    assert len(structural_names) == 30
    assert model.num_features() == 5030

    print("Model compatibility: PASS")
    print("Version:", metadata["version"])
    print("Threshold:", threshold)
    print("Total features:", model.num_features())

    print("\n[2] Dataset verification")

    datasets = {}

    for split, expected_count in EXPECTED_COUNTS.items():

        df = pd.read_csv(DATA / f"qr_{split}.csv")

        assert len(df) == expected_count, (
            f"{split}: row count mismatch"
        )

        assert df["label"].isin(LABEL_MAP).all(), (
            f"{split}: unknown labels"
        )

        encoded = df["label"].map(LABEL_MAP)

        assert np.array_equal(
            encoded.to_numpy(),
            df["label_encoded"].to_numpy()
        ), f"{split}: encoded labels mismatch"

        assert (
            df["label"].value_counts().to_dict()
            == metadata[f"{split}_label_dist"]
        ), f"{split}: class distribution mismatch"

        datasets[split] = df

        print(
            split,
            len(df),
            df["label"].value_counts().to_dict()
        )

    print("\n[3] Cross-split leakage checks")

    leakage_pass = True

    for column in ["payload", "image_sha256", "group_key"]:

        for a, b in combinations(datasets, 2):

            left = set(
                datasets[a][column].fillna("").astype(str)
            )

            right = set(
                datasets[b][column].fillna("").astype(str)
            )

            overlap = len(left & right)

            print(
                f"{column}: {a}/{b} overlap = {overlap}"
            )

            if overlap:
                leakage_pass = False

    print(
        "Leakage checks:",
        "PASS" if leakage_pass else "FAIL"
    )

    print("\n[4] Validation and test evaluation")

    all_targets_pass = True
    all_reproduced = True

    for split in ["val", "test"]:

        df = datasets[split]

        start = time.perf_counter()

        X, _, names = build_feature_matrix(
            df,
            tfidf_vectorizer=vectorizer,
            fit=False
        )

        assert list(names) == list(structural_names)
        assert X.shape[1] == 5030

        X = X.tocsr()

        feature_time = time.perf_counter() - start

        y_true = df["label"].map(LABEL_MAP).to_numpy()

        start = time.perf_counter()

        # Match original training evaluation:
        # Booster.predict uses all saved boosting rounds.
        probs = model.predict(xgb.DMatrix(X))

        prediction_time = time.perf_counter() - start

        assert probs.shape == (len(df), 3)
        assert np.isfinite(probs).all()

        assert np.allclose(
            probs.sum(axis=1),
            1.0,
            atol=1e-5
        )

        y_pred = probs.argmax(axis=1)

        # Original malicious threshold override.
        y_pred[probs[:, 1] >= threshold] = 1

        cm = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1, 2]
        )

        results = {
            "accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(
                y_true,
                y_pred,
                labels=[0, 1, 2],
                average="macro",
                zero_division=0
            ),
            "malicious_recall": recall_score(
                y_true == 1,
                y_pred == 1,
                zero_division=0
            ),
            "malicious_precision": precision_score(
                y_true == 1,
                y_pred == 1,
                zero_division=0
            ),
            "benign_fpr": float(
                np.mean(y_pred[y_true == 0] != 0)
            ),
        }

        print("\n" + "=" * 60)
        print(split.upper(), "RESULTS")
        print("=" * 60)

        for key, value in results.items():
            print(f"{key}: {value * 100:.4f}%")

        print("\nConfusion matrix:")
        print(cm)
        print("Order: benign, malicious, tampered")

        print("\nClassification report:")

        print(classification_report(
            y_true,
            y_pred,
            labels=[0, 1, 2],
            target_names=LABEL_NAMES,
            digits=6,
            zero_division=0
        ))

        print(
            "Batch feature extraction ms/sample:",
            round(feature_time * 1000 / len(df), 4)
        )

        print(
            "Batch prediction ms/sample:",
            round(prediction_time * 1000 / len(df), 4)
        )

        saved = metadata[f"{split}_results"]

        reproduced = all(
            np.isclose(value, saved[key], atol=1e-8, rtol=0)
            for key, value in results.items()
            if key in saved
        )

        if "confusion_matrix" in saved:
            reproduced = reproduced and np.array_equal(
                cm,
                np.asarray(saved["confusion_matrix"])
            )

        print(
            "Metadata reproduction:",
            "PASS" if reproduced else "FAIL"
        )

        all_reproduced &= reproduced

        targets = {
            "accuracy": results["accuracy"] >= 0.90,
            "macro_f1": results["macro_f1"] >= 0.90,
            "malicious_recall":
                results["malicious_recall"] >= 0.90,
        }

        for key, passed in targets.items():
            print(
                f"Target {key}:",
                "PASS" if passed else "FAIL"
            )

        all_targets_pass &= all(targets.values())

    print("\n[5] File preservation verification")

    unchanged = all(
        sha256(path) == digest
        for path, digest in before.items()
    )

    print(
        "Model and dataset files unchanged:",
        "PASS" if unchanged else "FAIL"
    )

    final_pass = (
        unchanged
        and leakage_pass
        and all_reproduced
        and all_targets_pass
    )

    print("\n" + "=" * 70)
    print("FINAL QR EVALUATION")
    print("=" * 70)

    print("Metadata reproduction:", all_reproduced)
    print("All metric targets met:", all_targets_pass)
    print("Leakage checks passed:", leakage_pass)
    print("Files unchanged:", unchanged)

    print(
        "OVERALL:",
        "PASS" if final_pass else "FAIL"
    )

    print(
        "Elapsed seconds:",
        round(time.perf_counter() - START, 2)
    )

    print("No training performed.")
    print("No URLs visited or executed.")
    print("No production model replacement.")

    return 0 if final_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
