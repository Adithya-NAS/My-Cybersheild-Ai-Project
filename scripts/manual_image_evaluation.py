
import sys
import time
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import settings
from app.core.image_cnn import ImageCNN

DATA = ROOT / "data/processed/phase6_8_training_ready/image"

MODEL = (
    ROOT / "models/candidates/image_local_20261222_014907"
    / "image_model_torchscript.pt"
)

RAW_ROOTS = [
    ROOT / "data/raw/phase6_5_1_image",
    ROOT / "data/raw/phase6_5_2_image",
]

EXPECTED = {"val": 474, "test": 475}
LABEL_MAP = {"benign": 0, "phishing": 1}

torch.set_num_threads(4)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def main():
    start = time.perf_counter()

    print("=" * 65)
    print("CYBER SHIELD AI - CNN ONLY EVALUATION")
    print("=" * 65)

    assert MODEL.is_file(), "CNN model missing"
    assert settings.IMAGE_CNN_ENABLED, "CNN disabled"

    assert settings.IMAGE_CNN_MODEL_PATH.resolve() == MODEL.resolve(), (
        "Configured CNN model differs from candidate"
    )

    model_hash = digest(MODEL.read_bytes())

    datasets = {}
    csv_hashes = {}

    print("\n[1] Verifying datasets")

    for split, count in EXPECTED.items():
        path = DATA / f"image_{split}.csv"
        csv_hashes[path] = digest(path.read_bytes())

        df = pd.read_csv(path)

        assert len(df) == count
        assert df["verified_label"].isin(LABEL_MAP).all()
        assert df["image_sha256"].notna().all()

        datasets[split] = df

        print(
            split,
            len(df),
            df["verified_label"].value_counts().to_dict()
        )

    print("\n[2] Indexing local raster images")

    index = {}

    for folder in RAW_ROOTS:
        assert folder.is_dir(), f"Missing directory: {folder}"

        for path in folder.rglob("*"):
            if (
                path.is_file()
                and path.suffix.lower() in
                {".png", ".jpg", ".jpeg"}
                and path.resolve().is_relative_to(folder.resolve())
            ):
                index.setdefault(path.name.lower(), []).append(path)

    print("Indexed filenames:", len(index))

    print("\n[3] Verifying image identities")

    verified = {}

    for split, df in datasets.items():
        records = []

        for row in df.itertuples(index=False):

            name = Path(str(row.relative_image_path)).name
            expected_hash = str(row.image_sha256).lower()

            matched = None

            for path in index.get(name.lower(), []):
                if digest(path.read_bytes()) == expected_hash:
                    matched = path
                    break

            if matched is None:
                raise RuntimeError(
                    f"{split}: image missing or hash mismatch"
                )

            records.append((
                matched,
                LABEL_MAP[row.verified_label],
                expected_hash,
            ))

        verified[split] = records
        print(f"{split}: {len(records)} verified")

    val_hashes = {r[2] for r in verified["val"]}
    test_hashes = {r[2] for r in verified["test"]}

    assert not val_hashes.intersection(test_hashes), (
        "Validation/test image overlap"
    )

    print("Validation/test hash overlap: 0")

    print("\n[4] Loading actual backend CNN")

    cnn = ImageCNN()
    cnn.load_model()

    assert cnn.model_ready, "CNN model failed to load"

    print("CNN ready: PASS")
    print("CPU threads:", torch.get_num_threads())

    all_results = {}

    try:
        for split, records in verified.items():

            print("\nEvaluating:", split)

            y_true = []
            y_pred = []
            latencies = []
            failed = 0

            for i, (path, label, expected_hash) in enumerate(
                records, 1
            ):
                content = path.read_bytes()

                assert digest(content) == expected_hash

                t = time.perf_counter()

                result = cnn._classify_sync(content)

                latencies.append(
                    (time.perf_counter() - t) * 1000
                )

                if (
                    not result.model_ready
                    or result.verdict not in {"safe", "high_risk"}
                ):
                    failed += 1
                else:
                    y_true.append(label)
                    y_pred.append(
                        int(result.verdict == "high_risk")
                    )

                if i % 25 == 0 or i == len(records):
                    print(
                        f"{split}: {i}/{len(records)} "
                        f"| failures={failed}",
                        flush=True
                    )

            print("\n" + "=" * 60)
            print(split.upper(), "RESULTS")
            print("=" * 60)

            if not y_true:
                raise RuntimeError("No valid predictions")

            acc = accuracy_score(y_true, y_pred)

            macro_f1 = f1_score(
                y_true, y_pred,
                labels=[0, 1],
                average="macro",
                zero_division=0
            )

            recall = recall_score(
                y_true, y_pred,
                pos_label=1,
                zero_division=0
            )

            cm = confusion_matrix(
                y_true, y_pred,
                labels=[0, 1]
            )

            tn, fp, fn, tp = cm.ravel()

            results = {
                "accuracy": float(acc),
                "macro_f1": float(macro_f1),
                "phishing_recall": float(recall),
                "benign_fpr": float(fp / max(1, tn + fp)),
                "coverage": len(y_true) / len(records),
                "failed": failed,
                "confusion_matrix": cm.tolist(),
                "mean_latency_ms": float(np.mean(latencies)),
                "p95_latency_ms": float(
                    np.percentile(latencies, 95)
                ),
            }

            for key in [
                "accuracy",
                "macro_f1",
                "phishing_recall",
                "benign_fpr",
                "coverage",
            ]:
                print(f"{key}: {results[key] * 100:.4f}%")

            print("\nConfusion matrix:")
            print(cm)
            print("Order: benign, phishing")

            print(classification_report(
                y_true,
                y_pred,
                labels=[0, 1],
                target_names=["benign", "phishing"],
                digits=6,
                zero_division=0
            ))

            print("Failures:", failed)
            print("Mean latency ms:", results["mean_latency_ms"])
            print("P95 latency ms:", results["p95_latency_ms"])

            passed = (
                failed == 0
                and acc >= 0.90
                and macro_f1 >= 0.90
                and recall >= 0.90
            )

            results["targets_pass"] = bool(passed)

            print("Targets:", "PASS" if passed else "FAIL")

            all_results[split] = results

    finally:
        cnn._executor.shutdown(wait=True)

    unchanged = (
        digest(MODEL.read_bytes()) == model_hash
        and all(
            digest(path.read_bytes()) == expected
            for path, expected in csv_hashes.items()
        )
    )

    print("\n" + "=" * 65)
    print("FINAL CNN EVALUATION")
    print("=" * 65)

    print(json.dumps(all_results, indent=2))

    print("Model SHA256:", model_hash)
    print("Model and manifests unchanged:", unchanged)

    overall = unchanged and all(
        r["targets_pass"]
        for r in all_results.values()
    )

    print("OVERALL:", "PASS" if overall else "FAIL")
    print("Elapsed seconds:", round(time.perf_counter() - start, 2))

    print("No OCR performed.")
    print("No training performed.")
    print("No cloud uploads.")
    print("No production changes.")

    return 0 if overall else 1


if __name__ == "__main__":
    raise SystemExit(main())
