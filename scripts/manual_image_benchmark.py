
import sys
import asyncio
import time
import hashlib
import importlib.util
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

STAGE = ROOT / "staging_integration/ml_models.py"

spec = importlib.util.spec_from_file_location(
    "app.core.ml_models", STAGE
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

from app.core.ml_models import MLModelManager
from app.core.image_cnn import ImageCNN
from app.core.ocr_pipeline import (
    extract_text_from_image,
    get_ocr_reader,
)
from app.utils.helpers import extract_urls

torch.set_num_threads(4)

DATA = (
    ROOT / "data/processed"
    / "phase6_8_training_ready/image/image_val.csv"
)

RAW_ROOTS = [
    ROOT / "data/raw/phase6_5_1_image",
    ROOT / "data/raw/phase6_5_2_image",
]


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def report(name, truth, predictions):
    valid = [
        (y, p) for y, p in zip(truth, predictions)
        if p is not None
    ]

    print("\n" + name)
    print("Coverage:", len(valid), "/", len(truth))

    if not valid:
        print("No valid predictions")
        return

    y, p = zip(*valid)

    print("Accuracy:", round(
        accuracy_score(y, p) * 100, 4
    ))

    print("Macro F1:", round(
        f1_score(
            y, p, labels=[0, 1],
            average="macro", zero_division=0
        ) * 100, 4
    ))

    print("Confusion matrix [benign, phishing]:")
    print(confusion_matrix(y, p, labels=[0, 1]))


async def main():
    print("=" * 65)
    print("IMAGE OCR + CNN BENCHMARK")
    print("=" * 65)

    df = pd.read_csv(DATA)

    samples = pd.concat([
        df[df.verified_label == "benign"].sample(
            10, random_state=42
        ),
        df[df.verified_label == "phishing"].sample(
            10, random_state=42
        ),
    ]).sample(frac=1, random_state=42)

    index = {}

    for folder in RAW_ROOTS:
        for path in folder.rglob("*"):
            if (
                path.is_file()
                and path.suffix.lower()
                in {".png", ".jpg", ".jpeg"}
                and path.resolve().is_relative_to(
                    folder.resolve()
                )
            ):
                index.setdefault(
                    path.name.lower(), []
                ).append(path)

    records = []

    for row in samples.itertuples(index=False):
        name = Path(
            str(row.relative_image_path)
        ).name.lower()

        expected = str(row.image_sha256).lower()

        matched = None

        for path in index.get(name, []):
            content = path.read_bytes()

            if sha256(content) == expected:
                matched = content
                break

        assert matched is not None, "Image hash mismatch"

        records.append((
            matched,
            int(row.verified_label == "phishing")
        ))

    print("Verified validation images:", len(records))

    manager = MLModelManager()
    manager.load_models()

    cnn = ImageCNN()
    cnn.load_model()

    assert cnn.model_ready, "CNN not ready"

    print("Initializing local OCR...")
    await get_ocr_reader()
    print("OCR ready")

    truth = []
    cnn_preds = []
    ocr_preds = []
    fusion_preds = []

    ocr_times = []
    total_times = []
    empty_count = 0

    try:
        for i, (content, label) in enumerate(
            records, 1
        ):
            start = time.perf_counter()

            t = time.perf_counter()

            text = await extract_text_from_image(
                content
            )

            ocr_ms = (
                time.perf_counter() - t
            ) * 1000

            ocr_times.append(ocr_ms)

            text_result = None
            url_score = 0.0
            urls = []

            if text and text.strip():
                text_result = (
                    await manager.classify_text(
                        text, "auto"
                    )
                )

                urls = list(dict.fromkeys(
                    extract_urls(text)
                ))[:10]

                for url in urls:
                    result = await manager.classify_url(
                        url
                    )
                    url_score = max(
                        url_score, result.risk_score
                    )
            else:
                empty_count += 1

            cnn_result = await cnn.classify_image(
                content
            )

            cnn_valid = cnn_result.model_ready

            cnn_pred = (
                int(cnn_result.verdict == "high_risk")
                if cnn_valid else None
            )

            if text_result:
                verdict = text_result.verdict
                risk = text_result.risk_score

                ocr_pred = int(verdict != "safe")

            elif urls:
                risk = url_score
                verdict = (
                    "high_risk" if risk > 0.7
                    else "suspicious" if risk > 0.3
                    else "safe"
                )
                ocr_pred = int(verdict != "safe")

            else:
                verdict = "safe"
                risk = 0.1
                ocr_pred = None

            # Existing endpoint fusion logic.
            if cnn_valid:
                if cnn_result.verdict == "high_risk":
                    risk = max(
                        risk, cnn_result.risk_score
                    )

                    if risk > 0.7:
                        verdict = "high_risk"
                    elif risk > 0.3:
                        verdict = "suspicious"

            fusion_pred = (
                int(verdict != "safe")
                if cnn_valid or text_result or urls
                else None
            )

            truth.append(label)
            cnn_preds.append(cnn_pred)
            ocr_preds.append(ocr_pred)
            fusion_preds.append(fusion_pred)

            total_ms = (
                time.perf_counter() - start
            ) * 1000

            total_times.append(total_ms)

            print(
                f"{i}/20"
                f" | actual={label}"
                f" | CNN={cnn_pred}"
                f" | OCR={ocr_pred}"
                f" | fusion={verdict}"
                f" | OCR={ocr_ms / 1000:.2f}s"
                f" | total={total_ms / 1000:.2f}s",
                flush=True
            )

        print("\n" + "=" * 65)
        print("BENCHMARK RESULTS")
        print("=" * 65)

        report("CNN ONLY", truth, cnn_preds)
        report("OCR + TEXT ML", truth, ocr_preds)
        report("OFFLINE FUSION", truth, fusion_preds)

        print("\nEmpty or failed OCR:", empty_count)
        print(
            "Mean OCR seconds:",
            round(np.mean(ocr_times) / 1000, 3)
        )
        print(
            "Mean total seconds:",
            round(np.mean(total_times) / 1000, 3)
        )
        print(
            "Estimated 949-image runtime (minutes):",
            round(
                np.mean(total_times) * 949 / 60000,
                2
            )
        )

        print("No raw OCR text saved.")
        print("No training performed.")
        print("No production replacement.")
        print("BENCHMARK COMPLETE")

    finally:
        await cnn.shutdown()
        manager._executor.shutdown(wait=True)


if __name__ == "__main__":
    asyncio.run(main())
