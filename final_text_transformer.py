import time
import json
import hashlib
import warnings
from pathlib import Path
from datetime import datetime

import torch
import numpy as np
import pandas as pd
import joblib

from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)

ROOT = Path(r"D:\my-app")
DATA = ROOT / "data/processed/phase6_8_training_ready/text"

OUT = ROOT / "models/candidates" / (
    "text_transformer_" +
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

OUT.mkdir(parents=True, exist_ok=False)

START = time.time()
SEED = 42
BATCH = 16
MAX_LENGTH = 128
MODEL = "FacebookAI/xlm-roberta-base"

torch.set_num_threads(4)
torch.manual_seed(SEED)
np.random.seed(SEED)

def save_json(name, data):
    (OUT / name).write_text(
        json.dumps(data, indent=2),
        encoding="utf-8"
    )

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()

paths = {
    s: DATA / s / f"text_{s}.csv"
    for s in ["train", "val", "test"]
}

hashes = {
    s: sha256(p)
    for s, p in paths.items()
}

print("LOADING DATASETS", flush=True)

train = pd.read_csv(paths["train"], low_memory=False)
val = pd.read_csv(paths["val"], low_memory=False)

assert train.text.notna().all()
assert val.text.notna().all()

limits = {
    0: 10000,
    1: 460,
    2: 10000,
    3: 4435
}

parts = []

for label, limit in limits.items():
    subset = train[train.label_encoded == label]

    parts.append(
        subset.sample(
            n=min(limit, len(subset)),
            random_state=SEED
        )
    )

train = pd.concat(parts).sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

print("TRAINING DISTRIBUTION:")
print(train.label.value_counts())
print("TRAIN:", len(train))
print("VALIDATION:", len(val))

tokenizer = AutoTokenizer.from_pretrained(
    MODEL,
    local_files_only=True,
    trust_remote_code=False
)

encoder = AutoModel.from_pretrained(
    MODEL,
    local_files_only=True,
    trust_remote_code=False,
    use_safetensors=True
).eval()

def prepare(text):
    text = str(text)
    if len(text) > 8000:
        text = text[:4000] + " " + text[-3999:]
    return text

@torch.inference_mode()
def encode(frame, name):
    target = OUT / (name + "_embeddings.npy")

    result = np.lib.format.open_memmap(
        target,
        mode="w+",
        dtype=np.float32,
        shape=(len(frame), 768)
    )

    started = time.time()

    for i in range(0, len(frame), BATCH):
        texts = [
            prepare(t)
            for t in frame.text.iloc[i:i+BATCH]
        ]

        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        output = encoder(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1)

        vectors = (
            output.last_hidden_state * mask
        ).sum(1) / mask.sum(1).clamp(min=1)

        vectors = torch.nn.functional.normalize(
            vectors, p=2, dim=1
        )

        assert torch.isfinite(vectors).all()

        result[i:i+len(texts)] = vectors.numpy()

        if i % 512 == 0:
            result.flush()

            completed = min(i+BATCH, len(frame))
            elapsed = time.time()-started

            eta = (
                elapsed / completed
                * (len(frame)-completed) / 60
            )

            print(
                f"{name}: {completed}/{len(frame)} "
                f"| ETA {eta:.1f} min",
                flush=True
            )

    result.flush()
    return result

X_train = encode(train, "train")
X_val = encode(val, "validation")

y_train = train.label_encoded.to_numpy()
y_val = val.label_encoded.to_numpy()

print("TRAINING TRANSFORMER CLASSIFIER", flush=True)

classifier = LogisticRegression(
    C=10,
    solver="lbfgs",
    class_weight={
        0: 1,
        1: 8,
        2: 1,
        3: 2
    },
    max_iter=1000,
    random_state=SEED
)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always", ConvergenceWarning)
    classifier.fit(X_train, y_train)

converged = not any(
    issubclass(w.category, ConvergenceWarning)
    for w in caught
)

assert converged, "Classifier did not converge"

pred = classifier.predict(X_val)

p, r, f, support = precision_recall_fscore_support(
    y_val,
    pred,
    labels=[0,1,2,3],
    zero_division=0
)

metrics = {
    "accuracy": float(accuracy_score(y_val, pred)),
    "macro_precision": float(p.mean()),
    "macro_recall": float(r.mean()),
    "macro_f1": float(f.mean()),
    "weighted_f1": float(np.average(f, weights=support))
}

for i, label in enumerate(
    ["safe", "spam", "phishing", "scam"]
):
    metrics[label+"_precision"] = float(p[i])
    metrics[label+"_recall"] = float(r[i])
    metrics[label+"_f1"] = float(f[i])

passed = sum(v >= 0.90 for v in metrics.values())

model_path = OUT / "transformer_classifier.pkl"

joblib.dump(classifier, model_path)

for s, path in paths.items():
    assert sha256(path) == hashes[s]

report = {
    "encoder": MODEL,
    "encoder_frozen": True,
    "embedding_size": 768,
    "max_tokens": MAX_LENGTH,
    "max_text_characters": 8000,
    "pooling": "attention_mask_mean",
    "embedding_normalization": "l2",
    "training_samples": len(train),
    "validation_samples": len(val),
    "metrics": metrics,
    "metrics_passed": passed,
    "strict_validation_pass": passed == 17,
    "confusion_matrix": confusion_matrix(
        y_val, pred, labels=[0,1,2,3]
    ).tolist(),
    "classifier_sha256": sha256(model_path),
    "converged": converged,
    "original_hashes_verified": True,
    "semantic_label_review_complete": False,
    "test_predictions_performed": False,
    "production_approved": False,
    "elapsed_minutes": (time.time()-START)/60
}

save_json("FINAL_TRANSFORMER_REPORT.json", report)

print("\n" + "=" * 65)
print("FINAL TRANSFORMER REPORT")

for key, value in metrics.items():
    print(f"{key:24s}: {value*100:.2f}%")

print("METRICS PASSED:", passed, "/17")
print("STRICT GATE:", "PASS" if passed == 17 else "FAIL")
print("ORIGINAL HASHES: PASS")
print("PRODUCTION CHANGED: NO")
print("ELAPSED MINUTES:", report["elapsed_minutes"])
print("OUTPUT:", OUT)
print("=" * 65)
