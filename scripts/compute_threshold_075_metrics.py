"""Compute exact test metrics at threshold 0.75 for phase7_4 URL model."""
import sys
sys.path.insert(0, 'backend')

import joblib
import numpy as np
import pandas as pd
import math
import re
from pathlib import Path
from collections import Counter

MODEL_DIR = Path('models/candidates/phase7_4/url')
TEST_CSV = Path('data/processed/phase6_8_training_ready/url/url_test.csv')

model = joblib.load(MODEL_DIR / 'url_classifier.pkl')
domain_lookup = joblib.load(MODEL_DIR / 'domain_lookup.pkl')
df = pd.read_csv(TEST_CSV)
y = df['label_encoded'].values

SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "link", "review",
    "country", "kim", "loan", "win", "download", "stream", "racing", "bid",
    "party", "accountant", "date", "faith",
}
SUSPICIOUS_KEYWORDS = {
    "login", "secure", "account", "verify", "update", "signin", "sign-in",
    "bank", "paypal", "webscr", "confirm", "suspended", "locked", "alert",
    "security", "payment", "bonus", "prize", "winner", "claim",
}
SHORTENED_DOMAINS = [
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "short.ly",
    "is.gd", "buff.ly", "adf.ly", "bc.vc", "tiny.cc",
]
EXECUTABLE_EXTS = [".exe", ".apk", ".zip", ".rar", ".scr"]
SPECIAL_CHARS = set(r"""!@#$%^&*()_+={}[]|\:;"'<>,?/~`""")


def _calc_entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract(url, dl):
    u = str(url)
    parsed = re.match(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*)://([^/?#]+)(.*)$", u)
    if parsed:
        domain = parsed.group(1).lower()
        rest = parsed.group(2)
    else:
        parts = u.split("/", 1)
        domain = parts[0].lower()
        rest = u[len(domain):]
    host_part = domain.split(":")[0]

    path = rest.split("?", 1)[0]
    query = rest.split("?", 1)[1] if "?" in rest else ""

    fl = []
    fl.append(float(len(u)))
    fl.append(float(len(domain)))
    fl.append(float(len(path)))
    fl.append(float(len(domain.split(".")) - 2 if domain.count(".") > 1 else 0))
    fl.append(1.0 if re.match(r"^\d+\.\d+\.\d+\.\d+$", host_part) else 0.0)
    fl.append(1.0 if "@" in u else 0.0)
    fl.append(1.0 if (":" in domain and not domain.startswith("[")) else 0.0)
    fl.append(float(domain.count("-")))
    fl.append(sum(c.isdigit() for c in domain) / max(len(domain), 1))
    fl.append(float(sum(1 for c in u if c in SPECIAL_CHARS)))
    fl.append(_calc_entropy(u))
    fl.append(float(len([p for p in path.split("/") if p])))
    fl.append(1.0 if any(path.endswith(e) for e in EXECUTABLE_EXTS) else 0.0)
    fl.append(1.0 if any(s in domain for s in SHORTENED_DOMAINS) else 0.0)
    tld = domain.split(".")[-1] if "." in domain else ""
    fl.append(1.0 if tld.lower() in SUSPICIOUS_TLDS else 0.0)
    fl.append(float(sum(c.isdigit() for c in u)))
    fl.append(float(sum(1 for c in path if c in SPECIAL_CHARS)))
    fl.append(float(len(query)))
    u_lower = u.lower()
    fl.append(1.0 if any(kw in u_lower for kw in SUSPICIOUS_KEYWORDS) else 0.0)
    fl.append(float(u_lower.count("www")))
    fl.append(float(len(tld)))
    fl.append(1.0 if "//" in path else 0.0)
    fl.append(float(u.count("%")))
    sc, pc = dl.get(domain, (0, 0))
    tot = sc + pc
    fl.append(1.0 if sc > 0 else 0.0)
    fl.append(1.0 if pc > 0 else 0.0)
    fl.append(pc / max(tot, 1))
    fl.append(math.log1p(tot))
    return fl


X = np.array([extract(u, domain_lookup) for u in df['url']], dtype=float)
proba = model.predict_proba(X)
classes = list(model.classes_)
phish_idx = classes.index(1)
phish_p = proba[:, phish_idx]

for thr in [0.75]:
    y_pred = (phish_p >= thr).astype(int)
    y_true_bin = (y == 2).astype(int)
    tp = int(np.sum((y_true_bin == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true_bin == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true_bin == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true_bin == 0) & (y_pred == 0)))

    p1 = tp / (tp + fp) if (tp + fp) > 0 else 0
    r1 = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_1 = 2 * p1 * r1 / (p1 + r1) if (p1 + r1) > 0 else 0

    p0 = tn / (tn + fn) if (tn + fn) > 0 else 0
    r0 = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1_0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) > 0 else 0

    acc = (tp + tn) / (tp + tn + fp + fn)
    macro_f1 = (f1_0 + f1_1) / 2

    print(f"Threshold {thr}:")
    print(f"  Confusion matrix (safe,phishing): [[{tn},{fp}],[{fn},{tp}]]")
    print(f"  Accuracy: {acc:.6f}")
    print(f"  Safe: prec={p0:.6f} rec={r0:.6f} f1={f1_0:.6f} support={tn+fn}")
    print(f"  Phish: prec={p1:.6f} rec={r1:.6f} f1={f1_1:.6f} support={tp+fn}")
    print(f"  Macro F1: {macro_f1:.6f}")
    print(f"  Phish recall: {r1:.6f}")
    print(f"  Targets met: {r1 >= 0.85 and macro_f1 >= 0.80}")
