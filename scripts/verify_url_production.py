"""
Verify production URL inference with phase7_4 model + domain features.
Tests whether any threshold achieves both macro_f1 >= 0.80 AND phishing recall >= 0.85.

This script EXACTLY replicates the phase7_4 training pipeline
(extract_url_features_27 + build_domain_lookup) so that inference features
match training features feature-for-feature.
"""
import sys
sys.path.insert(0, 'backend')

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
import math
import re
from collections import Counter

# Paths
MODEL_DIR = Path('models/candidates/phase7_4/url')
TEST_CSV = Path('data/processed/phase6_8_training_ready/url/url_test.csv')

# Load artifacts
model = joblib.load(MODEL_DIR / 'url_classifier.pkl')
feature_names = joblib.load(MODEL_DIR / 'url_feature_names.pkl')
label_map = joblib.load(MODEL_DIR / 'label_map.pkl')
domain_lookup = joblib.load(MODEL_DIR / 'domain_lookup.pkl')
threshold = float((MODEL_DIR / 'selected_threshold.txt').read_text().strip())

print(f"Model classes_: {model.classes_}")
print(f"Label map: {label_map}")
print(f"Feature count: {len(feature_names)}")
print(f"Domain lookup size: {len(domain_lookup)}")
print(f"Selected threshold: {threshold}")

# Load test data
df = pd.read_csv(TEST_CSV)
print(f"\nTest samples: {len(df)}")

y = df['label_encoded'].values
print(f"Label distribution: {dict(Counter(y))}")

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


def extract_url_features_27(url, domain_lookup):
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

    url_length = len(u)
    domain_length = len(domain)
    path_length = len(path)
    subdomain_count = len(domain.split(".")) - 2 if domain.count(".") > 1 else 0
    has_ip = 1.0 if re.match(r"^\d+\.\d+\.\d+\.\d+$", host_part) else 0.0
    has_at_symbol = 1.0 if "@" in u else 0.0
    has_port = 1.0 if (":" in domain and not domain.startswith("[")) else 0.0
    hyphen_count = domain.count("-")
    digit_ratio = sum(c.isdigit() for c in domain) / max(len(domain), 1)
    special_char_count = sum(1 for c in u if c in SPECIAL_CHARS)
    entropy = _calc_entropy(u)
    path_depth = len([p for p in path.split("/") if p])
    has_executable = 1.0 if any(path.endswith(ext) for ext in EXECUTABLE_EXTS) else 0.0
    is_shortened = 1.0 if any(s in domain for s in SHORTENED_DOMAINS) else 0.0

    tld = domain.split(".")[-1] if "." in domain else ""
    tld_is_suspicious = 1.0 if tld.lower() in SUSPICIOUS_TLDS else 0.0
    digit_count = sum(c.isdigit() for c in u)
    path_special_char_count = sum(1 for c in path if c in SPECIAL_CHARS)
    query_length = len(query)
    u_lower = u.lower()
    has_suspicious_keywords = 1.0 if any(kw in u_lower for kw in SUSPICIOUS_KEYWORDS) else 0.0
    www_count = u_lower.count("www")
    tld_length = len(tld)
    has_double_slash_redirect = 1.0 if "//" in path else 0.0
    percent_encoding_count = u.count("%")

    # domain_lookup stores (safe_count, phish_count) tuples
    safe_count, phish_count = domain_lookup.get(domain, (0, 0))
    total = safe_count + phish_count
    domain_seen_as_safe = 1.0 if safe_count > 0 else 0.0
    domain_seen_as_phishing = 1.0 if phish_count > 0 else 0.0
    domain_phish_ratio = phish_count / max(total, 1)
    domain_sample_count_log = math.log1p(total)

    return [
        url_length, domain_length, path_length, subdomain_count,
        has_ip, has_at_symbol, has_port, hyphen_count,
        digit_ratio, special_char_count, entropy, path_depth,
        has_executable, is_shortened,
        tld_is_suspicious, digit_count, path_special_char_count,
        query_length, has_suspicious_keywords, www_count,
        tld_length, has_double_slash_redirect, percent_encoding_count,
        domain_seen_as_safe, domain_seen_as_phishing,
        domain_phish_ratio, domain_sample_count_log,
    ]


# Extract features for all test samples
print("\nExtracting features (matching training pipeline)...")
feature_rows = []
domains_in_lookup = 0
for url in df['url']:
    feats = extract_url_features_27(url, domain_lookup)
    feature_rows.append(feats)
    # count how many test domains actually appear in the lookup
    parsed = re.match(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*)://([^/?#]+)(.*)$", str(url))
    domain = parsed.group(1).lower() if parsed else str(url).split("/", 1)[0].lower()
    if domain in domain_lookup:
        domains_in_lookup += 1

X = np.array(feature_rows, dtype=float)
print(f"Feature matrix shape: {X.shape}")
print(f"Test domains found in domain_lookup: {domains_in_lookup} / {len(df)}")

# Build feature vector in training order (feature_names from phase7_4 = 27 features)
X_ordered = np.array([[float(row[i]) for i in range(len(feature_names))] for row in X], dtype=float)
print(f"Ordered feature matrix shape: {X_ordered.shape}")

# Get probabilities
probabilities = model.predict_proba(X_ordered)
print(f"Probability shape: {probabilities.shape}")
print(f"Classes: {model.classes_}")

# Find phishing probability column index
classes = list(model.classes_)
if 2 in classes:
    phish_idx = classes.index(2)
elif 1 in classes:
    phish_idx = classes.index(1)
else:
    raise ValueError(f"Neither phishing label (2) nor 1 in classes {classes}")
print(f"Phishing probability column index: {phish_idx}")

phish_proba = probabilities[:, phish_idx]

# Evaluate at various thresholds
print("\n" + "=" * 60)
print(f"{'Threshold':>10} | {'PhishR':>8} | {'MacroF1':>8} | {'Targets Met':>12}")
print("=" * 60)

best = None
for thr in np.arange(0.05, 0.96, 0.01):
    y_pred = (phish_proba >= thr).astype(int)
    y_true_binary = (y == 2).astype(int)

    tp1 = int(np.sum((y_true_binary == 1) & (y_pred == 1)))
    fp1 = int(np.sum((y_true_binary == 0) & (y_pred == 1)))
    fn1 = int(np.sum((y_true_binary == 1) & (y_pred == 0)))
    tn1 = int(np.sum((y_true_binary == 0) & (y_pred == 0)))

    prec1 = tp1 / (tp1 + fp1) if (tp1 + fp1) > 0 else 0
    rec1 = tp1 / (tp1 + fn1) if (tp1 + fn1) > 0 else 0
    f1_1 = 2 * prec1 * rec1 / (prec1 + rec1) if (prec1 + rec1) > 0 else 0

    prec0 = tn1 / (tn1 + fn1) if (tn1 + fn1) > 0 else 0
    rec0 = tn1 / (tn1 + fp1) if (tn1 + fp1) > 0 else 0
    f1_0 = 2 * prec0 * rec0 / (prec0 + rec0) if (prec0 + rec0) > 0 else 0

    macro_f1 = (f1_0 + f1_1) / 2
    phish_r = rec1
    targets_met = phish_r >= 0.85 and macro_f1 >= 0.80

    if targets_met:
        print(f"{thr:>10.2f} | {phish_r:>8.4f} | {macro_f1:>8.4f} | {'*** YES ***':>12}")
        if best is None or phish_r > best[1]:
            best = (thr, phish_r, macro_f1)
    elif thr in (0.5, 0.86):
        print(f"{thr:>10.2f} | {phish_r:>8.4f} | {macro_f1:>8.4f} | {'NO':>12}")

if best:
    print(f"\nBest threshold meeting both targets: {best[0]:.2f}, phishR={best[1]:.4f}, macroF1={best[2]:.4f}")
else:
    print("\nNo threshold achieves both targets simultaneously.")

# Show selected threshold result
print("\n" + "=" * 60)
print(f"Selected threshold ({threshold}) result:")
thr = threshold
y_pred = (phish_proba >= thr).astype(int)
y_true_binary = (y == 2).astype(int)
tp1 = int(np.sum((y_true_binary == 1) & (y_pred == 1)))
fp1 = int(np.sum((y_true_binary == 0) & (y_pred == 1)))
fn1 = int(np.sum((y_true_binary == 1) & (y_pred == 0)))
tn1 = int(np.sum((y_true_binary == 0) & (y_pred == 0)))
prec1 = tp1 / (tp1 + fp1) if (tp1 + fp1) > 0 else 0
rec1 = tp1 / (tp1 + fn1) if (tp1 + fn1) > 0 else 0
f1_1 = 2 * prec1 * rec1 / (prec1 + rec1) if (prec1 + rec1) > 0 else 0
prec0 = tn1 / (tn1 + fn1) if (tn1 + fn1) > 0 else 0
rec0 = tn1 / (tn1 + fp1) if (tn1 + fp1) > 0 else 0
f1_0 = 2 * prec0 * rec0 / (prec0 + rec0) if (prec0 + rec0) > 0 else 0
macro_f1 = (f1_0 + f1_1) / 2
print(f"  Phishing recall: {rec1:.4f} (target >= 0.85) {'PASS' if rec1 >= 0.85 else 'FAIL'}")
print(f"  Macro F1:        {macro_f1:.4f} (target >= 0.80) {'PASS' if macro_f1 >= 0.80 else 'FAIL'}")
print(f"  Both met: {rec1 >= 0.85 and macro_f1 >= 0.80}")
