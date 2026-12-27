"""
ML Training Scripts for Cyber Shield AI
Trains text and URL classifiers using TF-IDF + multiple ML algorithms.

FIXES APPLIED:
- Data leakage fixed: TF-IDF vectorizer fitted ONLY on training data (via Pipeline).
- Model comparison: Logistic Regression, MultinomialNB (text), RandomForest, XGBoost.
- Train/Validation/Test split with stratification (70/15/15), random_state=42.
- Evaluation reports saved to reports/ (JSON, CSV).
- model_metadata.json saved alongside artifacts.
- Synthetic development dataset clearly labelled (no real-world claims).

DATASET NOTE:
All training data is SYNTHETIC/HARDCODED in this file (development dataset).
No external dataset files exist. Sources, licences, and record counts are documented
in docs/DATASET_DOCUMENTATION.md. Do NOT claim these are real-world datasets.
"""
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import xgboost as xgb

# Paths
BASE_DIR = Path(__file__).parent.parent
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Add backend to path (for config consistency)
sys.path.insert(0, str(BASE_DIR / "backend"))

LABEL_MAP = {"safe": 0, "spam": 1, "phishing": 2, "scam": 3}
LABEL_REVERSE = {v: k for k, v in LABEL_MAP.items()}
CLASS_LABELS = ["safe", "spam", "phishing", "scam"]

# ============================================================
# 1. Synthetic Development Dataset (clearly labelled)
# ============================================================
SAFE_TEXT = [
    "Hello, how are you?", "Meeting at 5 PM today", "Project update: quarterly report attached",
    "Dinner at 8 PM, see you there", "Office closed on weekends", "Lunch break at 1 PM",
    "Train delayed by 15 minutes", "Flight status: on time", "Grocery list: milk, bread, eggs",
    "Weather forecast for tomorrow", "Birthday party invitation", "Weekend trip to Goa",
    "Movie tickets booked", "Restaurant reservation confirmed", "Library book due date",
    "Gym membership renewal", "Bank statement available online", "Electricity bill payment reminder",
    "Mobile recharge successful", "Train ticket confirmed",
    "Namaste, kaise ho?", "Aaj ka meeting 5 baje hai", "Subha bakhair, kya haal hai?",
    "Namaskara, hegiddira?", "Nanna office hoguttene", "Chai pi", "Khana khaya?",
    "Shukriya", "Dhanyavadagalu",
]
SPAM_TEXT = [
    "Congratulations! You won ₹10,00,000 lottery. Claim now: bit.ly/win-now",
    "URGENT: Your account will be suspended. Verify immediately: tinyurl.com/verify",
    "FREE iPhone 15! Click here to claim: goo.gl/freeiphone",
    "You have been selected for a cash prize. Reply YES to claim",
    "Earn ₹50,000 per week working from home. No experience needed",
    "Your Amazon order is delayed. Track here: bit.ly/track-order",
    "Limited time offer: 90% off all products. Shop now!",
    "Your KYC verification failed. Update details immediately",
    "Congrats! You won a cruise vacation. Pay processing fee to claim",
    "Make money fast! ₹1000 per day. Join now: ow.ly/makemoney",
    "Free entry to lucky draw. Register now: t.co/lucky-draw",
    "Your credit card limit increased. Activate now: bit.ly/activate-card",
    "Urgent: unpaid invoice ₹25,000. Pay immediately to avoid legal action",
    "Earn from home! Daily payout. No investment required",
    "You are our lucky winner! Claim your gift: tinyurl.com/gift",
    "Free Bitcoin! Invest ₹5000 get ₹50000. Limited slots",
    "Your account locked due to suspicious activity. Verify: bit.ly/unlock",
    "Congratulations! iPhone 14 Pro Max winner. Shipping fee ₹299",
    "Work from home earn ₹30000 monthly. Contact now",
    "Your PAN card blocked. Update Aadhaar link immediately",
    "Prize money ₹5 lakh won. Pay GST to release: goo.gl/prize",
    "Namma lottery jitthiddeera, claim madthiri",
    "Urgent: khata band hogalilla, verify madthiri",
    "Free recharge jeetthiddeera, link click madthiri",
    "Congratulations! ₹10 lakh jiitya, claim seeli",
]
PHISHING_TEXT = [
    "Your bank account will be blocked. Verify PAN and Aadhaar immediately at secure-bank-login.com",
    "UPI transaction failed. Refund pending. Click here to verify: paytm-verify.com",
    "Google Pay KYC expired. Update now to continue using services: gpay-kyc.com",
    "Your SBI account suspended. Login to reactivate: sbi-online-verify.net",
    "Income Tax Department: Refund of ₹45,000 approved. Claim at tax-refund.gov.in",
    "PayPal: Unauthorized login detected. Secure your account: paypal-security.net",
    "Amazon: Your order #AMZ12345 shipping failed. Reschedule: amazon-delays.com",
    "WhatsApp: Your account will expire. Extend now: whatsapp-extend.com",
    "Netflix: Payment failed. Update payment method: netflix-billing.com",
    "Apple ID: Suspicious sign-in attempt. Verify identity: apple-verify.net",
    "HDFC Bank: ATM card blocked. Unblock now: hdfc-verify.com",
    "IRCTC: Train ticket booking failed. Retry payment: irctc-pay.net",
    "PhonePe: Money request from unknown user. Accept or decline: phonepe-request.com",
    "Flipkart: Your order cancelled. Refund ₹2,500 to account: flipkart-refund.net",
    "LIC: Policy premium due. Pay now to avoid lapse: lic-pay.com",
    "EPFO: PF withdrawal approved. Claim amount: epfo-claim.net",
    "Aadhaar: Biometric update required. Schedule appointment: aadhaar-update.gov.in",
    "BSNL: Broadband connection suspended. Pay bill: bsnl-pay.net",
    "Airtel: Your number will be deactivated. Recharge now: airtel-recharge.com",
    "Jio: Unlimited data offer expired. Renew: jio-renew.net",
    "Bank me khata band ho jayega. Verify karo: secure-bank-login.com",
    "UPI payment fail. Refund ke liye click karo: paytm-verify.com",
    "Neevu bank khateya block agiddiri. Aadhaar verify madthiri: secure-bank.com",
    "PhonePe request bandide, accept madthiri: phonepe-request.com",
]
SCAM_TEXT = [
    "I am a prince from Nigeria. Help me transfer $10 million. 50% commission for you",
    "Your relative arrested in Dubai. Send ₹50,000 for bail immediately via UPI",
    "Online job: data entry ₹500/day. Pay registration fee ₹2000 to start",
    "Investment scheme: Double your money in 15 days. Guaranteed returns",
    "Love scam: I need money for flight ticket to meet you. Send via PayPal",
    "Charity scam: Donate for flood victims. 100% tax exempt. UPI: charity@upi",
    "Loan scam: Instant personal loan no collateral. Pay processing fee first",
    "Crypto scam: Elon Musk giveaway. Send 0.1 BTC get 1 BTC back instantly",
    "Matrimony scam: I love you, but need money for visa. Send ₹1 lakh",
    "Fake tech support: Your computer has virus. Call +91-XXXXX for remote fix",
    "Ponzi scheme: Join our MLM business. Earn ₹1 lakh per month. Refer friends",
    "Gold investment: Buy 24K gold at discount. Pay advance to reserve",
    "Property scam: Flat at 50% below market rate. Token amount ₹50,000",
    "Education scam: Admission in top college without entrance. Donation required",
    "Visa scam: Work permit to Canada. Process fee ₹25,000. Guaranteed job",
    "Lottery scam: You won UK lottery £500,000. Pay processing fee to claim",
    "Online dating: Send money for emergency surgery. I will repay next week",
    "Pension scam: Transfer PF to get higher returns. Guaranteed 20% profit",
    "Aadhaar scam: Your Aadhaar misused. Pay ₹1000 to clear your name",
    "Job scam: Work from home data entry. Pay ₹5000 training fee. Start today",
    "Scammer se bachao, paisa mat do: hai kar lo",
    "Nigeria prince se $10 million transfer, 50% commission",
    "Relative Dubai mein arrest. ₹50,000 bail ke liye bhejo",
]

texts = SAFE_TEXT + SPAM_TEXT + PHISHING_TEXT + SCAM_TEXT
labels = (["safe"] * len(SAFE_TEXT) + ["spam"] * len(SPAM_TEXT) +
          ["phishing"] * len(PHISHING_TEXT) + ["scam"] * len(SCAM_TEXT))
text_df = pd.DataFrame({"text": texts, "label": labels})
text_df["label_encoded"] = text_df["label"].map(LABEL_MAP)

# URL dataset
SAFE_URLS = [
    "https://www.google.com", "https://www.youtube.com", "https://www.amazon.in",
    "https://www.flipkart.com", "https://www.paytm.com", "https://www.phonepe.com",
    "https://www.sbi.co.in", "https://www.hdfcbank.com", "https://www.icicibank.com",
    "https://www.bankofbaroda.co.in", "https://www.irctc.co.in", "https://www.npci.org.in",
    "https://www.uidai.gov.in", "https://www.incometax.gov.in", "https://www.amazon.com",
    "https://www.github.com", "https://www.wikipedia.org", "https://www.microsoft.com",
    "https://www.apple.com", "https://www.netflix.com", "https://www.swiggy.com",
    "https://www.zomato.com", "https://www.ola.com", "https://www.uber.com",
    "https://www.makemytrip.com", "https://www.yatra.com", "https://www.policybazaar.com",
    "https://www.zerodha.com", "https://www.groww.in", "https://www.upstox.com",
    "https://www.nseindia.com", "https://www.bseindia.com",
]
SPAM_URLS = [
    "https://bit.ly/3xYz7Ab", "https://tinyurl.com/win-free-iphone", "https://goo.gl/free-money-now",
    "https://ow.ly/earn50k", "https://t.co/lucky-draw-2024", "https://tinyurl.com/claim-prize",
    "https://bit.ly/suspended-account", "https://goo.gl/verify-kyc-now",
    "https://bit.ly/update-pan-aadhaar", "https://tinyurl.com/activate-card",
    "https://goo.gl/lucky-winner", "https://bit.ly/free-recharge",
    "https://tinyurl.com/limited-offer", "https://ow.ly/work-from-home",
]
PHISHING_URLS = [
    "https://secure-bank-login.com/verify", "https://paytm-verify.com/kyc",
    "https://gpay-kyc.com/update", "https://sbi-online-verify.net/reactivate",
    "https://tax-refund.gov.in/claim", "https://paypal-security.net/secure",
    "https://amazon-delays.com/reschedule", "https://whatsapp-extend.com/account",
    "https://netflix-billing.com/update", "https://apple-verify.net/signin",
    "https://hdfc-verify.com/unblock", "https://irctc-pay.net/retry",
    "https://phonepe-request.com/accept", "https://flipkart-refund.net/claim",
    "https://lic-pay.com/premium", "https://epfo-claim.net/withdraw",
    "https://aadhaar-update.gov.in/biometric", "https://bsnl-pay.net/bill",
    "https://airtel-recharge.com/number", "https://jio-renew.net/data",
]
SCAM_URLS = [
    "https://nigeria-prince-transfer.com/help", "https://dubai-bail-scam.com/send-money",
    "https://data-entry-job.com/register", "https://double-money-scheme.com/invest",
    "https://love-scam.com/flight-ticket", "https://flood-charity.com/donate",
    "https://instant-loan.com/apply", "https://elon-crypto-giveaway.com/claim",
    "https://matrimony-scam.com/visa-money", "https://tech-support-scam.com/fix-virus",
    "https://mlm-business.com/join", "https://discount-gold.com/reserve",
    "https://fake-property.com/token", "https://college-donation.com/admission",
    "https://canada-work-visa.com/process", "https://uk-lottery.com/claim",
    "https://emergency-surgery.com/send", "https://pf-transfer-scam.com/invest",
    "https://aadhaar-misuse.com/clear", "https://data-entry-fee.com/training",
]

urls = SAFE_URLS + SPAM_URLS + PHISHING_URLS + SCAM_URLS
url_labels = (["safe"] * len(SAFE_URLS) + ["spam"] * len(SPAM_URLS) +
              ["phishing"] * len(PHISHING_URLS) + ["scam"] * len(SCAM_URLS))
url_df = pd.DataFrame({"url": urls, "label": url_labels})
url_df["label_encoded"] = url_df["label"].map(LABEL_MAP)

FEATURE_ORDER = [
    "url_length", "domain_length", "path_length", "subdomain_count",
    "has_ip", "has_at_symbol", "has_port", "hyphen_count",
    "digit_ratio", "special_char_count", "entropy",
    "path_depth", "has_executable", "is_shortened",
]


def extract_url_features(url: str) -> dict:
    from urllib.parse import urlparse
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    path = parsed.path
    features = {
        "url_length": len(url),
        "domain_length": len(domain),
        "path_length": len(path),
        "subdomain_count": len(domain.split(".")) - 2 if domain.count(".") > 1 else 0,
        "has_ip": bool(re.match(r'^\d+\.\d+\.\d+\.\d+$', domain.split(":")[0])),
        "has_at_symbol": "@" in url,
        "has_port": ":" in domain and not domain.startswith("["),
        "hyphen_count": domain.count("-"),
        "digit_ratio": sum(c.isdigit() for c in domain) / max(len(domain), 1),
        "special_char_count": sum(1 for c in url if c in "!@#$%^&*()_+={}[]|\\:;\"'<>,?/~`"),
        "entropy": 0.0,
        "path_depth": len([p for p in path.split("/") if p]),
        "has_executable": any(path.endswith(ext) for ext in [".exe", ".apk", ".zip", ".rar", ".scr"]),
        "is_shortened": any(s in domain for s in [
            "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "short.ly",
            "is.gd", "buff.ly", "adf.ly", "bc.vc", "tiny.cc",
        ]),
    }
    if len(url) > 0:
        probs = [url.count(c) / len(url) for c in set(url)]
        features["entropy"] = -sum(p * np.log2(p) for p in probs if p > 0)
    return features


def features_to_vector(features: dict) -> list:
    vector = []
    for f in FEATURE_ORDER:
        val = features.get(f, 0)
        if isinstance(val, bool):
            val = 1.0 if val else 0.0
        vector.append(float(val))
    return vector


def evaluate_model(y_true, y_pred, labels):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    per_class = {}
    for i, lab in enumerate(labels):
        per_class[lab] = {
            "precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
        }
    return {
        "accuracy": float(acc),
        "macro_precision": float(macro[0]), "macro_recall": float(macro[1]), "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]), "weighted_recall": float(weighted[1]), "weighted_f1": float(weighted[2]),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def main():
    print("=" * 60)
    print("Cyber Shield AI - ML Training (Development Dataset)")
    print("=" * 60)
    print(f"Text samples: {len(text_df)}  {text_df['label'].value_counts().to_dict()}")
    print(f"URL samples:  {len(url_df)}  {url_df['label'].value_counts().to_dict()}")

    # ---- TEXT MODEL ----
    print("\n=== Training Text Classifier ===")
    X_text = text_df["text"].to_numpy(dtype=str)
    y_text = text_df["label_encoded"].to_numpy(dtype=int)

    # 70/15/15 split, stratified, no leakage: split raw text first
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X_text, y_text, test_size=0.3, random_state=42, stratify=y_text
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp
    )
    print(f"Text split: train={len(X_tr)} val={len(X_val)} test={len(X_te)}")

    # Fit vectorizer ONLY on training data
    vectorizer = TfidfVectorizer(
        max_features=5000, ngram_range=(1, 2), analyzer="word",
        lowercase=True, min_df=1, max_df=0.9, sublinear_tf=True,
    )
    X_tr_vec = vectorizer.fit_transform(X_tr)
    X_val_vec = vectorizer.transform(X_val)
    X_te_vec = vectorizer.transform(X_te)

    text_models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42, n_jobs=1),
        "MultinomialNB": MultinomialNB(),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
        "XGBoost": xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                                     objective="multi:softprob", random_state=42, n_jobs=1, verbosity=0),
    }

    text_results = {}
    best_text_name, best_text_model, best_text_val_f1 = None, None, -1.0
    for name, model in text_models.items():
        model.fit(X_tr_vec, y_tr)
        val_pred = model.predict(X_val_vec)
        metrics = evaluate_model(y_val, val_pred, list(range(4)))
        text_results[name] = metrics
        print(f"  {name}: val macro_f1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f}")
        if metrics["macro_f1"] > best_text_val_f1:
            best_text_val_f1 = metrics["macro_f1"]
            best_text_name = name
            best_text_model = model

    # Final test evaluation on best model
    test_pred = best_text_model.predict(X_te_vec)
    text_test_metrics = evaluate_model(y_te, test_pred, list(range(4)))
    text_test_metrics["selected_model"] = best_text_name
    print(f"\nSelected text model: {best_text_name} (val macro_f1={best_text_val_f1:.4f})")
    print(f"Test accuracy: {text_test_metrics['accuracy']:.4f}  macro_f1: {text_test_metrics['macro_f1']:.4f}")

    # Save artifacts (only after successful training/eval)
    joblib.dump(best_text_model, MODELS_DIR / "text_classifier.pkl")
    joblib.dump(vectorizer, MODELS_DIR / "text_vectorizer.pkl")
    joblib.dump(LABEL_MAP, MODELS_DIR / "label_map.pkl")
    joblib.dump(FEATURE_ORDER, MODELS_DIR / "url_feature_names.pkl")

    # Reports
    save_json(REPORTS_DIR / "text_classification_report.json", {
        "dataset": "synthetic_development",
        "dataset_size": len(text_df),
        "class_distribution": text_df["label"].value_counts().to_dict(),
        "split": {"train": len(X_tr), "validation": len(X_val), "test": len(X_te)},
        "models": text_results,
        "selected_model": best_text_name,
        "test_metrics": text_test_metrics,
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
    })
    # confusion matrix csv
    cm = np.array(text_test_metrics["confusion_matrix"])
    pd.DataFrame(cm, index=CLASS_LABELS, columns=CLASS_LABELS).to_csv(
        REPORTS_DIR / "text_confusion_matrix.csv"
    )
    model_comparison_text = pd.DataFrame([
        {"model": n, "val_macro_f1": text_results[n]["macro_f1"],
         "val_accuracy": text_results[n]["accuracy"]}
        for n in text_results
    ])
    model_comparison_text.to_csv(REPORTS_DIR / "model_comparison_text.csv", index=False)

    # ---- URL MODEL ----
    print("\n=== Training URL Classifier ===")
    feature_list = [extract_url_features(u) for u in url_df["url"]]
    X_url = np.array([features_to_vector(f) for f in feature_list], dtype=float)
    y_url = url_df["label_encoded"].to_numpy(dtype=int)

    X_tr_u, X_tmp_u, y_tr_u, y_tmp_u = train_test_split(
        X_url, y_url, test_size=0.3, random_state=42, stratify=y_url
    )
    X_val_u, X_te_u, y_val_u, y_te_u = train_test_split(
        X_tmp_u, y_tmp_u, test_size=0.5, random_state=42, stratify=y_tmp_u
    )
    print(f"URL split: train={len(X_tr_u)} val={len(X_val_u)} test={len(X_te_u)}")

    url_models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42, n_jobs=1),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
        "XGBoost": xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1,
                                     objective="multi:softprob", random_state=42, n_jobs=1, verbosity=0),
    }

    url_results = {}
    best_url_name, best_url_model, best_url_val_f1 = None, None, -1.0
    for name, model in url_models.items():
        model.fit(X_tr_u, y_tr_u)
        val_pred = model.predict(X_val_u)
        metrics = evaluate_model(y_val_u, val_pred, list(range(4)))
        url_results[name] = metrics
        print(f"  {name}: val macro_f1={metrics['macro_f1']:.4f} acc={metrics['accuracy']:.4f}")
        if metrics["macro_f1"] > best_url_val_f1:
            best_url_val_f1 = metrics["macro_f1"]
            best_url_name = name
            best_url_model = model

    url_test_pred = best_url_model.predict(X_te_u)
    url_test_metrics = evaluate_model(y_te_u, url_test_pred, list(range(4)))
    url_test_metrics["selected_model"] = best_url_name
    print(f"\nSelected URL model: {best_url_name} (val macro_f1={best_url_val_f1:.4f})")
    print(f"Test accuracy: {url_test_metrics['accuracy']:.4f}  macro_f1: {url_test_metrics['macro_f1']:.4f}")

    joblib.dump(best_url_model, MODELS_DIR / "url_classifier.pkl")

    save_json(REPORTS_DIR / "url_classification_report.json", {
        "dataset": "synthetic_development",
        "dataset_size": len(url_df),
        "class_distribution": url_df["label"].value_counts().to_dict(),
        "split": {"train": len(X_tr_u), "validation": len(X_val_u), "test": len(X_te_u)},
        "models": url_results,
        "selected_model": best_url_name,
        "test_metrics": url_test_metrics,
        "feature_order": FEATURE_ORDER,
        "evaluation_date": datetime.now(timezone.utc).isoformat(),
    })
    cm_u = np.array(url_test_metrics["confusion_matrix"])
    pd.DataFrame(cm_u, index=CLASS_LABELS, columns=CLASS_LABELS).to_csv(
        REPORTS_DIR / "url_confusion_matrix.csv"
    )
    pd.DataFrame([
        {"model": n, "val_macro_f1": url_results[n]["macro_f1"],
         "val_accuracy": url_results[n]["accuracy"]}
        for n in url_results
    ]).to_csv(REPORTS_DIR / "model_comparison_url.csv", index=False)

    # ---- Model metadata ----
    metadata = {
        "version": "2.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "synthetic_development",
        "text": {
            "algorithm": best_text_name,
            "feature_extraction": "TF-IDF (word, 1-2 grams, max_features=5000)",
            "classes": CLASS_LABELS,
            "split": "70/15/15 stratified, random_state=42",
            "test_metrics": text_test_metrics,
        },
        "url": {
            "algorithm": best_url_name,
            "feature_extraction": "14 lexical features",
            "feature_order": FEATURE_ORDER,
            "classes": CLASS_LABELS,
            "split": "70/15/15 stratified, random_state=42",
            "test_metrics": url_test_metrics,
        },
        "label_map": LABEL_MAP,
    }
    save_json(MODELS_DIR / "model_metadata.json", metadata)

    # Training summary
    save_json(REPORTS_DIR / "training_summary.json", {
        "text_samples": len(text_df), "url_samples": len(url_df),
        "text_selected": best_text_name, "url_selected": best_url_name,
        "text_test_accuracy": text_test_metrics["accuracy"],
        "text_test_macro_f1": text_test_metrics["macro_f1"],
        "url_test_accuracy": url_test_metrics["accuracy"],
        "url_test_macro_f1": url_test_metrics["macro_f1"],
        "completed_at": datetime.now(timezone.utc).isoformat(),
    })

    print("\n" + "=" * 60)
    print("Training complete. Artifacts and reports saved.")
    print("=" * 60)


if __name__ == "__main__":
    main()
