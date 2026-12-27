"""
Phase 5D.3 — Automated feature extraction tests for canonical_url_features.py
Cyber Shield AI

Candidate-only tests. No production code is exercised or modified.

Run:
    python -m unittest ml.candidates.phase5d_url.test_canonical_url_features
    (from the repo root, with the repo on sys.path)
"""

import math
import sys
import unittest
from pathlib import Path

# Ensure the candidates package root is importable when run directly.
_REPO_ROOT = Path(__file__).resolve().parents[3]  # .../my-app
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ml.candidates.phase5d_url.canonical_url_features import (  # noqa: E402
    FEATURE_ORDER,
    NUM_FEATURES,
    extract_url_features,
    features_to_vector,
    validate_features,
)

EXPECTED_FEATURE_ORDER = [
    "url_length",
    "hostname_length",
    "num_dots",
    "https_indicator",
    "has_explicit_scheme",
    "ip_host_indicator",
    "port_indicator",
    "subdomain_count",
    "path_depth",
    "query_param_count",
    "has_fragment",
    "special_char_count",
    "digit_count",
    "digit_ratio",
    "hostname_entropy",
    "path_entropy",
    "suspicious_keyword_count",
    "has_executable",
    "is_shortened",
    "tld_category",
]


class CanonicalFeaturesOrderTests(unittest.TestCase):
    """The fixed feature contract must be stable and well-defined."""

    def test_feature_order_matches_expected(self):
        self.assertEqual(FEATURE_ORDER, EXPECTED_FEATURE_ORDER)

    def test_num_features(self):
        self.assertEqual(NUM_FEATURES, 20)
        self.assertEqual(len(FEATURE_ORDER), 20)

    def test_feature_names_are_strings(self):
        for name in FEATURE_ORDER:
            self.assertIsInstance(name, str)
            self.assertTrue(name)


class CanonicalFeaturesExtractionTests(unittest.TestCase):
    """Core feature extraction correctness for representative inputs."""

    def _keys(self, feats):
        return set(feats.keys())

    def test_standard_https_url(self):
        url = "https://www.example.com/login?user=abc#section"
        feats = extract_url_features(url)
        self.assertEqual(self._keys(feats), set(FEATURE_ORDER))
        self.assertEqual(feats["url_length"], len(url))
        self.assertEqual(feats["https_indicator"], 1)
        self.assertEqual(feats["has_explicit_scheme"], 1)
        self.assertEqual(feats["num_dots"], 2)
        self.assertEqual(feats["hostname_length"], len("www.example.com"))
        self.assertEqual(feats["path_depth"], 1)
        self.assertEqual(feats["query_param_count"], 1)
        self.assertEqual(feats["has_fragment"], 1)
        self.assertEqual(feats["port_indicator"], 0)
        self.assertEqual(feats["ip_host_indicator"], 0)

    def test_scheme_less_url_adds_default_scheme_for_parsing_only(self):
        # scheme-less parsing must not collapse domain features
        plain = "example.com/path"
        with_scheme = "http://example.com/path"
        f1 = extract_url_features(plain)
        f2 = extract_url_features(with_scheme)

        # url_length reflects the ORIGINAL string (scheme-less is shorter)
        self.assertEqual(f1["url_length"], len(plain))
        self.assertEqual(f2["url_length"], len(with_scheme))

        # but hostname/path features must be identical (same parsed result)
        self.assertEqual(f1["hostname_length"], f2["hostname_length"])
        self.assertEqual(f1["num_dots"], f2["num_dots"])
        self.assertEqual(f1["path_depth"], f2["path_depth"])
        self.assertEqual(f1["subdomain_count"], f2["subdomain_count"])
        self.assertEqual(f1["has_explicit_scheme"], 0)
        self.assertEqual(f2["has_explicit_scheme"], 1)

    def test_scheme_less_https_indicator_is_zero(self):
        # https_indicator only fires when the original scheme was https
        feats = extract_url_features("example.com")
        self.assertEqual(feats["https_indicator"], 0)

    def test_ipv4_host(self):
        url = "http://192.168.1.1:8080/path/to/file.exe"
        feats = extract_url_features(url)
        self.assertEqual(feats["ip_host_indicator"], 1)
        self.assertEqual(feats["port_indicator"], 1)
        self.assertEqual(feats["has_executable"], 1)
        self.assertEqual(feats["num_dots"], 3)

    def test_port_indicator(self):
        self.assertEqual(extract_url_features("http://example.com:4443/")["port_indicator"], 1)
        self.assertEqual(extract_url_features("http://example.com/")["port_indicator"], 0)

    def test_subdomain_count(self):
        self.assertEqual(extract_url_features("a.b.c.example.com")["subdomain_count"], 3)
        self.assertEqual(extract_url_features("example.com")["subdomain_count"], 0)
        self.assertEqual(extract_url_features("www.example.com")["subdomain_count"], 1)

    def test_path_depth(self):
        self.assertEqual(extract_url_features("https://example.com/a/b/c")["path_depth"], 3)
        self.assertEqual(extract_url_features("https://example.com/")["path_depth"], 0)
        self.assertEqual(extract_url_features("https://example.com")["path_depth"], 0)

    def test_query_param_count(self):
        self.assertEqual(
            extract_url_features("https://example.com/?a=1&b=2&c=")["query_param_count"], 3
        )
        self.assertEqual(extract_url_features("https://example.com/")["query_param_count"], 0)

    def test_fragment_indicator(self):
        self.assertEqual(extract_url_features("https://example.com/#sec")["has_fragment"], 1)
        self.assertEqual(extract_url_features("https://example.com/")["has_fragment"], 0)

    def test_special_char_count(self):
        # '/' is NOT special; '?' '&' '=' '!' '@' ARE special
        url = "https://example.com/a!b@c?x=1&y=2"
        feats = extract_url_features(url)
        self.assertGreaterEqual(feats["special_char_count"], 1)

    def test_digit_count_and_ratio(self):
        url = "https://example.com/a1b2c3"
        feats = extract_url_features(url)
        self.assertEqual(feats["digit_count"], 3)
        self.assertAlmostEqual(feats["digit_ratio"], 3 / max(1, len(url)))
        self.assertGreaterEqual(feats["digit_ratio"], 0.0)
        self.assertLessEqual(feats["digit_ratio"], 1.0)

    def test_entropy_non_negative(self):
        url = "https://example.com/login-page"
        feats = extract_url_features(url)
        self.assertGreaterEqual(feats["hostname_entropy"], 0.0)
        self.assertGreaterEqual(feats["path_entropy"], 0.0)

    def test_suspicious_keyword_count(self):
        url = "https://example.com/login-secure-paypal-verify/"
        feats = extract_url_features(url)
        self.assertGreaterEqual(feats["suspicious_keyword_count"], 1)

    def test_executable_extension(self):
        self.assertEqual(
            extract_url_features("https://example.com/setup.exe")["has_executable"], 1
        )
        self.assertEqual(
            extract_url_features("https://example.com/setup.EXE")["has_executable"], 1
        )
        self.assertEqual(
            extract_url_features("https://example.com/setup.pdf")["has_executable"], 0
        )

    def test_url_shortener(self):
        self.assertEqual(extract_url_features("https://bit.ly/xyz123")["is_shortened"], 1)
        self.assertEqual(extract_url_features("https://example.com/xyz123")["is_shortened"], 0)

    def test_tld_categories(self):
        self.assertEqual(extract_url_features("https://example.com")["tld_category"], 0)   # generic
        self.assertEqual(extract_url_features("https://example.co.uk")["tld_category"], 1)  # country (uk)
        self.assertEqual(extract_url_features("https://example.xyz")["tld_category"], 2)    # suspicious

    def test_tld_category_unknown_when_no_dot(self):
        self.assertEqual(extract_url_features("localhost")["tld_category"], 3)

    def test_idn_hostname_encoded(self):
        # IDN hostname should not crash and should produce finite features
        feats = extract_url_features("https://مثال.إختبار/")
        self.assertEqual(self._keys(feats), set(FEATURE_ORDER))
        for k, v in feats.items():
            if isinstance(v, float):
                self.assertTrue(math.isfinite(v), f"{k} = {v}")

    def test_whitespace_stripped(self):
        feats = extract_url_features("  https://example.com/  ")
        self.assertEqual(feats["url_length"], len("https://example.com/"))


class CanonicalFeaturesEdgeCaseTests(unittest.TestCase):
    """Malformed / empty / non-string input must yield safe zero-vectors, never raise."""

    def _keys(self, feats):
        return set(feats.keys())

    def test_empty_string(self):
        feats = extract_url_features("")
        self.assertEqual(self._keys(feats), set(FEATURE_ORDER))
        self.assertEqual(feats["tld_category"], 3)

    def test_none_input(self):
        feats = extract_url_features(None)
        self.assertEqual(self._keys(feats), set(FEATURE_ORDER))
        self.assertEqual(feats["tld_category"], 3)

    def test_non_string_input(self):
        for bad in [123, 3.14, [], {}, object()]:
            feats = extract_url_features(bad)
            self.assertEqual(self._keys(feats), set(FEATURE_ORDER))
            self.assertEqual(feats["tld_category"], 3)

    def test_malformed_url_no_crash(self):
        for bad in ["::://", "http://", "://", "////", "a<>b"]:
            feats = extract_url_features(bad)
            self.assertEqual(self._keys(feats), set(FEATURE_ORDER))
            for k, v in feats.items():
                if isinstance(v, float):
                    self.assertTrue(math.isfinite(v))

    def test_determinism(self):
        url = "https://login-secure.example.com:8443/a/b?x=1#f"
        f1 = extract_url_features(url)
        f2 = extract_url_features(url)
        self.assertEqual(f1, f2)
        self.assertEqual(features_to_vector(f1), features_to_vector(f2))


class FeaturesToVectorTests(unittest.TestCase):
    """Vector conversion must match FEATURE_ORDER and be numeric."""

    def test_vector_length_and_order(self):
        feats = extract_url_features("https://example.com/login?a=1#f")
        vec = features_to_vector(feats)
        self.assertEqual(len(vec), NUM_FEATURES)
        for i, name in enumerate(FEATURE_ORDER):
            self.assertEqual(vec[i], float(feats[name]), f"mismatch at {name}")

    def test_vector_all_numeric_finite(self):
        feats = extract_url_features("https://example.com/a")
        vec = features_to_vector(feats)
        for v in vec:
            self.assertIsInstance(v, float)
            self.assertTrue(math.isfinite(v))

    def test_missing_features_become_zero(self):
        partial = {"url_length": 5}
        vec = features_to_vector(partial)
        self.assertEqual(len(vec), NUM_FEATURES)
        self.assertEqual(vec[0], 5.0)
        self.assertEqual(vec[1:], [0.0] * (NUM_FEATURES - 1))


class ValidateFeaturesTests(unittest.TestCase):
    """Validation must report missing / non-numeric / non-finite features."""

    def test_valid_features_pass(self):
        feats = extract_url_features("https://example.com/a")
        self.assertEqual(validate_features(feats), [])

    def test_missing_feature_reported(self):
        feats = extract_url_features("https://example.com/a")
        del feats["url_length"]
        errs = validate_features(feats)
        self.assertTrue(any("url_length" in e for e in errs))

    def test_non_numeric_reported(self):
        feats = extract_url_features("https://example.com/a")
        feats["num_dots"] = "not-a-number"
        errs = validate_features(feats)
        self.assertTrue(any("num_dots" in e for e in errs))

    def test_non_finite_reported(self):
        feats = extract_url_features("https://example.com/a")
        feats["hostname_entropy"] = float("nan")
        errs = validate_features(feats)
        self.assertTrue(any("hostname_entropy" in e for e in errs))

    def test_booleans_accepted(self):
        feats = extract_url_features("https://example.com/a")
        feats["ip_host_indicator"] = True
        self.assertEqual(validate_features(feats), [])


if __name__ == "__main__":
    unittest.main()
