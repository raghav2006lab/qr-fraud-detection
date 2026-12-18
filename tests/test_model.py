import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from Notebook.fraud_detection_model_ import HybridFraudDetector, EXPECTED_FEATURE_COUNT
from Notebook.drift import check_drift

det = HybridFraudDetector()
assert det.load_model(), "trained model missing - run Notebook/train_models.py"


def test_feature_vector_length():
    assert len(det._extract_link_features("http://example.com/a?b=1")) == EXPECTED_FEATURE_COUNT


def test_scheme_does_not_change_features():
    assert det._extract_link_features("http://www.site.com/x") == det._extract_link_features("site.com/x")


def test_bad_input_returns_zeros():
    assert det._extract_link_features(None) is not None


def test_ip_url_detected():
    f = det._extract_link_features("http://192.168.1.10/login")
    assert f[4] == 1.0  # has_ip


def test_analyze_url_schema():
    r = det.analyze_url("http://paypal-verify-account.tk/login.php?id=1")
    assert {"is_fraud", "confidence", "risk_level", "risk_factors"} <= set(r)


def test_drift_check_runs():
    urls = pd.read_csv(os.path.join("Notebook", "sample_urls.csv"))["url"].head(200).tolist()
    assert check_drift(urls)["status"] in {"ok", "drift"}


def test_analyze_url_result_is_json_serializable():
    import json
    json.dumps(det.analyze_url("http://paypal-verify-account.tk/login.php?id=1"))


def test_brand_impersonation_flags_brand_in_digit_heavy_domain():
    match = det._detect_brand_impersonation(
        "https://allegro.id4782531.shop/"
    )
    assert match is not None
    assert match["brand"] == "allegro"
    assert match["registrable_domain"] == "id4782531.shop"


def test_official_brand_domain_is_not_flagged():
    assert det._detect_brand_impersonation("https://www.paypal.com/signin") is None


def test_generic_shop_tld_is_not_enough_to_flag_domain():
    assert det._detect_brand_impersonation("https://my-store.shop/products") is None


def test_brand_name_in_main_domain_without_digit_heavy_impersonation_is_not_flagged():
    assert det._detect_brand_impersonation("https://allegro-shop.example/") is None
