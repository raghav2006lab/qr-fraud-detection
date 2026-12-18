# This script contains the core machine learning model logic for fraud detection.
# It includes feature extraction, model training, saving, loading, and analysis functions.

# --- Standard Library Imports ---
import io
import time
import re
import hashlib
import json
import os
import sys
import math
import subprocess
import logging
import urllib.parse # Used for parsing URLs into components
from datetime import datetime # Added for calculating domain age

# --- Third-Party Library Imports ---
# Ensure these are in your pyproject.toml and installed (uv sync or uv pip install .)
import pandas as pd # Useful for data handling (especially for loading data from files)
import numpy as np # Essential for numerical operations and array handling
from PIL import Image # Pillow for image handling (used with pyzbar)
import pyzbar.pyzbar # For decoding QR codes from images
# scikit-learn (Machine Learning library)
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score # Evaluation metrics
from sklearn.ensemble import RandomForestClassifier # The ML model
from sklearn.preprocessing import StandardScaler # For feature scaling
from sklearn.model_selection import train_test_split # For splitting data
from sklearn.model_selection import cross_val_score # For cross-validation
# joblib (For efficient saving/loading of Python objects)
import joblib
# collections (For counting elements)
from collections import Counter

# For domain information lookup (like age) - Ensure 'python-whois' is installed
try:
    import whois
    HAS_WHOIS = True
    logger = logging.getLogger(__name__) # Ensure logger is defined before use
    logger.debug("python-whois imported successfully.")
except ImportError:
    HAS_WHOIS = False
    logger = logging.getLogger(__name__) # Ensure logger is defined even if import fails
    logger.warning("python-whois not installed or import failed. Domain age features will be unavailable.")
except Exception as e: # Catch other potential import issues
    HAS_WHOIS = False
    logger = logging.getLogger(__name__)
    logger.exception("Unexpected error importing python-whois.")


# Optional: OpenCV (cv2) for more advanced image processing if needed for QR codes.
import logging # Ensure logging is imported
logger = logging.getLogger(__name__) # Get logger for this module
try:
    import cv2
    HAS_CV2 = True # Use a clear constant for check
    logger.debug("OpenCV imported successfully.")
except ImportError:
    HAS_CV2 = False
    logger.warning("OpenCV import failed. Advanced QR code features (if implemented) might be limited.")
except Exception as e:
    HAS_CV2 = False
    logger.exception("Unexpected error importing OpenCV.")


# --- Model Saving/Loading Paths ---
# Define the directory where the trained model and scaler files will be saved.
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'trained_models')
MODEL_FILE = os.path.join(MODEL_DIR, 'fraud_detection_model.pkl')
SCALER_FILE = os.path.join(MODEL_DIR, 'fraud_detection_scaler.pkl')

# Create the model directory if it doesn't exist.
os.makedirs(MODEL_DIR, exist_ok=True)


# --- Feature Names Definition ---
# Define a global list of the names of features extracted from URLs.
# This list must exactly match the order and count of features returned by _extract_link_features.
# --- MODIFIED: Added two hypothetical features ---
feature_names = [
    "length", "num_dots", "num_slashes", "num_digits", "has_ip", "has_at_symbol",
    "keyword_count", "domain_length", "has_suspicious_tld", "entropy",
    "path_length", "has_query", "has_fragment", "num_hyphens", "num_subdomains",
    "digit_ratio", "num_params", "has_risky_extension", "path_depth",
    "num_special_chars", "has_port", "has_percent_encoding"
]
EXPECTED_FEATURE_COUNT = len(feature_names) # 22 offline lexical features


class HybridFraudDetector:
    """
    A hybrid system for detecting potential fraud in URLs or QR code contents.
    Combines heuristic feature extraction with a machine learning classifier.
    """
    def __init__(self):
        """Initializes the detector."""
        self.link_model = None
        self.link_scaler = None
        self.qr_model = None
        self.qr_scaler = None
        self.confidence_threshold = 0.7

        # Use the constants for clarity
        self.has_cv2 = HAS_CV2
        self.has_whois = HAS_WHOIS

        if os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE):
            logger.info(f"Found existing trained model and scaler files at '{MODEL_DIR}'.")
        else:
            logger.info(f"Trained model or scaler files not found at '{MODEL_DIR}'. Training may be required.")


    def _extract_link_features(self, url):
        """
        Extracts a numeric feature vector from a URL string (purely lexical, offline).
        The scheme (http/https) and a leading 'www.' are stripped first, because in the
        training dataset the scheme is a labelling artifact, not a real fraud signal.
        WHOIS/domain-age lookups were removed from the model features: they need network
        calls per URL and cannot be computed for 600k+ training rows.
        Returns:
            list[float]: EXPECTED_FEATURE_COUNT features (zeros on failure).
        """
        try:
            raw = str(url).strip()
            u = re.sub(r'^[a-zA-Z][a-zA-Z0-9+.-]*://', '', raw)   # drop scheme
            u = re.sub(r'^www\d?\.', '', u, flags=re.I)             # drop leading www.
            low = u.lower()

            # split into host / path / query / fragment
            frag = ''
            if '#' in u:
                u_nof, frag = u.split('#', 1)
            else:
                u_nof = u
            query = ''
            if '?' in u_nof:
                u_noq, query = u_nof.split('?', 1)
            else:
                u_noq = u_nof
            host_port, _, path = u_noq.partition('/')
            path = '/' + path if _ else ''
            host = host_port.split('@')[-1]
            has_port = int(bool(re.search(r':\d+$', host)))
            host = host.split(':')[0].lower()

            length = len(u)
            num_dots = u.count('.')
            num_slashes = u.count('/')
            num_digits = sum(c.isdigit() for c in u)
            has_ip = int(re.fullmatch(r'\d{1,3}(\.\d{1,3}){3}', host) is not None)
            has_at_symbol = int('@' in u)

            suspicious_keywords = ["login", "verify", "update", "bank", "secure", "account", "free",
                                   "win", "promo", "temp", "gift", "download", "file", "admin", "backup",
                                   "paypal", "signin", "confirm", "webscr", "password"]
            keyword_count = sum(1 for k in suspicious_keywords if k in low)

            domain_length = len(host)
            suspicious_tlds = ['.xyz', '.top', '.club', '.online', '.site', '.bid', '.cn', '.ru',
                               '.gq', '.cf', '.tk', '.ml', '.ga']
            parts = host.split('.')
            tld = '.' + parts[-1] if len(parts) > 1 else ''
            has_suspicious_tld = int(tld in suspicious_tlds)
            num_subdomains = max(0, len(parts) - 2) if not has_ip else 0

            d = ''.join(parts[:-1]) if len(parts) > 1 else host
            entropy = -sum((d.count(c) / len(d)) * math.log2(d.count(c) / len(d)) for c in set(d)) if d else 0

            path_length = len(path)
            has_query = int(bool(query))
            has_fragment = int(bool(frag))
            num_hyphens = u.count('-')
            digit_ratio = num_digits / length if length else 0
            num_params = query.count('&') + 1 if query else 0
            has_risky_extension = int(bool(re.search(r'\.(exe|zip|rar|scr|bat|apk|jar|msi|php|cgi)(\?|$)', low)))
            path_depth = len([p for p in path.split('/') if p])
            num_special_chars = sum(u.count(c) for c in '=&_%~$!*;')
            has_percent_encoding = int('%' in u)

            features = [length, num_dots, num_slashes, num_digits, has_ip, has_at_symbol,
                        keyword_count, domain_length, has_suspicious_tld, round(entropy, 3),
                        path_length, has_query, has_fragment, num_hyphens, num_subdomains,
                        round(digit_ratio, 4), num_params, has_risky_extension, path_depth,
                        num_special_chars, has_port, has_percent_encoding]

            if len(features) != EXPECTED_FEATURE_COUNT:
                logger.error("Feature count mismatch: expected %d, got %d", EXPECTED_FEATURE_COUNT, len(features))
                return [0.0] * EXPECTED_FEATURE_COUNT
            return [float(f) for f in features]
        except Exception:
            logger.exception("Critical error during feature extraction from URL %s...", str(url)[:100])
            return [0.0] * EXPECTED_FEATURE_COUNT

    # TODO: Implement new feature extraction helper methods (if adding advanced features)
    # def _get_domain_age(self, domain):
    #      # Implement using python-whois or external API lookup
    #      return 0 # Dummy return
    # def _check_domain_blacklist(self, domain):
    #      # Implement using blacklist APIs (e.g., Google Safe Browsing)
    #      return 0 # Dummy return
    # ... add other helper methods here ...


    def _detect_brand_impersonation(self, url):
        """
        Detect high-confidence brand impersonation patterns in hostnames.

        This deliberately requires BOTH a known brand in a subdomain and a
        digit-heavy unrelated registrable domain. A brand word or a generic
        TLD by itself is never enough to label a URL as fraudulent.
        """
        known_brands = {
            "allegro": {"allegro.pl"},
            "paypal": {"paypal.com"},
            "amazon": {"amazon.com", "amazon.in", "amazon.co.uk"},
            "google": {"google.com", "google.co.in"},
            "microsoft": {"microsoft.com"},
            "apple": {"apple.com"},
            "facebook": {"facebook.com"},
            "instagram": {"instagram.com"},
            "whatsapp": {"whatsapp.com"},
            "netflix": {"netflix.com"},
            "ebay": {"ebay.com"},
            "paytm": {"paytm.com"},
            "phonepe": {"phonepe.com"},
            "sbi": {"sbi.co.in"},
            "icici": {"icicibank.com"},
            "hdfc": {"hdfcbank.com"},
            "axisbank": {"axisbank.com"},
        }
        try:
            raw = str(url).strip()
            parsed = urllib.parse.urlsplit(raw if "://" in raw else "//" + raw)
            host = (parsed.hostname or "").lower().strip(".")
            if not host:
                return None

            labels = host.split(".")
            # Handle common multi-label public suffixes without adding a dependency.
            two_label_suffixes = {
                "co.uk", "org.uk", "com.au", "net.au", "co.in", "firm.in",
                "com.br", "com.cn", "com.tr", "com.mx", "co.nz", "co.jp",
                "com.sg", "com.hk", "com.tw", "com.ua", "com.pl"
            }
            suffix_size = 2 if len(labels) >= 3 and ".".join(labels[-2:]) in two_label_suffixes else 1
            if len(labels) <= suffix_size:
                return None

            registrable_label = labels[-suffix_size - 1]
            registrable_domain = ".".join(labels[-suffix_size - 1:])
            subdomain_labels = labels[:-suffix_size - 1]

            if not subdomain_labels:
                return None

            digit_count = sum(ch.isdigit() for ch in registrable_label)
            digit_ratio = digit_count / max(len(registrable_label), 1)
            digit_heavy_unrelated_domain = digit_count >= 3 and digit_ratio >= 0.25
            if not digit_heavy_unrelated_domain:
                return None

            for brand, official_domains in known_brands.items():
                brand_in_subdomain = any(
                    label == brand or label.startswith(brand + "-") or label.endswith("-" + brand)
                    for label in subdomain_labels
                )
                official_host = any(
                    host == official or host.endswith("." + official)
                    for official in official_domains
                )
                if brand_in_subdomain and not official_host:
                    return {
                        "brand": brand,
                        "host": host,
                        "registrable_domain": registrable_domain,
                    }
            return None
        except Exception:
            logger.exception("Brand impersonation check failed for URL %s", str(url)[:100])
            return None

    def load_real_data(self, file_path):
        """
        Loads labeled real-world URL data from a specified file.
        TODO: Implement actual loading and initial preprocessing based on your dataset format.
        This function needs to read the file at file_path and return two lists: urls and labels.
        Args:
            file_path (str): Path to the dataset file (e.g., CSV, JSON).
        Returns:
            tuple: (list of URLs, list of integer labels), or ([], []) on error.
        """
        logger.info(f"Attempting to load real-world data from '{file_path}'...")
        urls = []
        labels = []
        try:
            # --- TODO: YOUR IMPLEMENTATION GOES HERE ---
            # This is where you write the code to read your specific dataset file.
            # Example for a CSV file with columns 'url' and 'label' (0 or 1):
            if not os.path.exists(file_path):
                logger.error(f"Data file not found at '{file_path}'.")
                return [], [] # Return empty lists if file doesn't exist

            # Example using pandas to read CSV:
            # Ensure you have pandas installed (`uv pip install pandas`)
            try:
                # Use low_memory=False for potentially large CSVs
                df = pd.read_csv(file_path, low_memory=False)
            except Exception as e:
                logger.error(f"Error reading data file '{file_path}': {e}")
                return [], []

            # Ensure necessary columns ('url' and 'label') exist in the DataFrame
            if 'url' not in df.columns or 'label' not in df.columns:
                logger.error(f"Data file '{file_path}' must contain 'url' and 'label' columns.")
                return [], []

            # Extract the 'url' and 'label' columns as lists
            # Use .dropna() to handle potential missing values in these columns
            df_cleaned = df[['url', 'label']].dropna()
            urls = df_cleaned['url'].tolist()
            labels = df_cleaned['label'].tolist()

            # Ensure labels are integers (0 or 1). Convert potential floats (e.g., from CSV)
            try:
                 labels = [int(float(label)) for label in labels] # Handle cases like 1.0 from CSV
                 # Basic validation: ensure labels are 0 or 1
                 if not all(label in [0, 1] for label in labels):
                      logger.error(f"Data file '{file_path}' contains invalid label values (must be 0 or 1).")
                      return [], []
            except ValueError:
                 logger.error(f"Data file '{file_path}' contains non-integer label values.")
                 return [], []


            # --- END YOUR IMPLEMENTATION ---


            if not urls or len(urls) != len(labels) or len(urls) < 2: # Need at least 2 samples for train/test split
                 logger.error(f"Loaded insufficient or mismatched data from '{file_path}'. Found {len(urls)} URLs and {len(labels)} labels.")
                 return [], []


            logger.info(f"Successfully loaded {len(urls)} samples from '{file_path}'. ({labels.count(1)} fraudulent, {labels.count(0)} safe).")
            return urls, labels

        except Exception as e:
            logger.exception(f"Unexpected error loading real-world data from '{file_path}'.")
            return [], [] # Return empty on unexpected error


    def generate_synthetic_data(self, n_samples=10000):
        """
        Generates synthetic URL strings and corresponding fraud/safe labels (0 or 1) for training.
        This is a placeholder for using real-world datasets.
        Args:
            n_samples (int): The number of synthetic URL samples to generate.
        Returns:
            tuple: (list of generated urls, list of corresponding integer labels), or ([], []) on error.
        """
        logger.info(f"Generating {n_samples} synthetic training data samples...")
        urls = []
        labels = []
        try:
            base_domains_safe = ['https://www.google.com', 'https://www.microsoft.com', 'https://secure-bank.org', 'https://myonlinestore.net', 'https://docs.example.com', 'https://github.com', 'https://stackoverflow.com']
            base_domains_fraud = ['http://temp-offer.xyz', 'http://free-money.top', 'https://login-verify.club', 'http://suspicious-site.bid', 'https://update-your-info.online', 'http://phishing.gq', 'https://myaccount.ga']
            suspicious_keywords = ['win', 'free', 'click', 'promo', 'temp', 'update', 'verify', 'login', 'account', 'giftcard', 'alert', 'security', 'payment', 'download', 'bonus']
            common_paths = ['/', '/index.html', '/home', '/about', '/products', '/contact', '/blog/article', '/docs/manual']
            suspicious_paths = ['/admin/', '/.env', '/backup/', '/password.txt', '/cgi-bin/', '/temp/', '/install.php', '/data/', '/files/']

            for _ in range(n_samples):
                is_fraud = np.random.random() < 0.4

                if is_fraud:
                    domain_base = np.random.choice(base_domains_fraud)
                    domain = domain_base.split('//')[-1]

                    keyword_part = np.random.choice(suspicious_keywords) if np.random.random() < 0.7 else ''
                    subdomain_part = f"{keyword_part}-{self._generate_random_string(4)}." if np.random.random() < 0.3 and keyword_part else ''

                    protocol = np.random.choice(['http://', 'https://'])
                    ip_address_part = f"@{self._generate_random_ip()}" if np.random.random() < 0.1 else ''
                    use_ip_as_host = np.random.random() < 0.15

                    host = self._generate_random_ip() if use_ip_as_host else (subdomain_part + domain)
                    url_prefix = f"{protocol}{host}{ip_address_part}"

                    path_segment = np.random.choice(suspicious_paths + [self._generate_random_path(min_len=5, max_len=30)]) if np.random.random() < 0.6 else ''
                    path_prefix = '//' if np.random.random() < 0.15 and path_segment else '/'
                    path = f"{path_prefix}{path_segment}" if path_segment else ''

                    query_params = f"?{self._generate_random_string(np.random.randint(3, 10))}={self._generate_random_string(np.random.randint(5, 15))}" if np.random.random() < 0.5 else ''
                    fragment = f"#{self._generate_random_string(np.random.randint(3, 8))}" if np.random.random() < 0.2 else ''

                    url = f"{url_prefix}{path}{query_params}{fragment}"
                    label = 1

                else:
                    domain_base = np.random.choice(base_domains_safe)
                    domain = domain_base.split('//')[-1]
                    protocol = 'https://'
                    host = domain
                    url_prefix = f"{protocol}{host}"

                    path_segment = np.random.choice(common_paths + [self._generate_random_path(min_len=3, max_len=20)]) if np.random.random() < 0.8 else '/'
                    path_prefix = '/'
                    path = f"{path_prefix}{path_segment}"

                    query_params = f"?id={np.random.randint(100, 9999)}" if np.random.random() < 0.2 else ''
                    fragment = f"#section-{np.random.randint(1, 10)}" if np.random.random() < 0.1 else ''

                    url = f"{url_prefix}{path}{query_params}{fragment}"
                    label = 0

                urls.append(url)
                labels.append(label)

        except Exception as e:
            logger.exception(f"Error generating synthetic data: {e}")
            return [], []

        logger.info(f"Generated {len(urls)} synthetic samples ({labels.count(1)} fraudulent, {labels.count(0)} safe).")
        return urls, labels

    def _generate_random_path(self, min_len=5, max_len=20):
        """Generates a random string suitable for a URL path segment."""
        characters = 'abcdefghijklmnopqrstuvwxyz0123456789-'
        return ''.join(np.random.choice(list(characters))
                         for _ in range(np.random.randint(min_len, max_len + 1)))

    def _generate_random_string(self, length):
         """Generates a random alphanumeric string of specified length."""
         characters = 'abcdefghijklmnopqrstuvwxyz0123456789'
         return ''.join(np.random.choice(list(characters)) for _ in range(length))

    def _generate_random_ip(self):
        """Generates a random fake IPv4 address string."""
        return f"{np.random.randint(1, 255)}.{np.random.randint(0, 255)}.{np.random.randint(0, 255)}.{np.random.randint(1, 254)}"


    def save_model(self):
        """Saves the trained link model and scaler to disk using joblib."""
        if not self.link_model or not self.link_scaler:
            logger.warning("Cannot save model or scaler: One or both objects are not trained/available.")
            return False

        try:
            joblib.dump(self.link_model, MODEL_FILE)
            joblib.dump(self.link_scaler, SCALER_FILE)
            logger.info(f"Model and scaler saved successfully to '{MODEL_DIR}'.")
            return True
        except Exception as e:
            logger.error(f"Error saving model or scaler to '{MODEL_DIR}': {e}", exc_info=True)
            return False


    def load_model(self):
        """Loads the trained link model and scaler from disk using joblib."""
        if not os.path.exists(MODEL_FILE) or not os.path.exists(SCALER_FILE):
            logger.info(f"Model file ('{os.path.basename(MODEL_FILE)}') or scaler file ('{os.path.basename(SCALER_FILE)}') not found at '{MODEL_DIR}'. Loading skipped.")
            return False

        try:
            self.link_model = joblib.load(MODEL_FILE)
            self.link_scaler = joblib.load(SCALER_FILE)
            logger.info(f"Model and scaler loaded successfully from '{MODEL_DIR}'.")

            if self.link_model is None or self.link_scaler is None or not hasattr(self.link_model, 'predict') or not hasattr(self.link_scaler, 'transform'):
                 logger.error("Loading failed: Loaded objects are None or missing expected attributes (predict/transform).")
                 self.link_model = None
                 self.link_scaler = None
                 return False

            # --- CHECK: Verify the number of features the loaded scaler expects ---
            if hasattr(self.link_scaler, 'n_features_in_') and self.link_scaler.n_features_in_ != EXPECTED_FEATURE_COUNT:
                 # This is the check that triggered the error you saw.
                 logger.error(f"Loaded scaler expects {self.link_scaler.n_features_in_} features, but current feature extraction code expects {EXPECTED_FEATURE_COUNT}. This might cause errors. Consider retraining or checking code/model version.")
                 # Optionally, you could decide to return False here to prevent using an incompatible model:
                 # self.link_model = None
                 # self.link_scaler = None
                 # return False
                 # Keeping it as True for now allows the analysis function to return an 'Error' result, which is also handled.

            logger.debug(f"Loaded model type: {type(self.link_model)}, Scaler type: {type(self.link_scaler)}")
            return True

        except Exception as e:
            logger.error(f"Error loading model or scaler from '{MODEL_DIR}': {e}", exc_info=True)
            self.link_model = None
            self.link_scaler = None
            return False


    def train_model(self, n_samples=10000, data_path=None):
        """
        Trains the fraud detection model.
        Can use synthetic data (default) or load from a file if data_path is provided.
        Args:
            n_samples (int): Number of synthetic samples if data_path is None.
            data_path (str, optional): Path to a real-world dataset file. If provided, n_samples is ignored.
                                       The file format must be handled by the load_real_data method.
        Returns:
            bool: True if training completed successfully, False if training failed.
        """
        logger.info("Starting model training process...")
        try:
            urls = []
            labels = []
            if data_path:
                 # Load data from file if path is provided
                 urls, labels = self.load_real_data(data_path)
            else:
                 # Otherwise, generate synthetic data
                 urls, labels = self.generate_synthetic_data(n_samples)


            if not urls or len(urls) != len(labels) or len(urls) < 2: # Need at least 2 samples for split
                logger.error("Training data (real or synthetic) generation failed or returned insufficient data.")
                self.link_model = None
                self.link_scaler = None
                return False

            logger.info("Extracting features for the training dataset...")
            # Use the _extract_link_features method for consistency. It handles its own errors and returns zeros on critical failure.
            # List comprehension to extract features for each URL.
            extracted_features_list = [self._extract_link_features(url) for url in urls]

            # Filter out any rows that might have resulted in an incorrect number of features due to errors
            # (Although _extract_link_features is designed to return correct size, this adds robustness)
            valid_features_labels = [(f, labels[i]) for i, f in enumerate(extracted_features_list) if len(f) == EXPECTED_FEATURE_COUNT]

            if not valid_features_labels:
                 logger.error("Feature extraction failed for all samples or resulted in incorrect feature counts.")
                 self.link_model = None
                 self.link_scaler = None
                 return False

            # Separate features and labels for the valid samples
            X = np.array([item[0] for item in valid_features_labels])
            y = np.array([item[1] for item in valid_features_labels])

            # Check if the feature matrix has the expected number of columns/features
            if X.shape[1] != EXPECTED_FEATURE_COUNT:
                  # This check should ideally not be triggered if _extract_link_features returns correct size
                  logger.error(f"Internal Error: Feature matrix shape mismatch after filtering extracted features. Expected {EXPECTED_FEATURE_COUNT} columns, but got {X.shape[1]}.")
                  self.link_model = None
                  self.link_scaler = None
                  return False

            if not np.isfinite(X).all():
                 logger.error("Training feature data contains non-finite values (NaN, Inf). Cannot train model. Investigate feature extraction.")
                 self.link_model = None
                 self.link_scaler = None
                 return False

            logger.info(f"Training data shape after extraction and filtering: X={X.shape}, y={y.shape}")

            # Check if there are samples for both classes for stratification
            if len(np.unique(y)) < 2:
                 logger.warning("Training data contains only one class. Cannot perform stratified split. Proceeding with simple split.")
                 # Fallback to simple split if only one class is present
                 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            else:
                 # Perform stratified split to maintain class distribution
                 X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


            logger.info("Initializing and fitting StandardScaler on training data...")
            self.link_scaler = StandardScaler()
            X_train_scaled = self.link_scaler.fit_transform(X_train)
            X_test_scaled = self.link_scaler.transform(X_test)

            # Double check scaler features count after fitting (should match EXPECTED_FEATURE_COUNT)
            if hasattr(self.link_scaler, 'n_features_in_') and self.link_scaler.n_features_in_ != EXPECTED_FEATURE_COUNT:
                 logger.error(f"Scaler fitted with {self.link_scaler.n_features_in_} features, but expected {EXPECTED_FEATURE_COUNT}. Fatal error.")
                 self.link_model = None
                 self.link_scaler = None
                 return False


            logger.info("Initializing and training RandomForestClassifier model...")
            self.link_model = RandomForestClassifier(
                 n_estimators=200,
                 random_state=42,
                 class_weight='balanced',
                 max_depth=25,
                 min_samples_leaf=5,
                 min_samples_split=10,
                 n_jobs=-1
             )
            self.link_model.fit(X_train_scaled, y_train)

            logger.info("Model Training Complete.")

            logger.info("Evaluating model performance on the test set...")
            if X_test_scaled.size > 0:
                # Ensure test set has features (shape[1] > 0) before predicting
                if X_test_scaled.shape[1] > 0:
                     y_pred = self.link_model.predict(X_test_scaled)

                     accuracy = accuracy_score(y_test, y_pred)
                     precision = precision_score(y_test, y_pred, zero_division=0)
                     recall = recall_score(y_test, y_pred, zero_division=0)
                     f1 = f1_score(y_test, y_pred, zero_division=0)


                     logger.info("\nFraud Detection Metrics (on test set):")
                     logger.info(f"Accuracy: {accuracy:.4f}")
                     logger.info(f"Precision (Fraudulent): {precision:.4f}")
                     logger.info(f"Recall (Fraudulent): {recall:.4f}")
                     logger.info(f"F1-Score (Fraudulent): {f1:.4f}")

                     # Add classification report and confusion matrix only if test set is not empty and contains both classes
                     if len(np.unique(y_test)) > 1:
                          logger.info("\nClassification Report (on test set):\n" + classification_report(y_test, y_pred, zero_division=0))
                          logger.info("\nConfusion Matrix (on test set):\n" + str(confusion_matrix(y_test, y_pred)))
                     else:
                          logger.warning("Test set contains only one class. Cannot generate full classification report or confusion matrix.")

                else:
                     logger.warning("Test set is empty after scaling. Skipping model evaluation metrics.")

            else:
                logger.warning("Test set is empty (likely due to small data size or feature extraction issues). Skipping model evaluation metrics.")

            return True

        except Exception as e:
            logger.exception(f"Critical Error during model training: {e}")
            self.link_model = None
            self.link_scaler = None
            return False


    def analyze_url(self, url):
        """Analyzes a single URL string using the trained ML model."""
        try:
            if not self.link_model or not self.link_scaler:
                logger.error("Analysis failed: Model or scaler is not loaded/trained. Cannot proceed with analysis.")
                return {
                     'url': url,
                     'is_fraud': False,
                     'confidence': 0,
                     'risk_level': 'Error',
                     'risk_factors': ["Analysis model is not trained or loaded. Please ensure the backend started correctly."]
                 }

            # Extract features. _extract_link_features handles its own errors and logging.
            features = np.array([self._extract_link_features(url)])

            # --- CHECK: Verify the number of extracted features matches the scaler's expectation ---
            # This is the check that failed previously. With the code modified to have 18 features,
            # and after retraining, the loaded scaler will also expect 18 features, so this check should pass.
            if features.shape[1] != self.link_scaler.n_features_in_:
                logger.error(f"Analysis failed: Feature count mismatch for URL '{url[:100]}...'. Scaler expects {self.link_scaler.n_features_in_} features, but extraction returned {features.shape[1]}. Check code/model-data sync.")
                return {
                     'url': url, 'is_fraud': False, 'confidence': 0, 'risk_level': 'Error',
                     'risk_factors': [f"Analysis failed: Feature extraction issue detected ({features.shape[1]} features extracted, scaler expects {self.link_scaler.n_features_in_}). Please check backend logs and ensure the model is trained with the current code."]
                  }

            # Check for non-finite values before scaling
            if not np.isfinite(features).all():
                 logger.error(f"Analysis failed: Extracted features for URL '{url[:100]}...' contain non-finite values (NaN, Inf). Features: {features}")
                 return {
                      'url': url, 'is_fraud': False, 'confidence': 0, 'risk_level': 'Error',
                      'risk_factors': ["Analysis failed: Feature extraction resulted in invalid numerical values. Please check backend logs."]
                   }


            features_scaled = self.link_scaler.transform(features)

            prediction = self.link_model.predict(features_scaled)[0]
            prediction_int = int(prediction)

            probabilities = self.link_model.predict_proba(features_scaled)[0]
            confidence = float(probabilities[prediction_int]) * 100
            model_prediction = int(prediction_int)
            model_confidence = round(confidence, 2)
            classes = list(getattr(self.link_model, "classes_", [0, 1]))
            fraud_class_index = classes.index(1) if 1 in classes else None
            fraud_probability = (
                float(probabilities[fraud_class_index]) * 100
                if fraud_class_index is not None else 0.0
            )

            is_fraud_flag = bool(prediction_int)
            detection_method = "machine_learning"

            risk_level = 'Unknown'
            if is_fraud_flag:
                 if confidence >= 90:
                     risk_level = 'Critical'
                 elif confidence >= 75:
                     risk_level = 'High'
                 else:
                      risk_level = 'Medium'

            else: # Not Fraudulent
                 if confidence >= 95:
                     risk_level = 'Safe'
                 elif confidence >= 80:
                     risk_level = 'Low'
                 else:
                      risk_level = 'Medium' # Can be Medium if confidence is between 50-80% for 'Not Fraudulent'


            # --- Risk Factors Heuristic Logic ---
            # Extract features again as a dictionary for easier access by name
            risk_factors = []
            # Ensure features were extracted correctly before accessing by name
            if features.shape[0] > 0 and features.shape[1] == EXPECTED_FEATURE_COUNT:
                extracted_features_dict = dict(zip(feature_names, features[0]))

                if extracted_features_dict.get("length", 0) > 100:
                    risk_factors.append("Unusually long URL (> 100 characters)")
                if extracted_features_dict.get("has_ip"):
                    risk_factors.append("URL contains IP address instead of a readable domain name")
                if extracted_features_dict.get("keyword_count", 0) > 0:
                    risk_factors.append(f"Contains suspicious keywords ({int(extracted_features_dict['keyword_count'])} found)")
                if extracted_features_dict.get("num_slashes", 0) > 7:
                    risk_factors.append("Excessive slashes in the URL path (> 7)")
                if extracted_features_dict.get("has_suspicious_tld"):
                    risk_factors.append("Uses a suspicious domain extension (TLD)")
                if extracted_features_dict.get("num_digits", 0) > 10:
                    risk_factors.append(f"Contains many digits in the URL ({int(extracted_features_dict['num_digits'])})")
                if extracted_features_dict.get("has_at_symbol"):
                     risk_factors.append("Contains '@' symbol (can be used for deception)")

                domain_len = extracted_features_dict.get("domain_length", 0)
                entropy_val = extracted_features_dict.get("entropy", 0)
                if domain_len > 20 and entropy_val < 3.5: # Example thresholds
                      risk_factors.append(f"Low domain entropy ({entropy_val:.2f}) for its length ({domain_len})")

                if extracted_features_dict.get("path_length", 0) > 60:
                     risk_factors.append(f"Long path segment ({int(extracted_features_dict['path_length'])} characters)")

                if extracted_features_dict.get("has_query", 0):
                    risk_factors.append("URL includes a query string")

                if extracted_features_dict.get("has_risky_extension"):
                    risk_factors.append("URL points to a risky file/script extension")
                if extracted_features_dict.get("num_hyphens", 0) > 4:
                    risk_factors.append(f"Many hyphens in URL ({int(extracted_features_dict['num_hyphens'])})")
                if extracted_features_dict.get("num_subdomains", 0) > 3:
                    risk_factors.append("Unusually many subdomains")


            # A narrowly-scoped rule catches brand impersonation that lexical ML features
            # can miss (for example, a known brand placed in front of a digit-heavy
            # unrelated registrable domain). Generic TLDs such as .shop are not
            # treated as fraudulent on their own.
            brand_match = self._detect_brand_impersonation(url)
            if brand_match:
                brand = brand_match["brand"]
                risk_factors.append(
                    f"Possible {brand} brand impersonation pattern: brand appears in a subdomain "
                    f"of unrelated domain {brand_match['registrable_domain']}; verify domain ownership "
                    f"and live reputation before treating it as fraudulent"
                )
                # This is an advisory signal, not proof of fraud. In particular,
                # a parked or benign page can share the same URL shape.
                if risk_level in {"Safe", "Low", "Unknown"}:
                    risk_level = "Medium"
                detection_method = "machine_learning+brand_pattern_review"

            # Add a final factor indicating the model's decision if it aligns with fraud
            # This clarifies *why* the risk level might be High/Critical even if few heuristics fire.
            if is_fraud_flag and not any("Flagged as fraudulent by the model" in factor for factor in risk_factors):
                 risk_factors.append("Flagged as fraudulent by the machine learning model based on learned patterns")
            # If the model *predicted* non-fraud but some heuristics fired, you might add a factor like:
            # elif not is_fraud_flag and risk_factors and confidence < 90:
            #      risk_factors.append("Heuristic factors identified despite model predicting non-fraudulent")


            return {
                'url': url,
                'is_fraud': is_fraud_flag,
                'confidence': round(confidence, 2),
                'model_confidence': model_confidence,
                'fraud_probability': round(fraud_probability, 2),
                'model_prediction': model_prediction,
                'detection_method': detection_method,
                'risk_level': risk_level,
                # Use the original URL as item_data for history saving if it's not too long, otherwise use a snippet + type
                # The backend's save_analysis_result determines the item_data string saved.
                # The 'url' key in the result dict is primarily for the frontend to display what was analyzed.
                'risk_factors': risk_factors if risk_factors else ["No specific heuristic risk factors identified"]
            }
        except Exception as e:
            logger.exception(f"Critical Error during analyze_url for URL '{url[:100]}...'.")
            return {
                'url': url, # Return the original URL even on error
                'is_fraud': False,
                'confidence': 0,
                'risk_level': 'Error',
                'risk_factors': [f"An unexpected internal error occurred during analysis: {str(e)}"]
            }


    # TODO: Implement QR code specific feature extraction if needed, beyond decoding URL.
    # This typically requires image processing libraries like OpenCV.
    # def _extract_qr_features(self, image):
    #     """Placeholder: Extracts features from a QR code image itself."""
    #     pass

    # TODO: Implement a dedicated QR code analysis method if QR-specific features/model are used.
    # def analyze_qr_code(self, image):
    #     """Placeholder: Analyzes a QR code image using QR-specific features and model."""
    #     pass


# Example Usage Block - This runs only when this script is executed directly.
if __name__ == "__main__":
    print("\n--- Running Notebook/fraud_detection_model_.py for testing ---")

    # Configure logging for this standalone script run.
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    # Re-get the logger instance after basicConfig, ensures it uses the new configuration.
    logger = logging.getLogger(__name__)
    logger.info("Logging configured for standalone model testing.")

    detector = HybridFraudDetector()

    model_ready = False
    logger.info(f"Attempting to load the fraud detection model and scaler from '{MODEL_DIR}'.")
    # The load_model function will now check against the new EXPECTED_FEATURE_COUNT (18).
    # If the *existing* files were trained with 16 features, load_model will log an ERROR
    # but still return True (as implemented), or False if you change the load_model logic.
    # If load_model returns True, the code proceeds to analyze, but the feature count mismatch
    # will be detected *within* the analyze_url method.
    if detector.load_model():
        logger.info("Successfully loaded existing model and scaler (may still have feature count mismatch if trained with older code).")
        model_ready = True

    # Regardless of whether loading was successful (due to the mismatch), we should
    # attempt to *retrain* with the *current* code if model_ready is False.
    # Alternatively, always force retraining here for a clean test run:
    # if True: # Uncomment this line to force retraining every time the script is run directly
    if not model_ready:
        logger.warning("Existing model or scaler not found or loading failed. Proceeding to model training with CURRENT CODE.")
        # --- Configure training data source for app startup ---
        # Define the path to your real-world training data file (e.g., a CSV).
        # You MUST REPLACE 'sample_urls.csv' with the actual name/path of your file.
        # Place the file in the same directory as this script (Notebook) for this example path to work.
        real_data_file_path = os.path.join(os.path.dirname(__file__), 'sample_urls.csv')

        if os.path.exists(real_data_file_path):
             logger.info(f"Found real-world data file at '{real_data_file_path}'. Training using real data.")
             # Call train_model, passing the file path. train_model will call load_real_data.
             # train_model will now use the updated _extract_link_features (18 features).
             if detector.train_model(data_path=real_data_file_path):
                 logger.info("Model training with real data completed successfully.")
                 logger.info(f"Attempting to save the newly trained model and scaler to '{MODEL_DIR}'.")
                 if detector.save_model():
                      logger.info("Trained model and scaler saved successfully.")
                      model_ready = True
                 else:
                      logger.error("Model training successful, but failed to save the trained model! Analysis may still work for this session.")
                      model_ready = True # Model is in memory
             else:
                 logger.critical("Model training with real data failed. Cannot perform analysis tests.")
                 model_ready = False
        else:
             # If no real data file found at the specified path, fall back to synthetic data training.
             logger.warning(f"Real-world data file not found at '{real_data_file_path}'. Falling back to synthetic data training.")
             synthetic_samples_for_training = 10000
             logger.info(f"Starting synthetic data training with {synthetic_samples_for_training} samples.")
             # train_model will generate synthetic data and use the updated _extract_link_features (18 features).
             if detector.train_model(n_samples=synthetic_samples_for_training): # Train with synthetic data
                 logger.info("Synthetic data training completed successfully.")
                 logger.info(f"Attempting to save the newly trained model and scaler to '{MODEL_DIR}'.")
                 if detector.save_model():
                      logger.info("Trained model and scaler saved successfully.")
                      model_ready = True
                 else:
                      logger.error("Model training successful, but failed to save the trained model! Analysis may still work for this session.")
                      model_ready = True
             else:
                 logger.critical("Synthetic data training failed. Cannot perform analysis tests.")
                 model_ready = False
        # --- End Modified Training Logic ---

    if model_ready:
        logger.info("\n--- Running Analysis Examples ---")
        # Define a list of test URLs.
        # Include some synthetic fraudulent examples and real legitimate examples.
        # These are used here just to demonstrate the analyze_url function output.
        test_urls = [
            "https://www.legitimate-bank.com/login/access?id=user123", # Safe synthetic
            "http://malicious-site.win/free-money.php?giveaway=now#promo", # Fraudulent synthetic
            "https://suspicious.click/promo-offer/.env", # Fraudulent synthetic
            "http://192.168.1.1//admin-login.html", # Fraudulent synthetic (IP address)
            "https://www.google.com/", # Real legitimate
            "https://www.youtube.com/", # Real legitimate
            "https://github.com/", # Real legitimate
            "https://www.paypal.com/", # Real legitimate (common phishing target)
            "https://pay.google.com/", # Real legitimate (example from user)
            "https://www.phonepe.com/", # Real legitimate (example from user)
             "http://fake-bank-login.xyz", # Fraudulent synthetic
             # Test with a very new domain (if whois works)
             "http://test-domain-newly-registered.info", # Replace with a domain you know is new/old for testing
             "http://veryoldlegitimatedomain.com" # Replace with a known old domain for testing
        ]

        # Iterate through the test URLs and analyze each one.
        for url in test_urls:
            logger.info("-" * 50) # Separator in logs
            logger.info(f"Analyzing URL: {url}") # Log the URL being analyzed

            # Call the analyze_url method. It returns a dictionary result or an error dict.
            result = detector.analyze_url(url)

            # Print analysis result details to the console for testing.
            if isinstance(result, dict):
                is_fraud = result.get('is_fraud', False)
                risk_level = result.get('risk_level', 'Unknown')
                confidence = result.get('confidence', 0)
                risk_factors = result.get('risk_factors', [])
                # Also print extracted features for debugging
                # features_extracted = detector._extract_link_features(url)
                # logger.debug(f"Extracted features: {dict(zip(feature_names, features_extracted))}") # Debug extracted features

                print(f"URL: {url}")
                print(f"Status: {'Fraudulent' if is_fraud else 'Not Fraudulent'}")
                print(f"Risk Level: {risk_level}")
                print(f"Confidence: {confidence:.2f}%")
                print(f"Risk Factors: {', '.join(risk_factors)}") # Join factors for single line

            else:
                 logger.error(f"analyze_url function returned unexpected result type for {url[:100]}...: {type(result)}")

        logger.info("-" * 50)
        logger.info("--- Analysis Examples Complete ---")

    else:
         # If the model was not ready (loading or training failed), skip analysis examples.
         logger.error("Model was not ready. Analysis examples skipped.")

    print("\n--- Notebook/fraud_detection_model_.py Testing Complete ---")