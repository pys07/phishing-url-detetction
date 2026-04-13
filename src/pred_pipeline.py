import argparse
import logging
import os
from pathlib import Path

import joblib
import pandas as pd
import requests
import tldextract
from scipy.sparse import csr_matrix, hstack
from tqdm import tqdm

# ----------------------------
# Load trained objects
# ----------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "models"

model = joblib.load(MODEL_DIR / "lgbm_char_ngram_model.pkl")
tfidf = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
scaler = joblib.load(MODEL_DIR / "structured_scaler.pkl")

PHISHING_CLASS = 1
PHISHING_INDEX = list(model.classes_).index(PHISHING_CLASS)

logger = logging.getLogger("pred_pipeline")

# ----------------------------
# Structured features
# ----------------------------
structured_features = [
    "url_length",
    "dot_count",
    "hyphen_count",
    "numeric_count",
    "special_char_count",
    "is_unusual_tld",
    "nsfw_flag"
]


def extract_registered_domain(url):
    ext = tldextract.extract(str(url).lower().strip())
    if ext.domain and ext.suffix:
        return f"{ext.domain}.{ext.suffix}"
    return ""


class VirusTotalClient:
    def __init__(self, api_key, timeout=20):
        self.api_key = api_key
        self.timeout = timeout
        self.base_url = "https://www.virustotal.com/api/v3/domains"
        self.session = requests.Session()
        self.session.headers.update({"x-apikey": api_key})
        self.api_warning_printed = False

    def get_domain_report(self, domain):
        if not domain:
            return None

        url = f"{self.base_url}/{domain}"
        try:
            response = self.session.get(url, timeout=self.timeout)
            if response.status_code == 200:
                return response.json()

            # Prevent noisy logs when VT is unavailable or quota is exceeded.
            if not self.api_warning_printed:
                logger.warning("VirusTotal lookup warning (%s): %s", response.status_code, response.text[:200])
                self.api_warning_printed = True
            return None
        except requests.RequestException as exc:
            if not self.api_warning_printed:
                logger.warning("VirusTotal request failed: %s", exc)
                self.api_warning_printed = True
            return None


def parse_vt_typosquat_signal(report):
    if not report or "data" not in report:
        return {
            "vt_typosquat_flag": 0,
            "vt_typosquat_reason": "",
            "vt_reputation": None,
            "vt_malicious_votes": None,
        }

    attributes = report.get("data", {}).get("attributes", {})
    tags = [str(t).lower() for t in attributes.get("tags", [])]

    categories = attributes.get("categories", {})
    category_values = [str(v).lower() for v in categories.values()] if isinstance(categories, dict) else []

    threat = attributes.get("popular_threat_classification", {})
    suggested_label = str(threat.get("suggested_threat_label", "")).lower()

    typosquat_keywords = ["typosquat", "typosquatting", "lookalike", "homograph", "impersonat", "brand"]

    combined = " | ".join(tags + category_values + [suggested_label])
    reason = ""
    for keyword in typosquat_keywords:
        if keyword in combined:
            reason = f"matched VT keyword: {keyword}"
            break

    stats = attributes.get("last_analysis_stats", {})
    return {
        "vt_typosquat_flag": int(bool(reason)),
        "vt_typosquat_reason": reason,
        "vt_reputation": attributes.get("reputation"),
        "vt_malicious_votes": stats.get("malicious"),
    }


def get_vt_typosquat_features(urls, vt_client):
    domains = {extract_registered_domain(url) for url in urls}
    domains.discard("")

    domain_features = {}
    for domain in domains:
        report = vt_client.get_domain_report(domain)
        domain_features[domain] = parse_vt_typosquat_signal(report)

    rows = []
    for url in urls:
        domain = extract_registered_domain(url)
        vt_row = domain_features.get(
            domain,
            {
                "vt_typosquat_flag": 0,
                "vt_typosquat_reason": "",
                "vt_reputation": None,
                "vt_malicious_votes": None,
            },
        )
        rows.append(vt_row)

    return pd.DataFrame(rows)


# ----------------------------
# Feature extraction
# ----------------------------
def extract_structured_features(urls):
    data = []
    nsfw_keywords = ['porn','sex','xxx','adult']

    for url in urls:
        url = str(url).lower().strip()

        url_length = len(url)
        dot_count = url.count('.')
        hyphen_count = url.count('-')
        numeric_count = sum(c.isdigit() for c in url)
        special_char_count = sum(
            not c.isalnum() and c not in ['.', '-'] for c in url
        )

        tld = tldextract.extract(url).suffix
        is_unusual_tld = int(tld not in ['com','org','net','edu','gov','in','co'])

        nsfw_flag = int(any(word in url for word in nsfw_keywords))

        data.append([
            url_length,
            dot_count,
            hyphen_count,
            numeric_count,
            special_char_count,
            is_unusual_tld,
            nsfw_flag
        ])

    return pd.DataFrame(data, columns=structured_features)



# ----------------------------
# Predict chunk
# ----------------------------
def predict_chunk(url_chunk, threshold=0.95, vt_client=None):
    X_struct = extract_structured_features(url_chunk)
    X_struct_scaled = scaler.transform(X_struct)
    X_text_tfidf = tfidf.transform(url_chunk)
    X_combined = hstack([csr_matrix(X_struct_scaled), X_text_tfidf])
    
    y_prob = model.predict_proba(X_combined)[:, PHISHING_INDEX]
    y_pred = (y_prob >= threshold).astype(int)
    
    flag_rate = y_pred.mean()
    logger.info("Chunk flag rate: %.4f", flag_rate)
    
    results = pd.DataFrame({
        "url": url_chunk,
        "phishing_prob": y_prob,
        "predicted_label": y_pred
    })
    if vt_client is not None:
        vt_features = get_vt_typosquat_features(url_chunk, vt_client)
        results = pd.concat([results.reset_index(drop=True), vt_features], axis=1)

    return results
    

# ----------------------------
# Batch CSV prediction (chunked)
# ----------------------------
def predict_from_csv(
    input_csv,
    output_csv,
    url_column='url',
    chunk_size=5000,
    threshold=0.95,
    enable_vt_typosquat=False,
    vt_api_key=None,
):
    input_path = Path(input_csv)
    output_path = Path(output_csv)

    if not input_path.exists():
        logger.error("File not found: %s", input_csv)
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    vt_client = None
    if enable_vt_typosquat:
        effective_api_key = vt_api_key or os.getenv("VIRUSTOTAL_API_KEY")
        if effective_api_key:
            vt_client = VirusTotalClient(effective_api_key)
            logger.info("VirusTotal typosquatting check enabled.")
        else:
            logger.warning("VirusTotal typosquatting check disabled: missing VIRUSTOTAL_API_KEY.")

    first_chunk = True
    for chunk in tqdm(pd.read_csv(input_path, chunksize=chunk_size), desc="Processing chunks"):
        if url_column not in chunk.columns:
            logger.error("Column '%s' not found in CSV", url_column)
            return
    
        urls = chunk[url_column].tolist()
        results_chunk = predict_chunk(urls, threshold, vt_client=vt_client)
    
        # Append to CSV
        if first_chunk:
            results_chunk.to_csv(output_path, index=False, mode='w')
            first_chunk = False
        else:
            results_chunk.to_csv(output_path, index=False, header=False, mode='a')

        logger.info("Processed %s URLs", len(urls))

    logger.info("All predictions saved to: %s", output_path)


def parse_args():
    default_enable_vt = os.getenv("ENABLE_VT_TYPOSQUAT", "0") == "1"

    parser = argparse.ArgumentParser(description="Run phishing URL prediction pipeline.")
    parser.add_argument(
        "--input-csv",
        default=str(ROOT_DIR / "data" / "raw" / "new_urls.csv"),
        help="Path to input CSV containing URLs.",
    )
    parser.add_argument(
        "--output-csv",
        default=str(ROOT_DIR / "data" / "processed" / "new_urls_predictions_ver2.csv"),
        help="Path to output CSV for predictions.",
    )
    parser.add_argument("--url-column", default="url", help="URL column name in input CSV.")
    parser.add_argument("--chunk-size", type=int, default=10000, help="Chunk size for batch prediction.")
    parser.add_argument("--threshold", type=float, default=0.95, help="Probability threshold for label=1.")
    parser.add_argument(
        "--enable-vt-typosquat",
        action="store_true",
        default=default_enable_vt,
        help="Enable VirusTotal domain enrichment for typosquatting signals.",
    )
    parser.add_argument(
        "--vt-api-key",
        default=None,
        help="VirusTotal API key. If omitted, VIRUSTOTAL_API_KEY env var is used.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    predict_from_csv(
        args.input_csv,
        args.output_csv,
        url_column=args.url_column,
        chunk_size=args.chunk_size,
        threshold=args.threshold,
        enable_vt_typosquat=args.enable_vt_typosquat,
        vt_api_key=args.vt_api_key,
    )
    




