# Phishing URL Detection

A machine learning pipeline to detect phishing URLs using **character n-grams**, **structured URL features**, and **LightGBM**. The system predicts whether a URL is malicious and helps reduce false positives with thresholding and trusted domain handling.

---

## Features

* **Structured URL Features**:

  * URL length
  * Dot count
  * Hyphen count
  * Numeric character count
  * Special character count
  * NSFW keywords flag
  * Unusual TLD flag

* **Text Features**:

  * Character n-grams (3–5 characters) extracted using TF-IDF vectorization

* **Model**:

  * LightGBM Classifier trained on a large dataset of phishing and legitimate URLs
  * Threshold-based filtering to adjust false positives

* **Prediction Pipeline**:

  * Handles large datasets in chunks
  * Combines structured features and n-grams
  * Returns probability scores and predicted labels
  * Supports overriding predictions for trusted domains

---

## Getting Started

### **Requirements**

* Python 3.10+
* Pandas
* scikit-learn
* LightGBM
* TQDM
* tldextract
* joblib

Install dependencies using:

```bash
pip install -r requirements.txt
```

---

### **Usage**

#### Train the model

```bash
python lgbm_char_ngram_model.py
```

This will:

* Train the LightGBM model
* Save the model, TF-IDF vectorizer, and scaler in the `models/` folder

---

#### Predict URLs from CSV

```bash
python pred_pipeline.py
```

* Input CSV should have a column `url`
* Output CSV contains:

  * `url`
  * `phishing_prob` (probability of being phishing)
  * `predicted_label` (0 = legitimate, 1 = phishing)

Optional VirusTotal typosquatting enrichment:

```bash
set ENABLE_VT_TYPOSQUAT=1
set VIRUSTOTAL_API_KEY=your_api_key_here
python pred_pipeline.py
```

When enabled, output also includes:

* `vt_typosquat_flag`
* `vt_typosquat_reason`
* `vt_reputation`
* `vt_malicious_votes`

Permanent setup on Windows (PowerShell, one time):

```powershell
[Environment]::SetEnvironmentVariable("ENABLE_VT_TYPOSQUAT", "1", "User")
[Environment]::SetEnvironmentVariable("VIRUSTOTAL_API_KEY", "your_api_key_here", "User")
```

Then reopen terminal or VS Code so new shells can read the variables.

Secrets safety:

* Keep real keys only in environment variables or local `.env` (never commit `.env`)
* Use `.env.example` as a committed template
* Rotate key immediately if it is ever shared in logs/chat/screenshots

---

#### Compare Predictions

```bash
python comparision.py
```

* Compares predicted labels with ground truth
* Outputs:

  * Total URLs compared
  * Correctly predicted
  * Wrongly predicted
  * Accuracy

---

### **Folder Structure**

```
phishing-url-detection/
│
├─ data/
│   ├─ raw/                 # Raw URL datasets
│   └─ processed/           # Processed & labeled datasets
│
│
├─ features/
│   ├─ add_urllength.py
│   ├─ brand_feature.py
│   ├─ dot_feature.py
│   ├─ hyphen_feature.py
│   ├─ misspelling_feature.py
│   ├─ nsfw_feature.py
│   ├─ numeric_feature.py
│   ├─ special_char_feature.py
│   └─ tld_feature.py
│
├─ models/
│   ├─ LR_baseline.py
│   ├─ lgbm_char_ngram_model.pkl
│   ├─ tfidf_vectorizer.pkl
│   └─ scaler.pkl
│
├─ src/              
│   ├─ lgbm_char_ngram_model.py # Training script
│   ├─ HistGradientBoostingClassifier.py
│   ├─ pred_pipeline.py         # Prediction pipeline
│   ├─ comparision.py           # Evaluation script
│   ├─ clean_data.py
│   ├─ deduplication.py
│   ├─ label_data.py
│   ├─ lowercase_data.py
│   └─ merge_urls.py
└─ README.md
```

---

### **Performance**

* Accuracy: ~96–97% on test data
* ROC-AUC Score: ~0.99
* False positives reduced by thresholding

---

### **Future Improvements**

* Include domain reputation data from external APIs
* Detect obfuscated URLs and misspellings more effectively
* Integrate with real-time URL monitoring systems

---

## 👩🏻‍💻 Developer

Made with ♥ by [Payal Samant](https://github.com/pys07)

