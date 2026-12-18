# 🚀 Fraud Detection System (URL & QR Code Analysis)

A hybrid fraud detection system that analyzes URLs and QR codes to identify potential phishing or fraudulent links. This project leverages machine learning and rule-based analysis to classify links as safe or fraudulent, providing a confidence score and risk level.

## 🔥 Features

✅ **URL Analysis** - Detects malicious or suspicious URLs based on domain characteristics, patterns, and ML models.

✅ **QR Code Analysis** - Extracts and scans URLs from QR codes for potential fraud.

✅ **Risk Level & Confidence Score** - Displays fraud probability with a risk level (Low/Medium/High).

✅ **History Tracking** - Saves previously analyzed URLs and QR codes for reference.

✅ **Real-Time Detection** - Provides instant feedback on URLs & QR codes.

✅ **Cross-Origin Support (CORS)** - Allows frontend (JavaScript) to communicate with backend (Flask).

## 🛠️ Tech Stack

- **Frontend**: HTML, CSS, JavaScript
- **Backend**: Python (Flask)
- **Machine Learning**: Scikit-learn, Pandas, NumPy
- **QR Code Processing**: OpenCV, pyzbar, Pillow
- **CORS Handling**: Flask-CORS

## 📊 Model Training & Results

Trained on the public **Malicious URLs dataset** (`malicious_phish.csv`): 641,113 unique URLs after removing duplicates and conflicting labels
(`benign` = 0; `phishing` / `malware` / `defacement` = 1). Stratified 80/20 split (512,890 train / 128,223 test).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| LogisticRegression | 0.729 | 0.587 | 0.624 | 0.605 | 0.762 |
| RandomForest | 0.868 | 0.764 | 0.872 | 0.814 | 0.949 |
| XGBoost | 0.881 | 0.786 | 0.882 | 0.831 | 0.957 |

Best model by F1: **XGBoost** (saved to `Notebook/trained_models/`).

**Notes**
- Features are 22 purely lexical, offline URL features. The URL scheme (`http/https`) and `www.` are stripped before feature extraction because in this dataset the scheme is a labelling artifact (e.g. all defacement URLs carry `http://`), and WHOIS lookups were removed from the model since they can't be run for 600k+ rows.
- Earlier README metrics were measured on a synthetic, self-generated dataset and are not comparable.
- Next steps: character n-gram / TF-IDF features, threshold tuning for the recall/precision trade-off, content- and DNS-based features.

### Retrain
```sh
python Notebook/train_models.py --data path/to/malicious_phish.csv
```

### Drift check & tests
```sh
python -m pytest tests -q          # feature extractor, model, drift check
```
`Notebook/drift.py` → `check_drift(urls)` compares recent URL feature means against training statistics (`feature_stats.json`).

### Docker
```sh
docker build -t fraud-detection . && docker run -p 5000:5000 --env-file .env fraud-detection
```
Copy `.env.example` to `.env` and fill in real values (never commit `.env`).

## 🗄️ Database (PostgreSQL)

```sh
createdb -U postgres fraud_detection_db
psql -U postgres -d fraud_detection_db -f database/schema.sql
```
Copy `.env.example` to `.env` and set `DB_USER`, `DB_PASSWORD`, `DB_NAME` (and `DB_HOST` / `DB_PORT` if not local/5432).

## 🏗️ Project Setup

### Clone the Repository
```sh
git clone https://github.com/yourusername/fraud-detection.git
cd fraud-detection
```

### Install Dependencies
```sh
pip install -r requirements.txt
```

### ⚠️ **Important Prerequisite (for Windows Users)**

To avoid DLL-related errors (e.g., when using `pyzbar` or `OpenCV`), please install the Microsoft Visual C++ Redistributable packages from 2008 to 2015.

🔗 **Download Links:**

* **Visual C++ 2008 Redistributable (x64/x86):** [Download](https://www.microsoft.com/en-us/download/details.aspx?id=26368)

* **Visual C++ 2010 Redistributable (x64/x86):** [Download](https://www.microsoft.com/en-us/download/details.aspx?id=26999)

* **Visual C++ 2012 Redistributable (x64/x86):** [Download](https://www.microsoft.com/en-in/download/details.aspx?id=30679)

* **Visual C++ 2013 Redistributable (x64/x86):** [Download](https://www.microsoft.com/en-in/download/details.aspx?id=40784)

* **Visual C++ 2015-2022 Redistributable (x64):** [Download](https://aka.ms/vs/17/release/vc_redist.x64.exe)

* **Visual C++ 2015-2022 Redistributable (x86):** [Download](https://aka.ms/vs/17/release/vc_redist.x86.exe)


Make sure to install **both x86 and x64 versions** if you are running a 64-bit operating system.

### Run the Flask Server
```sh
python "Python scripts/app.py"
```
*(Runs on http://127.0.0.1:5000/ by default)*

### Start the Frontend
Open `index.html` in a browser or use Live Server (VS Code).

## 📌 API Endpoints

### 1️⃣ Analyze URL

**Endpoint:** `POST /analyze-url`

#### **Request:**
```json
{
  "url": "https://example.com"
}
```

#### **Response:**
```json
{
  "is_fraud": true,
  "confidence": 85.6,
  "risk_level": "High",
  "risk_factors": ["Suspicious domain", "Contains unusual characters"]
}
```

### 2️⃣ Analyze QR Code

**Endpoint:** `POST /analyze-qr`

#### **Request:**
Upload an image containing a QR code

#### **Response:**
```json
{
  "is_fraud": false,
  "confidence": 32.4,
  "risk_level": "Low"
}
```
## Screenshhot

![alt text](images/image.png)

## 👨‍💻 Contributors

_Original project:_

- Ritesh Brahmachari  
- Satyabrata Panigrahi  
- Tanisha Dutta

_Extended by Raghav: real-data retraining, model comparison, feature fixes, drift check, tests, Docker._
