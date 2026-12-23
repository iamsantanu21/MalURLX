# MalURLX

**Real-time malicious URL detection in the browser, using character TF-IDF and lexical features.**

MalURLX is a Chrome extension (Manifest V3) backed by a FastAPI service. It checks the links on a page and marks each one as **safe**, **phishing**, **malware** or **defacement**.

<p align="center">
  <a href="https://github.com/iamsantanu21/MalURLX/raw/main/downloads/malurlx-extension.zip"><img src="https://img.shields.io/badge/Download-Chrome_Extension-22c55e?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Download the Chrome extension" height="42"></a>
  &nbsp;
  <a href="https://malurlx.netlify.app/"><img src="https://img.shields.io/badge/Visit-Website-0f172a?style=for-the-badge&logo=netlify&logoColor=white" alt="Visit the MalURLX website" height="42"></a>
</p>

<p align="center"><b>Free · No account needed · Installs in about a minute</b></p>

| 1. Download | 2. Unzip | 3. Turn on Developer mode | 4. Load |
|:---:|:---:|:---:|:---:|
| [Get the ZIP](https://github.com/iamsantanu21/MalURLX/raw/main/downloads/malurlx-extension.zip) | Open the downloaded file | Go to `chrome://extensions` and use the top-right switch | Click **Load unpacked** and pick the `malurlx-extension` folder |

> **Privacy:** while scanning is on, the extension sends the links on each page to the MalURLX server. You can turn scanning off in the popup.

[Training notebook](notebooks/malurlx_training.ipynb) · [Paper source](paper/main.tex)

<p align="center">
  <img src="docs/images/extension-default.png" alt="MalURLX popup on a search results page" width="45%">
  <img src="docs/images/extension-threat.png" alt="MalURLX marking suspected phishing links" width="45%">
</p>
<p align="center"><sub>Screenshots are from version 1.</sub></p>

## Results

### Model in the live server

Trained on the Kaggle dataset plus recent phishing links ([OpenPhish](https://github.com/openphish/public_feed), [Phishing.Database](https://github.com/Phishing-Database/Phishing.Database)) and popular websites ([Chrome UX Report](https://github.com/zakird/crux-top-lists)). Tested on websites that were not used in training:

| Test | Paper model | Server model |
|---|---:|---:|
| New phishing links caught (Oct to Dec 2026, 18,224 links) | 85.4% | **90.0%** |
| Popular sites wrongly flagged (top 10,000) | 47.7% | **0.0%** |
| Less popular sites wrongly flagged (rank 100,000 to 1 million) | 54.1% | **1.8%** |
| Safe page links wrongly flagged | 54.4% | **3.8%** |

The server model results include a trusted list of popular sites; sites in the top 100,000 are covered by it, so the third and fourth rows are the better guide to the model itself. The newer model is weaker on the older Kaggle data: 91.8% accuracy, and it catches 61% of the old phishing links instead of 81%.

### Model in the paper

This model is in [`archive/paper_model`](archive/paper_model). Measured on a held-out test set of 94,349 URLs that was not used for training or tuning.

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Benign | 0.961 | 0.975 | 0.968 |
| Defacement | 0.996 | 0.998 | 0.997 |
| Malware | 0.992 | 0.952 | 0.971 |
| Phishing | 0.864 | 0.811 | 0.837 |
| **Overall accuracy** | | | **95.4%** |

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| **LightGBM (used)** | 95.4% | 0.943 |
| XGBoost | 95.5% | 0.943 |
| Random Forest | 95.4% | 0.942 |
| LightGBM, lexical features only | 87.4% | 0.827 |

- **Websites never seen in training:** 89.0% accuracy. This is the better guide to real-world use.
- **Speed:** about 1.2 ms per URL on one CPU core, without network time.

<p align="center"><img src="docs/images/confusion_matrix.png" alt="Confusion matrix on the test set" width="55%"></p>

## How it works

```mermaid
flowchart LR
    A[Chrome extension] -->|URL| B[FastAPI /predict]
    B --> C[Normalize URL]
    C --> D[Character TF-IDF<br/>2 to 6 characters]
    C --> E[32 lexical features]
    D --> F[4 linear SVM scores]
    E --> G[LightGBM]
    F --> G
    G -->|label and probabilities| A
```

1. **Normalize.** The scheme, a leading `www.` and a trailing `/` are removed. In the dataset these depend on how each class was collected, so a model could use them as a false shortcut.
2. **TF-IDF.** Character n-grams go into one linear SVM per class, giving four scores.
3. **Classify.** LightGBM combines those scores with 32 lexical features, such as lengths, symbol counts, entropy and suspicious words.

The training code and the server use the same feature file, [`malurl_features.py`](backend/malurl_features.py), so a URL is always processed the same way.

## Project structure

```
MalURLX/
├── backend/            FastAPI service, feature code, trained model and trusted-site list
├── extension/          Chrome extension (Manifest V3)
├── downloads/          Extension ZIP, ready to install
├── notebooks/          Training and evaluation notebook, with results
├── data/               Malicious Phish dataset
├── tests/              API and feature tests
├── paper/              LaTeX source of the paper
├── malurl-website/     Landing page (Netlify)
├── docs/images/        Screenshots and figures
└── archive/            Paper model, and version 1 kept for reference
```

## Quick start (developers)

Requires Python 3.12 or newer.

### 1. Run the API

```bash
git clone https://github.com/iamsantanu21/MalURLX.git
cd MalURLX
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r backend/requirements.txt
cd backend
uvicorn server:app --port 8010
```

On macOS, LightGBM also needs OpenMP: `brew install libomp`.

Or use Docker:

```bash
docker build -t malurlx backend
docker run -p 8080:8080 malurlx
```

### 2. Load the extension

1. Open `chrome://extensions` and turn on **Developer mode**.
2. Click **Load unpacked** and select the `extension/` folder.
3. To use your local API, set `API_URL` in `extension/background.js` to `http://127.0.0.1:8010/predict`.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/ping` | Health check |
| `POST` | `/predict` | Classify one URL |

```bash
curl -X POST http://127.0.0.1:8010/predict \
     -H "Content-Type: application/json" \
     -d '{"url": "http://br-icloud.com.br"}'
```

```json
{
  "url": "http://br-icloud.com.br",
  "normalized": "br-icloud.com.br",
  "prediction": "PHISHING",
  "probabilities": {"SAFE": 0.092, "DEFACEMENT": 0.000, "MALWARE": 0.000, "PHISHING": 0.908}
}
```

URLs of popular sites on the trusted list, such as `google.com`, are returned as `SAFE` without using the model. These responses contain `"whitelisted": true`.

### Deploy on Render

| Setting | Value |
|---|---|
| Root directory | `backend` |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn server:app --host 0.0.0.0 --port $PORT` |

Also set the environment variable `PYTHON_VERSION` to a 3.13 release.

## Reproduce the paper results

Open [`notebooks/malurlx_training.ipynb`](notebooks/malurlx_training.ipynb) in Google Colab or Jupyter and run all cells. It takes roughly 20 to 30 minutes on a CPU.

The [Malicious Phish dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) has 651,191 URLs. Removing duplicates and URLs with conflicting labels leaves 628,989, split 70/15/15 into training, validation and test sets.

Run the tests:

```bash
pip install -r requirements-dev.txt
pytest
```

## Update the extension ZIP

After changing `extension/`, rebuild the download from the project root:

```bash
rm -f downloads/malurlx-extension.zip
cp -r extension malurlx-extension
zip -r downloads/malurlx-extension.zip malurlx-extension
rm -r malurlx-extension
```

## Limitations

- The model reads only the URL. It does not inspect page content or JavaScript.
- It still flags about 2% to 4% of safe sites outside the trusted list.
- It misses about 1 in 10 new phishing links, and more of the older ones.
- Sites on the trusted list are not checked by the model, so a hacked popular site would be missed.
- The extension sends the links on each page to the API. Use a local API if you don't want them to leave your computer.

This is a research project. Do not rely on it as your only protection.

## Authors

Santanu Mondal, Ankit Kumar and Amarjeet Paswan
Department of Computer Science, Pondicherry University, India
