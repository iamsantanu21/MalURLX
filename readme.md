# MalURLX

**Malicious URL detection in the browser, using character TF-IDF and lexical features.**

MalURLX is a browser extension (Manifest V3) for Chrome, Edge, Brave, Opera and Vivaldi. Click its icon to check every link on the page you are on. It marks **phishing**, **malware** and **defacement** links, shows where they are on a small map of the page, and takes you to them one by one.

<p align="center">
  <a href="https://github.com/iamsantanu21/MalURLX/raw/main/downloads/malurlx-extension.zip"><img src="https://img.shields.io/badge/Download-Browser_Extension-22c55e?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Download the Chrome extension" height="42"></a>
  &nbsp;
  <a href="https://iamsantanu21.github.io/projects/MalURLX/"><img src="https://img.shields.io/badge/Visit-Website-0f172a?style=for-the-badge&logo=github&logoColor=white" alt="Visit the MalURLX website" height="42"></a>
</p>

<p align="center"><b>Free · No account needed · Installs in about a minute</b></p>

| 1. Download | 2. Unzip | 3. Turn on Developer mode | 4. Load |
|:---:|:---:|:---:|:---:|
| [Get the ZIP](https://github.com/iamsantanu21/MalURLX/raw/main/downloads/malurlx-extension.zip) | Open the downloaded file | Go to `chrome://extensions` and use the top-right switch | Click **Load unpacked** and pick the `malurlx-extension` folder |

**Browsers:** tested in Chrome 110 or newer. Edge, Brave, Opera and Vivaldi use the same engine and should work the same way; open `edge://extensions`, `brave://extensions` and so on instead of `chrome://extensions`. Firefox, Safari and phones are not supported yet.

The model runs inside the extension, so it is fast, works offline, and links stay on your computer. You can also choose to check links with the MalURLX server.

> **Privacy:** nothing is scanned until you click the icon, unless you turn on automatic scanning. Links leave your computer only if you choose **Server** in the settings. The extension downloads public lists of reported links from GitHub; your links are not part of that request.

[Training notebook](notebooks/malurlx_training.ipynb) · [Paper source](paper/main.tex)

<p align="center">
  <img src="docs/images/extension-default.png" alt="MalURLX popup: a map of the page, the list of dangerous links, and Previous and Next buttons" width="30%">
  <img src="docs/images/extension-threat.png" alt="A phishing link marked on the page, with the MalURLX bar below" width="60%">
</p>

## Results

### Current model (since version 2.5.2, extension and server)

Trained on about 837,000 links. Every test below uses websites that were not used in training, and the first two rows use only sites first reported on 10 to 23 December 2026, after the training data ends. The reported-links list described below is not counted in these results.

| Test | Links | Version 2.4.0 | Version 2.5.2 |
|---|---:|---:|---:|
| New phishing caught, OpenPhish | 3,235 | 92.0% | **95.7%** |
| New phishing caught, TweetFeed | 1,057 | 49.8% | **67.1%** |
| Phishing caught, JPCERT/CC | 4,000 | 68.6% | **93.4%** |
| Scam sites caught, Destroylist | 4,000 | 36.5% | **77.1%** |
| Malware links caught, TweetFeed | 2,524 | 79.4% | **92.2%** |
| Safe page links wrongly flagged, all sites, as they occur | 40,000 | 5.6% | **0.2%** |
| Safe page links wrongly flagged, sites outside the top 1 million | 4,431 | 13.8% | **2.9%** |
| Journal and university links wrongly flagged | 4,484 | 4.2% | **2.5%** |
| Safe software downloads wrongly flagged | 465 | 22.4% | **0.9%** |

False alarms on sites in the top 1 million are below 1%, but that figure is helped by the list of established sites, so the rows above are the better guide. On the older Kaggle data the current model is weaker than the paper model: 89.5% accuracy against 95.4%, because many old phishing links there look like ordinary pages.

**Personal sites on free hosting** (GitHub Pages, Vercel, Netlify): version 2.5.1 wrongly flagged 39% of 3,314 real portfolio and project links, because phishing lists contain many student practice pages. Version 2.5.2 flags 4.9%. The price is that it catches 84% of phishing on GitHub Pages instead of 94%.

**Training sources.** Dangerous links: [OpenPhish](https://github.com/openphish/public_feed), [Phishing.Database](https://github.com/Phishing-Database/Phishing.Database), [JPCERT/CC](https://github.com/JPCERTCC/phishurl-list), [TweetFeed](https://github.com/0xDanielLopez/TweetFeed), [Criminal IP](https://github.com/criminalip/Daily-Mal-Phishing), [Destroylist](https://github.com/phishdestroy/destroylist) and the Kaggle dataset. Safe links: [Chrome UX Report](https://github.com/zakird/crux-top-lists), links to journals and universities, page and download links collected from about 50 open repositories, such as Homebrew, yt-dlp, MDN and recipe-scrapers, and personal sites from [developer-portfolios](https://github.com/emmabostian/developer-portfolios), [is-a.dev](https://github.com/is-a-dev/register) and [js.org](https://github.com/js-org/js.org).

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
    A[Links on the page] --> M{Check links on}
    M -->|This computer| C[Normalize URL]
    M -->|Server| B[FastAPI] --> C
    C --> D[Character TF-IDF<br/>2 to 6 characters]
    C --> E[32 lexical features]
    D --> F[4 linear SVM scores]
    E --> G[LightGBM]
    F --> G
    G --> H[Marks on the page<br/>and list in the popup]
    R[Newly reported links<br/>updated every 6 hours] --> H
```

1. **Normalize.** The scheme, a leading `www.` and a trailing `/` are removed. In the dataset these depend on how each class was collected, so a model could use them as a false shortcut.
2. **TF-IDF.** Character n-grams go into one linear SVM per class, giving four scores.
3. **Classify.** LightGBM combines those scores with 32 lexical features, such as lengths, symbol counts, entropy and suspicious words.

The training code and the server use the same feature file, [`malurl_features.py`](backend/malurl_features.py). The extension runs the same model in JavaScript ([`model.js`](extension/model.js)); both gave the same label for all 61,753 URLs in a comparison test.

4. **Established sites.** Links on about 1.3 million established sites are still checked, but the model must be much more certain before it warns.
5. **Newly reported links.** The extension downloads two public lists (OpenPhish and TweetFeed) when a scan finds its copy older than 6 hours, and marks those links as "Reported". See [`feed.js`](extension/feed.js).

If the server does not answer within 8 seconds, the extension uses its own model.

## Project structure

```
MalURLX/
├── backend/            FastAPI service, feature code, trained model and trusted-site list
├── extension/          Chrome extension (Manifest V3), with the model inside
├── downloads/          Extension ZIP, ready to install
├── notebooks/          Training and evaluation notebook, with results
├── data/               Malicious Phish dataset
├── tools/              Model converter for the extension, and training scripts
├── tests/              API and feature tests
├── paper/              LaTeX source of the paper
├── malurl-website/     Old landing page (the website is now on the portfolio site)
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

1. Open `chrome://extensions` (in Edge `edge://extensions`, in Brave `brave://extensions`) and turn on **Developer mode**.
2. Click **Load unpacked** and select the `extension/` folder.
3. To use your local API in **Server** mode, set `SERVER` in `extension/background.js` to `http://127.0.0.1:8010`, and replace the server address in `host_permissions` and `content_security_policy` in `extension/manifest.json`.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/ping` | Health check |
| `POST` | `/predict` | Classify one URL |
| `POST` | `/predict_batch` | Classify up to 500 URLs: `{"urls": [...]}` returns `{"predictions": [...]}` |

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
  "probabilities": {"SAFE": 0.130, "DEFACEMENT": 0.000, "MALWARE": 0.001, "PHISHING": 0.869}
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

## Update the extension

The scripts that collected the data and trained the current model are in `tools/training/` (kept for reference; paths need adjusting). After changing the model in `backend/`, convert it for the extension:

```bash
python tools/export_extension_model.py
```

After changing `extension/`, rebuild the download from the project root:

```bash
rm -f downloads/malurlx-extension.zip
cp -r extension malurlx-extension
zip -r downloads/malurlx-extension.zip malurlx-extension
rm -r malurlx-extension
```

## Limitations

- The model reads only the URL. It does not inspect page content or JavaScript.
- It still flags about 3 in 100 safe links on lesser-known sites.
- It still flags about 1 in 20 personal sites on free hosting such as GitHub Pages.
- It misses some new threats: about 4% of new OpenPhish links and about 30% of the harder TweetFeed ones.
- Sites on the trusted list are not checked by the model, so a hacked popular site would be missed.
- Bad pages on big platforms such as GitHub, Google Sites or link shorteners are mostly found only when they are on the list of reported links: the model alone catches about 6% of them.

This is a research project. Do not rely on it as your only protection.

## Authors

Santanu Mondal, Ankit Kumar and Amarjeet Paswan
Department of Computer Science, Pondicherry University, India

## License

The code is released under the [MIT License](LICENSE). Copyright © 2026 Santanu Mondal, Ankit Kumar and Amarjeet Paswan.

The license does not cover the paper and its figures in `paper/`, or data that belongs to others: the Kaggle dataset and the public lists named under "Training sources" keep their own terms.
