# ShebaGo
**An NLP-powered Bilingual Banking Support and Digital Fraud Awareness Chatbot for Bangladesh**

ShebaGo is an educational NLP chatbot prototype that routes Bangla, English and Banglish customer queries to banking-support intents and returns prepared answers from a small knowledge base. It includes basic digital-safety guidance and escalation recommendations. It is not connected to bank/MFS accounts or payment APIs.

**Author:** Anika Tabassum Omi (Trainee ID: 1000129232), SICIP Batch 2

## Architecture
Text normalization → word + character TF-IDF → Logistic Regression → confidence threshold → predefined response + escalation.

This classical NLP approach is deliberately lightweight for CPU inference and 4 GB RAM devices. Model training is recommended on Google Colab. No Transformer fine-tuning is required.

| Component | Setting |
|---|---|
| Word TF-IDF | 1–2 grams, up to 100,000 features |
| Character TF-IDF | 2–5 grams, up to 50,000 features |
| Classifier | Logistic Regression (balanced class weights) |
| `min_df` / `max_iter` / seed | 2 / 1000 / 42 |
| Confidence threshold | 0.25 (language-specific values were also logged in MLflow) |

## Datasets
1. [learn-abc/banking14-intents-en-bn-banglish](https://huggingface.co/datasets/learn-abc/banking14-intents-en-bn-banglish): multilingual banking intent dataset; dataset card reports 134,412 samples, English/Bangla/Banglish and limited code-mixed examples; MIT.
2. [Badhon/BankChatIntent](https://huggingface.co/datasets/Badhon/BankChatIntent): 5,687 Bangladesh-oriented banking examples across Bangla, English, Banglish and code-mixed writing; CC BY-NC-SA 4.0.

The secondary dataset's overlapping intents are mapped to the primary taxonomy; non-overlapping account-opening and loan intents are excluded. Both datasets are synthetic/augmented, not real customer conversations. Treat benchmark scores as internal dataset results, not evidence of production accuracy. The second dataset is non-commercial: this project must remain non-commercial unless you obtain appropriate permissions or replace it with a suitably licensed dataset. Preserve attribution and comply with the dataset terms.

The datasets are intent-classification data, not verified FAQ answers. `src/predict.py` therefore contains a small generic response knowledge base. Before presenting provider-specific fees, limits or support phone numbers, verify and cite current official provider documentation. Do not invent hotline details.

### Dataset used for training
After merging and cleaning, **70,278 samples** remain, split into **56,222 train / 7,028 validation / 7,028 test** rows (seed 42). The label set has **12 intents**: `ACCOUNT_INFO`, `ATM_SUPPORT`, `CARD_ISSUE`, `CARD_MANAGEMENT`, `CARD_REPLACEMENT`, `CHECK_BALANCE`, `FAILED_TRANSFER`, `FALLBACK`, `FEES`, `GREETING`, `MINI_STATEMENT`, `TRANSFER`. None of these is a dedicated fraud-awareness class.

## Repository layout
```text
ShebaGo/
├── README.md
├── requirements.txt
├── Dockerfile
├── .gitignore
├── configs/config.yaml
├── src/{data_download.py,preprocess.py,train.py,evaluate.py,predict.py}
├── app/app.py
├── notebooks/
├── data/raw/                 # downloaded locally; never commit
├── models/                   # generated locally; do not commit large artifacts
├── artifacts/
├── mlruns/                   # keep tracked for SICIP evidence
└── screenshots/
```

## Google Colab training (recommended)
1. Open a new Colab notebook and select **Runtime → Change runtime type → T4 GPU** if available. This model does not use GPU; CPU runtime is sufficient. Colab is used for RAM/time convenience.
2. Upload/clone your GitHub repository, then run:
```bash
!git clone YOUR_REPOSITORY_URL
%cd ShebaGo
!pip install -r requirements.txt
!python src/data_download.py
!python src/train.py --config configs/config.yaml --run-name baseline
!python src/train.py --config configs/config.yaml --run-name tuned --c 6.0
!python src/evaluate.py
```
3. Download the generated `models/shebago_model.joblib` and the `mlruns/` and `artifacts/` folders to your PC. Alternatively, use Colab's file browser to download them. **Do not commit the raw `data/` directory.**
4. Keep the two MLflow runs. The project logs accuracy, macro-F1, weighted-F1, log-loss, a classification report, confusion matrix and model artifacts.

For persistent storage, mount Google Drive before training and clone/work inside a Drive folder, or download the generated artifacts before the Colab runtime expires.

## Run locally in VS Code
Python 3.11 is recommended.
```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/data_download.py
```
Copy the trained model from Colab into `models/`. Then launch:
```powershell
streamlit run app/app.py
```
Open the local URL shown by Streamlit, normally http://localhost:8501.

## Experimental results

### MLflow experiment: `ShebaGo-Intent-Classification`
Two Logistic Regression runs were tracked. They use the same data split, features and seed; only the regularization strength `C` differs.

| Setting | Baseline | Tuned |
|---|---:|---:|
| Regularization `C` | 4.0 | 6.0 |
| Word / char features (max) | 100,000 / 50,000 | 100,000 / 50,000 |
| Word / char n-grams | 1–2 / 2–5 | 1–2 / 2–5 |
| `min_df` / `max_iter` | 2 / 1000 | 2 / 1000 |

| Metric | Baseline (C = 4.0) | Tuned (C = 6.0) |
|---|---:|---:|
| Validation accuracy | 0.9641 | **0.9670** |
| Validation macro-F1 | 0.9635 | **0.9664** |
| Validation log-loss | 0.1525 | **0.1362** |
| Test accuracy | 0.9656 | **0.9673** |
| Test macro-F1 | 0.9650 | **0.9669** |
| Test weighted-F1 | 0.9655 | **0.9672** |
| Test log-loss | 0.1478 | **0.1319** |
| Test accuracy, Bangla (4,921) | 0.9701 | **0.9720** |
| Test accuracy, English (2,107) | 0.9549 | **0.9563** |

The tuned run is better on every metric, but the gain is small (+0.17 percentage points accuracy) and does not prove that C = 6.0 is optimal.

### Final evaluation (`python src/evaluate.py`)
Output of the evaluation script on the saved model (7,028 test samples):

| Metric | Value |
|---|---:|
| Accuracy | 0.9656 |
| Macro F1 | 0.9650 |
| Weighted F1 | 0.97 (rounded in the report) |
| Log-loss | 0.1471 |

| Intent | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| ACCOUNT_INFO | 0.97 | 0.99 | 0.98 | 821 |
| ATM_SUPPORT | 0.98 | 0.97 | 0.97 | 565 |
| CARD_ISSUE | 0.95 | 0.97 | 0.96 | 954 |
| CARD_MANAGEMENT | 0.97 | 0.98 | 0.97 | 550 |
| CARD_REPLACEMENT | 0.97 | 0.97 | 0.97 | 477 |
| CHECK_BALANCE | 0.96 | 0.97 | 0.96 | 458 |
| FAILED_TRANSFER | 0.96 | 0.95 | 0.96 | 566 |
| FALLBACK | 0.96 | 0.96 | 0.96 | 734 |
| FEES | 0.99 | 0.98 | 0.99 | 542 |
| GREETING | 0.98 | 0.90 | 0.94 | 369 |
| MINI_STATEMENT | 0.94 | 0.94 | 0.94 | 538 |
| TRANSFER | 0.98 | 0.99 | 0.98 | 454 |

**Language-wise test results**

| Language | Samples | Accuracy | Macro-F1 | Log-loss |
|---|---:|---:|---:|---:|
| Bangla (bn) | 4,921 | 0.9703 | 0.9700 | 0.1358 |
| English (en) | 2,107 | 0.9544 | 0.9525 | 0.1733 |

**Interpretation:** every intent has an F1-score of at least 0.94. FEES is the easiest (0.99); MINI_STATEMENT and GREETING are the hardest (0.94), and GREETING has the lowest recall (0.90). Bangla is scored higher than English, and English also has the higher log-loss. Banglish is not reported as a separate group because the language labels in the evaluation cover only `bn` and `en`.

> **Note:** the evaluation numbers above match the baseline run more closely than the tuned run (test accuracy 0.9656 vs 0.9673). If you want the app to use the tuned model, retrain the tuned run last, copy the new `models/shebago_model.joblib`, run `python src/evaluate.py` again and update this section.

## MLflow
```powershell
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```
Open http://127.0.0.1:5000. Capture a screenshot showing both runs (`baseline` and `tuned`) with their different `C` values. Keep `mlruns/` in GitHub as required by the SICIP instructions (make sure `.gitignore` does not ignore it).

## Local training (optional)
```powershell
python src/train.py --config configs/config.yaml --run-name baseline
python src/train.py --config configs/config.yaml --run-name tuned --c 6.0
python src/evaluate.py
```

## Docker
Ensure the trained model exists in `models/`:
```powershell
docker build -t shebago:1.0 .
docker run --rm -p 8501:8501 shebago:1.0
```
Visit http://localhost:8501. The Docker image includes the model file available at build time. If the model is not present, build will still succeed but the app will ask you to train/copy it.

## Prediction from a file
CSV must contain a `text` column; TXT must contain one query per line:
```powershell
python src/predict.py --input sample_queries.csv
```
The Streamlit app has the same upload option in its second tab and can export the predictions.

## Evaluation and limitations
Metrics reported: accuracy, macro-F1, weighted-F1, log-loss, per-class precision/recall/F1 and language-wise results. Also inspect the confusion matrix and manually test Bangla, Banglish, English and code-mixed queries. Add a separate hand-written test set that is never used in training.

- Both source datasets are synthetic/augmented, so random test metrics can overstate real-world performance.
- A model's confidence is not a guarantee of correctness. The confidence threshold is an initial configurable value and should be calibrated against held-out examples.
- English accuracy (95.4%) is lower than Bangla (97.0%).
- The 12 intents cover everyday banking support only; fraud guidance is limited to generic safety messages.
- Responses are generic and single-turn; the bot has no dialogue memory.

## Course techniques demonstrated
- Text cleaning and normalization
- Word and character TF-IDF feature extraction
- Supervised multi-class classification
- Class balancing and stratified train/validation/test split
- Hyperparameter comparison across two runs
- Model evaluation: classification report, confusion matrix, language-wise metrics
- MLflow experiment tracking and artifacts
- Streamlit prediction UI and CSV/TXT upload
- Dockerized inference service

## Screenshots to add
Save real screenshots in `screenshots/`:
- `ml_error_1.png`
- `bkash.png`
- `interface_1.png`
- `interface_2.png`
- `confusion_matrix.png` (if generated by `src/evaluate.py`)

## Important safety and scope
ShebaGo must never ask for or store PINs, OTPs, passwords, card security codes or full account/card numbers. It cannot check balances, initiate transfers, reverse transactions or authenticate customers. High-risk/uncertain issues should be escalated to official support. Verify current provider-specific information from official sources before adding it to the response knowledge base.

