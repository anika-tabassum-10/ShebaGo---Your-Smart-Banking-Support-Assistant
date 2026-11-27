# ShebaGo
**An NLP-powered Bilingual Banking Support and Digital Fraud Awareness Chatbot for Bangladesh**

ShebaGo is an educational NLP chatbot prototype that routes Bangla, English and Banglish customer queries to banking-support intents and returns prepared answers from a small knowledge base. It includes basic digital-safety guidance and escalation recommendations. It is not connected to bank/MFS accounts or payment APIs.

## Architecture
Text normalization → word + character TF-IDF → Logistic Regression → confidence threshold → predefined response + escalation.

This classical NLP approach is deliberately lightweight for CPU inference and 4 GB RAM devices. Model training is recommended on Google Colab. No Transformer fine-tuning is required.

## Datasets
1. [learn-abc/banking14-intents-en-bn-banglish](https://huggingface.co/datasets/learn-abc/banking14-intents-en-bn-banglish): multilingual banking intent dataset; dataset card reports 134,412 samples, English/Bangla/Banglish and limited code-mixed examples; MIT.
2. [Badhon/BankChatIntent](https://huggingface.co/datasets/Badhon/BankChatIntent): 5,687 Bangladesh-oriented banking examples across Bangla, English, Banglish and code-mixed writing; CC BY-NC-SA 4.0.

The secondary dataset's overlapping intents are mapped to the primary taxonomy; non-overlapping account-opening and loan intents are excluded. Both datasets are synthetic/augmented, not real customer conversations. Treat benchmark scores as internal dataset results, not evidence of production accuracy. The second dataset is non-commercial: this project must remain non-commercial unless you obtain appropriate permissions or replace it with a suitably licensed dataset. Preserve attribution and comply with the dataset terms.

The datasets are intent-classification data, not verified FAQ answers. `src/predict.py` therefore contains a small generic response knowledge base. Before presenting provider-specific fees, limits or support phone numbers, verify and cite current official provider documentation. Do not invent hotline details.

## Repository layout
```text
ShebaGo/
├── README.md
├── requirements.txt
├── Dockerfile
├── .gitignore
├── configs/config.yaml
├── src/
│   ├── data_download.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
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

2. Upload/clone your GitHub repository:

```python
!git clone YOUR_REPOSITORY_URL
%cd /content/ShebaGo
!pip install -r requirements.txt
```

3. Authenticate with Hugging Face if required by the gated primary dataset:

```python
from huggingface_hub import login
login()
```

You must first obtain access to the gated dataset using your Hugging Face account.

4. Download the datasets and train the two models:

```python
!python -m src.data_download

# Baseline experiment
!python -m src.train --config configs/config.yaml --run-name baseline

# Tuned experiment
!python -m src.train --config configs/config.yaml --run-name tuned --c 6.0

# Evaluate the trained model
!python -m src.evaluate
```

5. Download the generated `models/shebago_model.joblib`, `mlruns/` and `artifacts/` folders to your PC. Alternatively, save them to Google Drive before the Colab runtime expires.

**Important:** Do not commit the raw `data/` directory.

For persistent storage, mount Google Drive before training and copy the generated model and experiment artifacts to your Drive.

## Experimental Results and MLflow Comparison

Two Logistic Regression experiments were conducted using word-level and character-level TF-IDF features. The baseline and tuned experiments used the same dataset split and feature-extraction configuration, with the regularization parameter C changed from 4.0 to 6.0.

### Experimental configuration

| Parameter | Baseline | Tuned |
|---|---:|---:|
| Model | Logistic Regression | Logistic Regression |
| Feature extraction | TF-IDF word + char n-grams | TF-IDF word + char n-grams |
| Word n-grams | 1–2 | 1–2 |
| Character n-grams | 2–5 | 2–5 |
| Maximum word features | 180,000 | 180,000 |
| Maximum character features | 90,000 | 90,000 |
| Class weighting | Balanced | Balanced |
| Maximum iterations | 1,500 | 1,500 |
| Regularization C | 4.0 | 6.0 |

### Dataset split

| Dataset information | Samples |
|---|---:|
| Total samples after merging | 70,408 |
| Training samples | 59,846 |
| Testing samples | 10,562 |

### Performance comparison

The following metrics were recorded in MLflow:

| Evaluation metric | Baseline (C=4.0) | Tuned (C=6.0) |
|---|---:|---:|
| Accuracy | 96.5916% | **96.7620%** |
| Macro F1-score | 0.96585159 | **0.96767020** |
| Weighted F1-score | 0.96589424 | **0.96760490** |

### Performance improvement

| Metric | Absolute improvement |
|---|---:|
| Accuracy | +0.1704 percentage points |
| Macro F1-score | +0.00181861 |
| Weighted F1-score | +0.00171066 |

The tuned model achieved slightly better results across all three evaluation metrics. Increasing C from 4.0 to 6.0 resulted in a modest improvement in classification performance.

These results indicate that the tuned configuration performed better on the held-out test set. However, the improvement is relatively small and does not establish that C=6.0 is universally optimal.

### MLflow experiment tracking

MLflow was used to track both experiments, including:

- Model configuration and hyperparameters.
- Training and testing sample counts.
- Accuracy, macro F1-score and weighted F1-score.
- Experiment run names and timestamps.

To launch the MLflow dashboard locally:

```powershell
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 to compare the baseline and tuned experiments.

The `mlruns/` directory contains the experiment tracking records and should be retained for SICIP evidence.

## Run locally in VS Code

Python 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy the trained model from Colab into `models/`.

To launch the Streamlit application:

```powershell
streamlit run app/app.py
```

Open the local URL shown by Streamlit, normally http://localhost:8501.

## Local training (optional)

From the project root:

```powershell
python -m src.data_download

python -m src.train --config configs/config.yaml --run-name baseline

python -m src.train --config configs/config.yaml --run-name tuned --c 6.0

python -m src.evaluate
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
python -m src.predict --input sample_queries.csv
```

## Evaluation and limitations

Report accuracy, macro-F1, weighted-F1 and per-class precision/recall/F1. Also inspect the confusion matrix and manually test Bangla, Banglish, English and code-mixed queries.

### Language-wise evaluation

Since ShebaGo supports Bangla, English and Banglish, overall accuracy alone is insufficient to establish balanced multilingual performance.

A separate language-wise evaluation should be conducted using a held-out test set with language labels. Report the following for each language:

- Number of test samples.
- Accuracy.
- Macro precision, recall and F1-score.
- Weighted F1-score.
- Language-specific confusion matrix.

Banglish and English both use Latin characters, so language labels should not be assigned through script detection alone. Use dataset metadata or manually verified language annotations.

The language-wise evaluation results should be added after the separate evaluation has been completed. No language-specific accuracy values are claimed in this report yet.

A separate hand-written test set should also be maintained and never used in training or hyperparameter selection.

Because both source datasets are synthetic, random test metrics can overstate real-world performance. A model's confidence is not a guarantee of correctness. The confidence threshold is an initial configurable value and should be calibrated against held-out examples.

## Course techniques demonstrated

- Text cleaning and normalization.
- Word and character TF-IDF feature extraction.
- Supervised multi-class classification.
- Class balancing and stratified train/test split.
- Hyperparameter comparison across two runs.
- Model evaluation and confusion matrix.
- MLflow experiment tracking and artifacts.
- Streamlit prediction UI and CSV/TXT upload.
- Dockerized inference service.

## Screenshots 

Save real screenshots (do not use placeholders) in `screenshots/`:

- `mlflow_runs.png`
- `training_result.png`
- `docker_app_running.png`
- `demo_output.png`
- `confusion_matrix.png` (if generated)

## Important safety and scope

ShebaGo must never ask for or store PINs, OTPs, passwords, card security codes or full account/card numbers. It cannot check balances, initiate transfers, reverse transactions or authenticate customers.

High-risk or uncertain issues should be escalated to official support. Verify current provider-specific information from official sources before adding it to the response knowledge base.
