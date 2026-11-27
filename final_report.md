# ShebaGo — Final Project Report (Draft)

> Replace bracketed fields and insert measured results/screenshots after running the experiments. Do not report assumed metrics.

## 1. Introduction
ShebaGo is an NLP-powered bilingual banking support and digital fraud awareness chatbot prototype for Bangladesh. It accepts Bangla, English and Banglish queries, predicts a support intent and returns a prepared answer with an escalation recommendation.

## 2. Problem Statement
Customers may need accessible support for balance inquiries, transfers, failed transactions, fees, card issues and account access. ShebaGo demonstrates a lightweight NLP routing workflow. It is not connected to real financial accounts.

## 3. Dataset
- `learn-abc/banking14-intents-en-bn-banglish`
- `Badhon/BankChatIntent`

The datasets are synthetic/augmented intent-classification datasets. The secondary dataset is licensed CC BY-NC-SA 4.0 and is restricted to non-commercial use. See README for mappings and limitations. Raw datasets are downloaded automatically and excluded from GitHub.

## 4. Methodology
Normalization → TF-IDF word and character n-grams → Logistic Regression → probability threshold → predefined knowledge-base answer. Word n-grams capture phrase patterns; character n-grams help with spelling variation and Banglish transliteration.

## 5. MLflow Experiments
Run 1: baseline (`C=4.0`, configured feature count).  
Run 2: tuned (`C=6.0`, increased feature count).  
Insert actual accuracy, macro-F1, weighted-F1, confusion matrix and MLflow screenshots here.

## 6. Prediction Pipeline and UI
Streamlit chat UI accepts a typed query and displays the response, predicted intent, confidence and escalation recommendation. A second tab accepts CSV/TXT query samples and exports predictions.

## 7. Docker
The Streamlit app is packaged in Docker and exposed on port 8501. Insert a screenshot of the Docker-served UI.

## 8. Limitations
Both datasets contain synthetic/augmented examples. The model may not generalize to real customer phrasing, uncommon transliterations, multi-turn conversations or provider-specific policies. Confidence is not a guarantee. Responses are generic and must be validated before use.

## 9. Future Work
Collect consented and anonymized real queries; create a human-reviewed Bangla/Banglish holdout; calibrate rejection thresholds; add provider-specific verified FAQs; add multilingual semantic retrieval; monitor errors and escalation rates.
