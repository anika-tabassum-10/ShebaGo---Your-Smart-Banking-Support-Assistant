from pathlib import Path
import sys, json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.preprocess import prepare_data
from src.predict import load_model

def main():
    df=prepare_data(ROOT/"data/raw/primary_multilingual.csv",ROOT/"data/raw/secondary_bankchat.csv")
    _, test=train_test_split(df,test_size=0.15,random_state=42,stratify=df.intent)
    bundle=load_model()
    pred=bundle["pipeline"].predict(test.text)
    print("Accuracy:",accuracy_score(test.intent,pred))
    print("Macro F1:",f1_score(test.intent,pred,average="macro"))
    print(classification_report(test.intent,pred,zero_division=0))
if __name__=="__main__": main()
