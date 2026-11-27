import argparse, json, re
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "she b ago_model.joblib".replace(" ","")

ANSWERS = {
"GREETING": "Hello! স্বাগতম। আমি ShebaGo। ব্যাংকিং বা ডিজিটাল ফিন্যান্সিয়াল সার্ভিস নিয়ে কীভাবে সাহায্য করতে পারি?",
"CHECK_BALANCE": "আপনার ব্যালেন্স জানতে সংশ্লিষ্ট ব্যাংক/MFS-এর অফিসিয়াল অ্যাপ বা USSD মেনু ব্যবহার করুন। নিরাপত্তার জন্য এখানে PIN, OTP বা পূর্ণ অ্যাকাউন্ট নম্বর দেবেন না।",
"MINI_STATEMENT": "লেনদেনের ইতিহাস বা স্টেটমেন্ট দেখতে আপনার ব্যাংক/MFS-এর অফিসিয়াল অ্যাপ বা স্টেটমেন্ট সুবিধা ব্যবহার করুন। অচেনা লেনদেন দেখলে অফিসিয়াল সাপোর্টে যোগাযোগ করুন।",
"TRANSFER": "টাকা পাঠানোর আগে প্রাপকের নম্বর/অ্যাকাউন্ট ও পরিমাণ ভালোভাবে যাচাই করুন। সঠিক চার্জ ও সীমা জানতে সংশ্লিষ্ট সেবাদাতার অফিসিয়াল অ্যাপ/ওয়েবসাইট দেখুন।",
"FAILED_TRANSFER": "টাকা কেটে গেলে কিন্তু প্রাপক না পেলে একই লেনদেন বারবার করবেন না। Transaction ID ও সময় লিখে রাখুন এবং অফিসিয়াল কাস্টমার কেয়ারে অভিযোগ করুন। PIN/OTP কাউকে দেবেন না।",
"FEES": "লেনদেনের চার্জ সেবার ধরন ও সেবাদাতাভেদে পরিবর্তিত হতে পারে। সর্বশেষ চার্জ জানতে সংশ্লিষ্ট প্রতিষ্ঠানের অফিসিয়াল চার্জ তালিকা যাচাই করুন।",
"ACCOUNT_INFO": "অ্যাকাউন্ট, KYC, লগইন বা ব্যক্তিগত তথ্যের সমস্যায় সংশ্লিষ্ট ব্যাংক/MFS-এর অফিসিয়াল অ্যাপ বা যাচাইকৃত কাস্টমার কেয়ার ব্যবহার করুন। OTP/PIN শেয়ার করবেন না।",
"ATM_SUPPORT": "নিকটস্থ ATM/শাখা, সময়সূচি বা সেবা-সংক্রান্ত তথ্যের জন্য সংশ্লিষ্ট প্রতিষ্ঠানের অফিসিয়াল ওয়েবসাইট/অ্যাপের লোকেটর দেখুন।",
"CARD_ISSUE": "কার্ড হারানো, চুরি বা অননুমোদিত ব্যবহারের সন্দেহ হলে দ্রুত ব্যাংকের অফিসিয়াল হটলাইনে যোগাযোগ করে কার্ড ব্লক করুন। PIN/OTP কাউকে বলবেন না।",
"CARD_MANAGEMENT": "কার্ড চালু/বন্ধ, PIN বা সীমা পরিবর্তনের জন্য ব্যাংকের অফিসিয়াল অ্যাপ, ATM বা যাচাইকৃত হটলাইন ব্যবহার করুন।",
"CARD_REPLACEMENT": "কার্ড প্রতিস্থাপনের নিয়ম ও ফি ব্যাংকভেদে আলাদা। আপনার ব্যাংকের অফিসিয়াল শাখা বা হটলাইনে যোগাযোগ করুন।",
"FALLBACK": "দুঃখিত, আপনার প্রশ্নটি নিশ্চিতভাবে বুঝতে পারিনি। অনুগ্রহ করে প্রশ্নটি আরেকটু বিস্তারিত লিখুন অথবা সংশ্লিষ্ট প্রতিষ্ঠানের অফিসিয়াল কাস্টমার সাপোর্টে যোগাযোগ করুন।",
}
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run training first: python src/train.py --config configs/config.yaml")
    return joblib.load(MODEL_PATH)

def predict_text(text, bundle=None):
    bundle = bundle or load_model()
    text = str(text).strip()
    if not text:
        return {"intent":"FALLBACK","confidence":0.0,"answer":ANSWERS["FALLBACK"],"escalate":True}
    pipe = bundle["pipeline"]
    probs = pipe.predict_proba([text])[0]
    idx = int(probs.argmax())
    intent = pipe.classes_[idx]
    confidence = float(probs[idx])
    threshold = float(bundle.get("threshold",0.42))
    if confidence < threshold:
        intent = "FALLBACK"
    answer = ANSWERS.get(intent, ANSWERS["FALLBACK"])
    escalate = intent in {"FALLBACK","FAILED_TRANSFER","CARD_ISSUE"} or confidence < threshold
    return {"intent":intent,"confidence":confidence,"answer":answer,"escalate":escalate}

def predict_file(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        col = "text" if "text" in df.columns else df.columns[0]
        texts = df[col].fillna("").astype(str).tolist()
    elif path.suffix.lower() in {".txt"}:
        texts = path.read_text(encoding="utf-8").splitlines()
    else:
        raise ValueError("Upload a .csv (with a text column) or .txt file.")
    return pd.DataFrame([{"text":t, **predict_text(t)} for t in texts])

if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--input",required=True)
    args=ap.parse_args()
    p=Path(args.input)
    if p.suffix.lower() in {".csv",".txt"}:
        print(predict_file(p).to_string(index=False))
    else:
        print(json.dumps(predict_text(args.input),ensure_ascii=False,indent=2))
