"""Normalize and merge dataset labels into ShebaGo's shared intent taxonomy."""
import re
import unicodedata
import pandas as pd

# Canonical label mapping for the primary 14-intent dataset.
PRIMARY_MAP = {
    "ACCOUNT_INFO": "ACCOUNT_INFO",
    "ATM_SUPPORT": "ATM_SUPPORT",
    "CARD_ISSUE": "CARD_ISSUE",
    "CARD_MANAGEMENT": "CARD_MANAGEMENT",
    "CARD_REPLACEMENT": "CARD_REPLACEMENT",
    "CHECK_BALANCE": "CHECK_BALANCE",
    "EDIT_PERSONAL_DETAILS": "ACCOUNT_INFO",
    "FAILED_TRANSFER": "FAILED_TRANSFER",
    "FALLBACK": "FALLBACK",
    "FEES": "FEES",
    "GREETING": "GREETING",
    "LOST_OR_STOLEN_CARD": "CARD_ISSUE",
    "MINI_STATEMENT": "MINI_STATEMENT",
    "TRANSFER": "TRANSFER",
}
# Keep only semantically defensible overlaps from the Bangladesh-specific dataset.
SECONDARY_MAP = {
    "greeting": "GREETING",
    "goodbye": "GREETING",
    "thanks": "GREETING",
    "balance_inquiry": "CHECK_BALANCE",
    "transaction_history": "MINI_STATEMENT",
    "fund_transfer": "TRANSFER",
    "transaction_failed": "FAILED_TRANSFER",
    "card_issue": "CARD_ISSUE",
    "charges_fees": "FEES",
    "branch_atm_info": "ATM_SUPPORT",
    "account_issue": "ACCOUNT_INFO",
    "login_issue": "ACCOUNT_INFO",
    "out_of_scope": "FALLBACK",
    "agent_request": "FALLBACK",
    "complaint": "FALLBACK",
    # account_opening / loan_inquiry intentionally excluded: not well represented
    # by the primary taxonomy and answers require provider-specific policy.
}

def clean_text(value):
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFKC", value).strip()
    value = re.sub(r"https?://\S+|www\.\S+", " ", value, flags=re.I)
    value = re.sub(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value

def prepare_data(primary_path, secondary_path):
    p = pd.read_csv(primary_path).fillna("")
    s = pd.read_csv(secondary_path).fillna("")
    p["intent"] = p["intent"].astype(str).str.upper().map(PRIMARY_MAP)
    s["intent"] = s["intent"].astype(str).str.lower().map(SECONDARY_MAP)
    p = p[["text", "intent"]]
    s = s[["text", "intent"]]
    df = pd.concat([p, s], ignore_index=True)
    df["text"] = df["text"].map(clean_text)
    df["intent"] = df["intent"].astype(str).str.strip()
    df = df[(df.text.str.len() >= 2) & df.intent.notna() & (df.intent != "nan")]
    # Remove exact duplicates after Unicode normalization, case-folding and whitespace cleanup.
    df["_key"] = df.text.str.casefold()
    df = df.drop_duplicates("_key").drop(columns="_key").reset_index(drop=True)
    return df
