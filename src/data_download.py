"""Download public intent datasets into data/raw. No data is committed to Git."""
from pathlib import Path
import pandas as pd
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

PRIMARY = "learn-abc/banking14-intents-en-bn-banglish"
SECONDARY = "Badhon/BankChatIntent"

def main():
    print(f"Downloading {PRIMARY} ...")
    ds1 = load_dataset(PRIMARY)
    parts = []
    for split in ds1.keys():
        df = ds1[split].to_pandas()
        if "custom_intent" not in df.columns:
            raise ValueError(f"Unexpected primary columns: {df.columns.tolist()}")
        parts.append(df[["text", "custom_intent"]].rename(columns={"custom_intent":"intent"}))
    primary = pd.concat(parts, ignore_index=True)
    primary["source"] = "multilingual_banking14"

    print(f"Downloading {SECONDARY} ...")
    try:
        ds2 = load_dataset(SECONDARY)
    except Exception as exc:
        raise RuntimeError(
            "Could not load Badhon/BankChatIntent. Check the dataset page/repository ID. "
            "The dataset card currently documents Badhon/BankChatIntent and its splits."
        ) from exc

    sec_parts = []
    for split in ds2.keys():
        df = ds2[split].to_pandas()
        if not {"text", "intent"}.issubset(df.columns):
            raise ValueError(f"Unexpected secondary columns: {df.columns.tolist()}")
        sec_parts.append(df[["text", "intent"]])
    secondary = pd.concat(sec_parts, ignore_index=True)
    secondary["source"] = "bangladesh_bankchatintent"

    primary.to_csv(RAW / "primary_multilingual.csv", index=False, encoding="utf-8-sig")
    secondary.to_csv(RAW / "secondary_bankchat.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(primary):,} primary and {len(secondary):,} secondary rows to {RAW}")

if __name__ == "__main__":
    main()
