import json
import re
from pathlib import Path
import pandas as pd

# Project structure:
ROOT = Path(__file__).parent
RAW  = ROOT / "data" / "raw"
OUT  = ROOT / "data" / "emails.csv"
META = ROOT / "data" / "emails_meta.json"

RANDOM_STATE = 42 # Locks Randomness for reproducibility. Please change if you want a different random sample of ham emails.
MIN_BODY_CHARS = 50 # Filters out bad emails with very short bodies, which are unlikely to be useful for training. Adjust as needed.
MAX_BODY_CHARS = 8000 # Filters out very long emails, which may be outliers or cause memory issues. Adjust as needed.

def normalise(text):
    if not isinstance(text, str):
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text).strip() # Normalize newlines and trim whitespace
    return text[:MAX_BODY_CHARS]


def load_scam():
    df = pd.read_csv(RAW / "Nigerian_Fraud.csv", on_bad_lines="skip", low_memory=False)[["body"]].copy()
    df["body"] = df["body"].map(normalise)
    df = df[df["body"].str.len() >= MIN_BODY_CHARS]
    df["label"] = "spam"
    return df


def load_ham(n_target):
    df = pd.read_csv(RAW / "CEAS_08.csv", on_bad_lines="skip", low_memory=False)
    df = df[df["label"] == 0][["body"]].copy()  # ham only -- discard CEAS dataset spam
    df["body"] = df["body"].map(normalise)
    df = df[df["body"].str.len() >= MIN_BODY_CHARS]
    df = df.drop_duplicates(subset="body")
    df = df.sample(n=min(n_target, len(df)), random_state=RANDOM_STATE)
    df["label"] = "ham"
    return df


def main():
    scam = load_scam()
    ham  = load_ham(len(scam))  # 50%/50% ham/spam

    df = pd.concat([scam, ham], ignore_index=True)
    df = df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    df[["body", "label"]].to_csv(OUT, index=False, encoding="utf-8")

    meta = {
        "n_total": len(df),
        "n_spam":  int((df["label"] == "spam").sum()),
        "n_ham":   int((df["label"] == "ham").sum()),
        "sources": {
            "spam": "Nigerian_Fraud.csv (CLAIR / rokibulroni mirror)",
            "ham":  "CEAS_08.csv label==0 (rokibulroni mirror)",
        },
        "random_state": RANDOM_STATE,
    }
    META.write_text(json.dumps(meta, indent=2))
    print(f"Wrote {len(df)} emails -> {OUT}")
    print(f"  spam: {meta['n_spam']}")
    print(f"  ham : {meta['n_ham']}")


if __name__ == "__main__":
    main()
