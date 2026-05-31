import csv
import re
import string
from pathlib import Path

# Regular expressions for cleaning and feature extraction
URL_RE    = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE  = re.compile(r"\S+@\S+\.\S+")
NUMBER_RE = re.compile(r"\b\d[\d,.\s]*\b")
WS_RE     = re.compile(r"\s+")
NON_ALPHA = re.compile(rf"[{re.escape(string.punctuation)}]")

# Common English stopwords, which may be removed from the text to focus on more meaningful words
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "to", "of", "in", "on", "for", "with", "as", "at", "by", "from", "this",
    "that", "these", "those", "it", "its", "i", "you", "he", "she", "we",
    "they", "me", "him", "her", "us", "them", "my", "your", "his", "our",
    "their", "so", "not", "no", "yes", "will", "would", "can", "could",
    "should", "may", "might", "than", "then", "there", "here", "what",
    "which", "who", "whom", "how", "when", "where", "why",
}

# Keywords that may indicate a scam email, based on common patterns in scam messages
SCAM_KEYWORDS = [
    "beneficiary", "next of kin", "deceased", "widow", "inheritance",
    "transfer", "transaction", "confidential", "urgent", "lottery",
    "winner", "claim", "fund", "million", "dollars", "usd", "eur",
    "account", "bank", "minister", "barrister", "prince", "princess",
    "god bless", "almighty", "blessing", "compensation", "remittance",
    "fee", "tax clearance", "central bank", "consignment", "offshore",
]

# Words that may indicate urgency or pressure to act quickly
URGENCY_WORDS = [
    "urgent", "immediately", "asap", "quickly", "right away",
    "as soon as possible", "without delay", "time is of the essence",
]

# Money patterns: currency symbols + numbers, or numbers + money words
MONEY_RE = re.compile(
    r"(?:\$|€|£|usd|eur|gbp)\s?\d[\d,.\s]*|\b\d[\d,.\s]*\s?(?:million|thousand|dollars|euros|pounds)\b",
    re.IGNORECASE,
)

# Phrases that may indicate a request for personal information
PERSONAL_INFO_PHRASES = [
    "full name", "your name", "phone number", "telephone", "bank account",
    "account number", "passport", "id card", "address", "occupation",
]


def clean_text(body, remove_stopwords=True):
    if not isinstance(body, str): # Handle non-string inputs
        return ""
    # Basic cleaning: lowercase, replace URLs/emails/numbers, remove punctuation, normalize whitespace
    text = body.lower()
    text = URL_RE.sub(" <url> ", text)
    text = EMAIL_RE.sub(" <email> ", text)
    text = NUMBER_RE.sub(" <num> ", text)
    text = NON_ALPHA.sub(" ", text)
    text = WS_RE.sub(" ", text).strip()
    # Optionally remove stopwords and very short tokens
    if remove_stopwords:
        text = " ".join(t for t in text.split() if t not in STOPWORDS and len(t) > 1)
    return text

# Extract hand-crafted features from the email body, which may help in distinguishing spam from ham
def extract_handcrafted(body):
    # If the body is not a valid string, return default feature values
    if not isinstance(body, str) or not body.strip():
        return {
            "char_len": 0, "word_len": 0, "uppercase_ratio": 0.0,
            "exclamation_count": 0, "money_mentions": 0,
            "scam_keyword_hits": 0, "urgency_hits": 0,
            "url_count": 0, "email_count": 0, "asks_personal_info": 0,
        }
    
    lower = body.lower()
    # Count alphabetic characters and uppercase letters to calculate the uppercase ratio
    n_alpha = sum(1 for c in body if c.isalpha())
    n_upper = sum(1 for c in body if c.isupper())

    # Calculate various features such as character length, word length, uppercase ratio, counts of exclamation marks,
    return {
        "char_len":          len(body),
        "word_len":          max(len(body.split()), 1),
        "uppercase_ratio":   round(n_upper / n_alpha, 4) if n_alpha else 0.0,
        "exclamation_count": body.count("!"),
        "money_mentions":    len(MONEY_RE.findall(body)),
        "scam_keyword_hits": sum(lower.count(k) for k in SCAM_KEYWORDS),
        "urgency_hits":      sum(lower.count(w) for w in URGENCY_WORDS),
        "url_count":         len(URL_RE.findall(body)),
        "email_count":       len(EMAIL_RE.findall(body)),
        "asks_personal_info": int(any(p in lower for p in PERSONAL_INFO_PHRASES)),
    }


def load_dataset(csv_path):
    with open(csv_path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def preprocess_dataset(csv_path):
    rows = load_dataset(csv_path)
    return [
        {"body": r["body"], "label": r["label"],
         "clean": clean_text(r["body"]), **extract_handcrafted(r["body"])}
        for r in rows
    ]


def main():
    csv_path = Path(__file__).parent / "data" / "emails.csv"
    rows = preprocess_dataset(csv_path)
    print(f"Loaded {len(rows)} rows from {csv_path}\n")

    by_label = {"spam": [], "ham": []}
    for r in rows:
        by_label[r["label"]].append(r)

    feature_keys = [k for k in rows[0] if k not in ("body", "label", "clean")]
    print("Average hand-crafted features by class:")
    print(f"{'feature':<22}{'spam':>12}{'ham':>12}")
    for k in feature_keys:
        s = sum(r[k] for r in by_label["spam"]) / len(by_label["spam"])
        h = sum(r[k] for r in by_label["ham"])  / len(by_label["ham"])
        print(f"{k:<22}{s:>12.3f}{h:>12.3f}")


if __name__ == "__main__":
    main()
