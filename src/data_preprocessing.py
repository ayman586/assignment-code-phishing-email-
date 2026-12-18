
import pandas as pd
import re

from config import RAW_DATA_DIR, PROCESSED_FILE, PROCESSED_DATA_DIR


DATASET_FILE = RAW_DATA_DIR / "CEAS_08.csv"


def clean_text(text):
    """Clean email text."""

    if pd.isna(text):
        return ""

    text = str(text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def extract_sender_domain(sender):
    """Extract the domain without retaining the full email address."""

    if pd.isna(sender):
        return "unknown"

    match = re.search(
        r"@([A-Za-z0-9.-]+\.[A-Za-z]{2,})",
        str(sender).lower()
    )

    if match:
        return match.group(1)

    return "unknown"


def load_and_clean_data():

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    data = pd.read_csv(DATASET_FILE)

    required_columns = [
        "sender", "receiver", "date",
        "subject", "body", "label", "urls"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Dataset is missing columns: {missing_columns}"
        )

    data = data[required_columns].copy()

    data["sender_domain"] = data["sender"].apply(
        extract_sender_domain
    )

    data["subject"] = data["subject"].apply(clean_text)
    data["body"] = data["body"].apply(clean_text)

    data["label"] = pd.to_numeric(
        data["label"], errors="coerce"
    )

    data = data.dropna(subset=["label"]).copy()

    data = data[data["label"].isin([0, 1])].copy()
    data["label"] = data["label"].astype(int)

    data["Type"] = data["label"].map({
        0: "Legitimate",
        1: "Phishing"
    })

    data["email_text"] = (
        data["subject"] + " " + data["body"]
    ).str.strip()

    data = data[data["email_text"] != ""].copy()

    data["urls"] = pd.to_numeric(
        data["urls"], errors="coerce"
    ).fillna(0).clip(lower=0)

    data["urls"] = data["urls"].astype(int)

    data = data.drop_duplicates(
        subset=["email_text", "label"]
    ).copy()


    data = data.drop(
        columns=["sender", "receiver"]
    )

    if data["Type"].nunique() != 2:
        raise ValueError(
            "Both Phishing and Legitimate emails are required."
        )

    PROCESSED_DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    data.to_csv(PROCESSED_FILE, index=False)

    print("\nData preprocessing completed.")
    print("Total emails:", len(data))

    print("\nCategory distribution:")
    print(data["Type"].value_counts())

    print("\nCleaned dataset saved to:", PROCESSED_FILE)

    return data


if __name__ == "__main__":
    load_and_clean_data()
