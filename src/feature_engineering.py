
import re
import pandas as pd


URGENT_WORDS = [
    "urgent", "immediately", "verify", "suspended",
    "account", "password", "payment", "click",
    "confirm", "security", "limited time",
    "winner", "congratulations"
]


def count_uppercase(text):

    count = 0

    for character in text:
        if character.isupper():
            count += 1

    return count


def count_urls(text):

    urls = re.findall(
        r"https?://|www\.",
        text,
        flags=re.I
    )

    return len(urls)


def count_email_addresses(text):

    pattern = (
        r"\b[A-Za-z0-9._%+-]+@"
        r"[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    )

    addresses = re.findall(pattern, text)

    return len(addresses)


def count_urgent_words(text):

    count = 0

    for word in URGENT_WORDS:

        matches = re.findall(
            r"\b" + re.escape(word) + r"\b",
            text,
            flags=re.I
        )

        count += len(matches)

    return count


def extract_features(data):

    features = data.copy()

    if "email_text" not in features.columns:
        raise ValueError("The email_text column is missing.")

    text = features["email_text"].fillna("").astype(str)

    features["character_count"] = text.str.len()

    features["word_count"] = text.apply(
        lambda value: len(value.split())
    )

    features["uppercase_count"] = text.apply(
        count_uppercase
    )

    features["uppercase_ratio"] = (
        features["uppercase_count"]
        / features["character_count"].replace(0, 1)
    )


    features["subject_length"] = (
        features["subject"].fillna("").astype(str).str.len()
    )

    if "sender_domain" not in features.columns:
        features["sender_domain"] = "unknown"

    if "urls" in features.columns:
        features["url_count"] = pd.to_numeric(
            features["urls"], errors="coerce"
        ).fillna(0)
    else:
        features["url_count"] = text.apply(count_urls)

    features["email_address_count"] = text.apply(
        count_email_addresses
    )

    features["exclamation_count"] = text.str.count("!")

    features["question_count"] = text.str.count(r"\?")

    features["urgent_word_count"] = text.apply(
        count_urgent_words
    )

    return features


if __name__ == "__main__":

    from src.data_preprocessing import load_and_clean_data

    data = load_and_clean_data()
    result = extract_features(data)

    print("\nExtracted features:")
    print(result.head())

    print("\nFeature dataset shape:")
    print(result.shape)

