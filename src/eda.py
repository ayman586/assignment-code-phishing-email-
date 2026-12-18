import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from config import REPORTS_DIR


def perform_eda(data):

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if data.empty:
        raise ValueError("The dataset is empty.")

    if "Type" not in data.columns:
        raise ValueError("The Type column is missing.")

    plt.figure(figsize=(10, 6))

    sns.countplot(data=data, x="Type")

    plt.title("Email Category Distribution")
    plt.xlabel("Email Category")
    plt.ylabel("Number of Emails")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    plt.savefig(REPORTS_DIR / "category_distribution.png")
    plt.close()

    if "character_count" in data.columns:

        plt.figure(figsize=(10, 6))

        sns.histplot(data=data, x="character_count", bins=20)

        plt.title("Email Character Length Distribution")
        plt.xlabel("Number of Characters")
        plt.ylabel("Number of Emails")
        plt.tight_layout()

        plt.savefig(REPORTS_DIR / "email_length_distribution.png")
        plt.close()

    if "word_count" in data.columns:

        plt.figure(figsize=(10, 6))

        sns.histplot(data=data, x="word_count", bins=20)

        plt.title("Email Word Count Distribution")
        plt.xlabel("Number of Words")
        plt.ylabel("Number of Emails")
        plt.tight_layout()

        plt.savefig(REPORTS_DIR / "word_count_distribution.png")
        plt.close()

    if "url_count" in data.columns:

        plt.figure(figsize=(10, 6))

        sns.histplot(data=data, x="url_count", bins=10)

        plt.title("URLs Found in Emails")
        plt.xlabel("Number of URLs")
        plt.ylabel("Number of Emails")
        plt.tight_layout()

        plt.savefig(REPORTS_DIR / "url_distribution.png")
        plt.close()

    numeric_data = data.select_dtypes(include="number")

    if numeric_data.shape[1] >= 2:

        correlation = numeric_data.corr()

        plt.figure(figsize=(10, 7))

        sns.heatmap(
            correlation,
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )

        plt.title("Email Feature Correlation")
        plt.tight_layout()

        plt.savefig(REPORTS_DIR / "feature_correlation.png")
        plt.close()

    print("\nExploratory Data Analysis completed.")

    print("\nDataset information:")
    print("Total emails:", len(data))
    print("Total columns:", len(data.columns))

    print("\nEmail category distribution:")
    print(data["Type"].value_counts())

    if "character_count" in data.columns:
        print("\nAverage email length:")
        print(round(data["character_count"].mean(), 2), "characters")

    if "word_count" in data.columns:
        print("\nAverage word count:")
        print(round(data["word_count"].mean(), 2), "words")

    print("\nGraphs saved in:", REPORTS_DIR)

    return data

if __name__ == "__main__":

    from src.data_preprocessing import load_and_clean_data
    from src.feature_engineering import extract_features

    data = load_and_clean_data()

    features = extract_features(data)

    perform_eda(features)


