from src.data_preprocessing import load_and_clean_data
from src.feature_engineering import extract_features
from src.eda import perform_eda
from src.models import train_model
from src.clustering import perform_clustering
from src.privacy import simulate_federated_learning
def main():

    print("=" * 55)
    print("CYBERSECURE ANALYTICS")
    print("EMAIL CLASSIFICATION PIPELINE")
    print("=" * 55)

    print("\nSTEP 1: DATA PREPROCESSING")

    data = load_and_clean_data()

    print("\nSTEP 2: FEATURE ENGINEERING")

    features = extract_features(data)

    print("Email features extracted.")
    print("Feature dataset shape:", features.shape)

    # Step 3: Exploratory Data Analysis
    print("\nSTEP 3: EXPLORATORY DATA ANALYSIS")

    perform_eda(features)

    # Step 4: Train traditional machine learning model
    print("\nSTEP 4: MACHINE LEARNING MODEL TRAINING")

    model, metrics = train_model(features)

    print("\nModel accuracy:", round(metrics["accuracy"], 4))

    print("\nModel categories:")

    for category in metrics["categories"]:
        print("-", category)

    # Step 5: KMeans clustering
    print("\nSTEP 5: KMEANS CLUSTERING")

    perform_clustering(
        data,
        method="kmeans"
    )

    # Step 6: DBSCAN clustering
    print("\nSTEP 6: DBSCAN CLUSTERING")

    perform_clustering(
        data,
        method="dbscan"
    )


    # Step 7: Privacy-preserving federated learning
    print("\nSTEP 7: FEDERATED LEARNING")

    privacy_model, privacy_vectorizer, privacy_results = (
        simulate_federated_learning(data)
    )

    print("\nFederated learning results:")
    print("Accuracy:", round(privacy_results["accuracy"], 4))
    print("Precision:", round(privacy_results["precision"], 4))
    print("Recall:", round(privacy_results["recall"], 4))
    print("F1-score:", round(privacy_results["f1_score"], 4))
    # Pipeline completed
    print("\n" + "=" * 55)
    print("PIPELINE COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()

