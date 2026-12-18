
import pandas as pd
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import TruncatedSVD

from config import RANDOM_STATE, REPORTS_DIR, ARTIFACTS_DIR



def perform_clustering(data, method="kmeans"):

    if data.empty:
        raise ValueError("The dataset is empty.")

    if "email_text" not in data.columns:
        raise ValueError("The email_text column is missing.")

    if len(data) < 3:
        raise ValueError("At least 3 emails are required.")

    if method not in ["kmeans", "dbscan"]:
        raise ValueError("Choose either kmeans or dbscan.")

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    email_text = data["email_text"].fillna("").astype(str)

    if email_text.str.strip().eq("").all():
        raise ValueError("There is no email text to analyse.")

    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )

    text_matrix = vectorizer.fit_transform(email_text)

    if text_matrix.shape[1] < 2:
        raise ValueError("Not enough text features for clustering.")

    components = min(
        2,
        text_matrix.shape[0] - 1,
        text_matrix.shape[1] - 1
    )

    if components < 1:
        raise ValueError("Not enough data for dimensionality reduction.")

    reducer = TruncatedSVD(
        n_components=components,
        random_state=RANDOM_STATE
    )

    reduced_data = reducer.fit_transform(text_matrix)

    if components == 1:
        second_component = [0] * len(data)
        plot_data = pd.DataFrame({
            "component_1": reduced_data[:, 0],
            "component_2": second_component
        })
    else:
        plot_data = pd.DataFrame({
            "component_1": reduced_data[:, 0],
            "component_2": reduced_data[:, 1]
        })

    if method == "kmeans":

        number_of_clusters = min(5, len(data) - 1)

        model = KMeans(
            n_clusters=number_of_clusters,
            random_state=RANDOM_STATE,
            n_init=10
        )

        clusters = model.fit_predict(text_matrix)

    elif method == "dbscan":

        dbscan_components = min(
            30,
            text_matrix.shape[0] - 1,
            text_matrix.shape[1] - 1
        )

        dbscan_reducer = TruncatedSVD(
            n_components=dbscan_components,
            random_state=RANDOM_STATE
        )

        dbscan_data = dbscan_reducer.fit_transform(text_matrix)

        model = DBSCAN(
            eps=0.8,
            min_samples=3
        )

        clusters = model.fit_predict(dbscan_data)

    if "Type" in data.columns:
        actual_labels = data["Type"].fillna("Unknown").values
    else:
        actual_labels = ["Unknown"] * len(data)

    results = pd.DataFrame({
        "component_1": plot_data["component_1"],
        "component_2": plot_data["component_2"],
        "cluster": clusters,
        "actual_label": actual_labels
    })

    results_file = ARTIFACTS_DIR / f"{method}_clusters.csv"

    results.to_csv(
        results_file,
        index=False
    )

    number_of_clusters = len(set(clusters)) - (
        1 if -1 in clusters else 0
    )

    noise_points = list(clusters).count(-1)

    plt.figure(figsize=(10, 7))

    sns.scatterplot(
        data=results,
        x="component_1",
        y="component_2",
        hue="cluster",
        palette="tab10"
    )

    plt.title(f"{method.upper()} Email Clustering")
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.tight_layout()

    plot_file = REPORTS_DIR / f"{method}_clustering.png"

    plt.savefig(plot_file)
    plt.close()
    print("\nClustering completed.")
    print("Clustering method:", method)
    print("Number of clusters:", number_of_clusters)
    print("Noise points:", noise_points)
    print("Results saved to:", results_file)
    print("Plot saved to:", plot_file)

    return results


if __name__ == "__main__":

    from src.data_preprocessing import load_and_clean_data

    email_data = load_and_clean_data()

    print("\nRunning KMeans...")
    kmeans_results = perform_clustering(
        email_data,
        method="kmeans"
    )

    print("\nRunning DBSCAN...")
    dbscan_results = perform_clustering(
        email_data,
        method="dbscan"
    )



