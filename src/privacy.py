
import json
import copy
import numpy as np
import pandas as pd
import joblib

from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from config import RANDOM_STATE, ARTIFACTS_DIR


NUMBER_OF_CLIENTS = 3
LOCAL_EPOCHS = 3
NUMBER_OF_FEATURES = 3000


def simulate_federated_learning(
    data,
    number_of_clients=NUMBER_OF_CLIENTS
):

    print("\nStarting Federated Learning Simulation")

    if "email_text" not in data.columns:
        raise ValueError("The email_text column is missing.")

    if "Type" not in data.columns:
        raise ValueError("The Type column is missing.")

    if number_of_clients < 2:
        raise ValueError("At least two clients are required.")

    data = data.dropna(subset=["Type"]).copy()

    data["email_text"] = (
        data["email_text"].fillna("").astype(str)
    )

    data = data[data["email_text"].str.strip() != ""]

    data = data[
        data["Type"].isin(["Legitimate", "Phishing"])
    ].copy()

    X = data["email_text"].to_numpy()
    y = data["Type"].astype(str).to_numpy()

    categories, category_counts = np.unique(
        y, return_counts=True
    )

    if len(categories) != 2 or category_counts.min() < 2:
        raise ValueError(
            "Both categories need at least two examples."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y
    )

    vectorizer = HashingVectorizer(
        n_features=NUMBER_OF_FEATURES,
        alternate_sign=False,
        stop_words="english"
    )

    X_train_vectorized = vectorizer.transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    print("Training emails:", len(X_train))
    print("Testing emails:", len(X_test))
    print("Number of clients:", number_of_clients)

    # Divide the training data between clients
    random_generator = np.random.RandomState(RANDOM_STATE)

    shuffled_indices = random_generator.permutation(
        len(X_train)
    )

    client_indices = np.array_split(
        shuffled_indices,
        number_of_clients
    )

    client_indices = [
        indices for indices in client_indices
        if len(indices) > 0
    ]

    print("\nClient data distribution:")

    for number, indices in enumerate(client_indices):
        print(
            f"Client {number + 1}: {len(indices)} emails"
        )

    # Create and initialise the global model
    global_model = SGDClassifier(
        loss="log_loss",
        learning_rate="constant",
        eta0=0.01,
        random_state=RANDOM_STATE
    )

    global_model.partial_fit(
        X_train_vectorized[:1],
        y_train[:1],
        classes=categories
    )

    local_models = []

    print("\nTraining local client models...")

    for number, indices in enumerate(client_indices):

        client_model = copy.deepcopy(global_model)

        client_X = X_train_vectorized[indices]
        client_y = y_train[indices]

        for epoch in range(LOCAL_EPOCHS):
            client_model.partial_fit(
                client_X,
                client_y,
                classes=categories
            )

        local_models.append(client_model)

        print(f"Client {number + 1} completed training.")

    # Federated averaging
    print("\nAggregating client models...")

    total_emails = sum(
        len(indices) for indices in client_indices
    )

    averaged_coefficients = np.zeros_like(
        global_model.coef_
    )

    averaged_intercepts = np.zeros_like(
        global_model.intercept_
    )

    for client_model, indices in zip(
        local_models, client_indices
    ):

        weight = len(indices) / total_emails

        averaged_coefficients += (
            client_model.coef_ * weight
        )

        averaged_intercepts += (
            client_model.intercept_ * weight
        )

    global_model.coef_ = averaged_coefficients
    global_model.intercept_ = averaged_intercepts

    # Evaluate the global model
    predictions = global_model.predict(X_test_vectorized)

    decision_scores = global_model.decision_function(
        X_test_vectorized
    )

    # The positive class is Phishing
    phishing_index = list(global_model.classes_).index(
        "Phishing"
    )

    if phishing_index == 1:
        phishing_scores = decision_scores
    else:
        phishing_scores = -decision_scores

    binary_labels = (y_test == "Phishing").astype(int)

    roc_auc = roc_auc_score(
        binary_labels,
        phishing_scores
    )

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        average="macro", zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        average="macro", zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        average="macro", zero_division=0
    )

    category_order = ["Legitimate", "Phishing"]

    report = classification_report(
        y_test,
        predictions,
        labels=category_order,
        target_names=category_order,
        zero_division=0,
        output_dict=True
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=category_order
    )

    metrics = {
        "model": "Federated Learning Simulation",
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "categories": category_order,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "number_of_clients": int(len(client_indices)),
        "local_epochs": LOCAL_EPOCHS,
        "privacy_method": "Simulated Federated Averaging",
        "differential_privacy": False,
        "secure_aggregation": False
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    model_file = ARTIFACTS_DIR / "federated_model.joblib"

    joblib.dump(
        {
            "model": global_model,
            "vectorizer": vectorizer,
            "categories": category_order
        },
        model_file
    )

    metrics_file = ARTIFACTS_DIR / "federated_metrics.json"

    with open(metrics_file, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Save predictions without storing email content
    predictions_file = (
        ARTIFACTS_DIR / "federated_predictions.csv"
    )

    prediction_data = pd.DataFrame({
        "actual_category": y_test,
        "predicted_category": predictions
    })

    prediction_data.to_csv(
        predictions_file,
        index=False
    )

    print("\nFederated Learning Results")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=category_order,
            target_names=category_order,
            zero_division=0
        )
    )

    print("\nGlobal model saved to:", model_file)
    print("Metrics saved to:", metrics_file)

    return global_model, vectorizer, metrics


if __name__ == "__main__":

    from src.data_preprocessing import load_and_clean_data

    email_data = load_and_clean_data()

    simulate_federated_learning(email_data)

