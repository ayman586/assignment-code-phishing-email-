
import json
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from config import (
    MODEL_FILE,
    METRICS_FILE,
    CLASSIFICATION_REPORT_FILE,
    ARTIFACTS_DIR,
    REPORTS_DIR,
    RANDOM_STATE,
    TEST_SIZE
)


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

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
    classes = list(model.classes_)
    phishing_index = classes.index("Phishing")

    binary_labels = (y_test == "Phishing").astype(int)

    roc_auc = roc_auc_score(
        binary_labels,
        probabilities[:, phishing_index]
    )

    category_order = ["Legitimate", "Phishing"]

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=category_order
    )

    report = classification_report(
        y_test,
        predictions,
        labels=category_order,
        target_names=category_order,
        zero_division=0,
        output_dict=True
    )

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "categories": category_order,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }

    return metrics, predictions


def train_model(data):

    if data.empty:
        raise ValueError("The dataset is empty.")

    if "email_text" not in data.columns:
        raise ValueError("The email_text column is missing.")

    if "Type" not in data.columns:
        raise ValueError("The Type column is missing.")

    data = data.dropna(subset=["Type"]).copy()

    data["email_text"] = (
        data["email_text"].fillna("").astype(str)
    )

    data = data[data["email_text"].str.strip() != ""]

    data = data[
        data["Type"].isin(["Legitimate", "Phishing"])
    ].copy()

    class_counts = data["Type"].value_counts()

    if len(class_counts) != 2 or class_counts.min() < 2:
        raise ValueError(
            "Both categories need at least two examples."
        )

    X = data["email_text"]
    y = data["Type"].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    logistic_model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                max_features=5000,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=RANDOM_STATE
            )
        )
    ])

    forest_model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                max_features=5000,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1
            )
        )
    ])

    print("\nTraining Logistic Regression...")
    logistic_model.fit(X_train, y_train)

    print("\nTraining Random Forest...")
    forest_model.fit(X_train, y_train)

    print("\nEvaluating Logistic Regression...")
    logistic_metrics, logistic_predictions = evaluate_model(
        logistic_model, X_test, y_test
    )

    print("\nEvaluating Random Forest...")
    forest_metrics, forest_predictions = evaluate_model(
        forest_model, X_test, y_test
    )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save both trained models
    joblib.dump(logistic_model, MODEL_FILE)

    forest_file = ARTIFACTS_DIR / "random_forest_model.joblib"
    joblib.dump(forest_model, forest_file)

    comparison = {
        "Logistic Regression": logistic_metrics,
        "Random Forest": forest_metrics
    }

    metrics = {
        "model": "Logistic Regression",
        "accuracy": logistic_metrics["accuracy"],
        "precision": logistic_metrics["precision"],
        "recall": logistic_metrics["recall"],
        "f1_score": logistic_metrics["f1_score"],
        "roc_auc": logistic_metrics["roc_auc"],
        "categories": logistic_metrics["categories"],
        "confusion_matrix": logistic_metrics["confusion_matrix"],
        "classification_report": logistic_metrics[
            "classification_report"
        ],
        "training_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "model_comparison": comparison
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    report = classification_report(
        y_test,
        logistic_predictions,
        labels=["Legitimate", "Phishing"],
        target_names=["Legitimate", "Phishing"],
        zero_division=0
    )

    with open(
        CLASSIFICATION_REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(report)

    comparison_file = REPORTS_DIR / "model_comparison.json"

    with open(
        comparison_file,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(comparison, file, indent=4)

    print("\nMODEL COMPARISON")

    for name, result in comparison.items():
        print(f"\n{name}")
        print(f"Accuracy:  {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall:    {result['recall']:.4f}")
        print(f"F1-score:  {result['f1_score']:.4f}")
        print(f"ROC-AUC:   {result['roc_auc']:.4f}")

    print("\nLogistic Regression classification report:")
    print(report)

    print("\nMain model saved to:", MODEL_FILE)
    print("Random Forest saved to:", forest_file)
    print("Metrics saved to:", METRICS_FILE)

    return logistic_model, metrics


def predict_email(email_subject, email_body, model=None):

    if model is None:

        if not MODEL_FILE.exists():
            raise FileNotFoundError(
                "Trained model not found. Run run_pipeline.py first."
            )

        model = joblib.load(MODEL_FILE)

    combined_text = (
        str(email_subject or "") + " " +
        str(email_body or "")
    ).strip()

    if not combined_text:
        raise ValueError(
            "Please provide an email subject or body."
        )

    prediction = model.predict([combined_text])[0]
    probabilities = model.predict_proba([combined_text])[0]

    confidence = float(max(probabilities))

    return {
        "category": str(prediction),
        "confidence": confidence
    }

