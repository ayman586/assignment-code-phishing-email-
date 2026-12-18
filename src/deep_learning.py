import json
import re
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from config import ARTIFACTS_DIR, RANDOM_STATE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MAX_LENGTH = 100
BATCH_SIZE = 8
EMBEDDING_SIZE = 100
HIDDEN_SIZE = 64
MAX_VOCAB_SIZE = 10000

def prepare_data(data):

    if "email_text" not in data.columns:
        raise ValueError("The email_text column is missing.")

    if "Type" not in data.columns:
        raise ValueError("The Type column is missing.")

    data = data.dropna(subset=["Type"]).copy()
    data = data[data["Type"].isin(["Legitimate", "Phishing"])].copy()

    data["email_text"] = data["email_text"].fillna("").astype(str)
    data = data[data["email_text"].str.strip() != ""].copy()

    if len(data) < 4:
        raise ValueError("Not enough emails to train.")

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(data["Type"].astype(str))

    if len(label_encoder.classes_) != 2:
        raise ValueError(
            "Both Phishing and Legitimate categories are required."
        )

    class_counts = np.bincount(encoded_labels)

    if class_counts.min() < 2:
        raise ValueError("Each category needs at least two examples.")

    X_train, X_test, y_train, y_test = train_test_split(
        data["email_text"].tolist(),
        encoded_labels,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=encoded_labels
    )

    categories = label_encoder.classes_.tolist()

    return X_train, X_test, y_train, y_test, categories

def build_vocabulary(texts):

    word_counts = Counter(
        word
        for text in texts
        for word in re.findall(r"\b\w+\b", text.lower())
    )

    vocabulary = {"<PAD>": 0, "<UNK>": 1}

    for word, count in word_counts.most_common(MAX_VOCAB_SIZE - 2):
        vocabulary[word] = len(vocabulary)

    return vocabulary

def encode_text(text, vocabulary):

    words = re.findall(r"\b\w+\b", text.lower())

    word_numbers = [
        vocabulary.get(word, 1)
        for word in words
    ]

    word_numbers = word_numbers[:MAX_LENGTH]
    word_numbers += [0] * (MAX_LENGTH - len(word_numbers))

    return word_numbers

class EmailDataset(Dataset):

    def __init__(self, texts, labels, vocabulary):

        self.emails = [
            encode_text(text, vocabulary)
            for text in texts
        ]

        self.labels = labels

    def __len__(self):
        return len(self.emails)

    def __getitem__(self, index):

        email = torch.tensor(self.emails[index], dtype=torch.long)
        label = torch.tensor(int(self.labels[index]), dtype=torch.long)

        return email, label

class LSTMClassifier(nn.Module):

    def __init__(self, vocabulary_size, number_of_classes):

        super().__init__()

        self.embedding = nn.Embedding(
            vocabulary_size,
            EMBEDDING_SIZE,
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            EMBEDDING_SIZE,
            HIDDEN_SIZE,
            batch_first=True
        )

        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(HIDDEN_SIZE, number_of_classes)

    def forward(self, inputs):

        embedded = self.embedding(inputs)
        _, (hidden, _) = self.lstm(embedded)

        final_hidden = self.dropout(hidden[-1])

        return self.output(final_hidden)


class CNNClassifier(nn.Module):

    def __init__(self, vocabulary_size, number_of_classes):

        super().__init__()

        self.embedding = nn.Embedding(
            vocabulary_size,
            EMBEDDING_SIZE,
            padding_idx=0
        )

        self.conv1 = nn.Conv1d(EMBEDDING_SIZE, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(EMBEDDING_SIZE, 64, kernel_size=4, padding=2)
        self.conv3 = nn.Conv1d(EMBEDDING_SIZE, 64, kernel_size=5, padding=2)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(192, number_of_classes)

    def forward(self, inputs):

        embedded = self.embedding(inputs).permute(0, 2, 1)

        feature1 = torch.max(self.relu(self.conv1(embedded)), dim=2)[0]
        feature2 = torch.max(self.relu(self.conv2(embedded)), dim=2)[0]
        feature3 = torch.max(self.relu(self.conv3(embedded)), dim=2)[0]

        combined = torch.cat((feature1, feature2, feature3), dim=1)
        combined = self.dropout(combined)

        return self.output(combined)

def calculate_metrics(actual, predictions, probabilities, categories):

    accuracy = accuracy_score(actual, predictions)

    precision = precision_score(
        actual, predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        actual, predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        actual, predictions,
        average="macro",
        zero_division=0
    )

    phishing_index = categories.index("Phishing")

    binary_actual = (
        np.array(actual) == phishing_index
    ).astype(int)

    roc_auc = roc_auc_score(
        binary_actual,
        probabilities[:, phishing_index]
    )

    report = classification_report(
        actual,
        predictions,
        labels=list(range(len(categories))),
        target_names=categories,
        zero_division=0,
        output_dict=True
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=list(range(len(categories)))
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(roc_auc),
        "categories": categories,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "test_samples": int(len(actual))
    }

def save_metrics(metrics, filename):

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics_file = ARTIFACTS_DIR / filename

    with open(metrics_file, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    print("Metrics saved to:", metrics_file)


def train_epoch(model, train_loader, optimizer, criterion):

    model.train()
    total_loss = 0

    for emails, labels in train_loader:

        emails = emails.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(emails)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def evaluate_text_model(model, test_loader):

    model.eval()

    all_predictions = []
    all_actual = []
    all_probabilities = []

    with torch.no_grad():

        for emails, labels in test_loader:

            emails = emails.to(DEVICE)
            outputs = model(emails)

            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_actual.extend(labels.numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    return all_actual, all_predictions, np.array(all_probabilities)

def train_text_model(data, model_type, epochs):

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    X_train, X_test, y_train, y_test, categories = prepare_data(data)

    vocabulary = build_vocabulary(X_train)

    train_dataset = EmailDataset(X_train, y_train, vocabulary)
    test_dataset = EmailDataset(X_test, y_test, vocabulary)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    if model_type == "LSTM":

        model = LSTMClassifier(len(vocabulary), len(categories))
        model_filename = "lstm_model.pth"
        metrics_filename = "lstm_metrics.json"

    elif model_type == "CNN":

        model = CNNClassifier(len(vocabulary), len(categories))
        model_filename = "cnn_model.pth"
        metrics_filename = "cnn_metrics.json"

    else:
        raise ValueError("Unknown model type.")

    model = model.to(DEVICE)

    class_counts = np.bincount(y_train)
    class_weights = len(y_train) / (len(categories) * class_counts)

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    print(f"\nTraining {model_type}...")
    print("Training emails:", len(X_train))
    print("Testing emails:", len(X_test))

    for epoch in range(epochs):

        average_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Loss: {average_loss:.4f}"
        )

    all_actual, all_predictions, all_probabilities = evaluate_text_model(
        model,
        test_loader
    )

    metrics = calculate_metrics(
        all_actual,
        all_predictions,
        all_probabilities,
        categories
    )

    metrics["training_samples"] = len(X_train)
    metrics["model"] = model_type

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    model_path = ARTIFACTS_DIR / model_filename

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocabulary": vocabulary,
            "categories": categories,
            "model_type": model_type
        },
        model_path
    )

    save_metrics(metrics, metrics_filename)

    print(f"\n{model_type} Results:")
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision"], 4))
    print("Recall:", round(metrics["recall"], 4))
    print("F1-score:", round(metrics["f1_score"], 4))
    print("ROC-AUC:", round(metrics["roc_auc"], 4))

    return metrics

def train_lstm(data, epochs=5):

    return train_text_model(data, "LSTM", epochs)

def train_cnn(data, epochs=5):

    return train_text_model(data, "CNN", epochs)

class BertEmailDataset(Dataset):

    def __init__(self, texts, labels, tokenizer):

        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt"
        )

        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        item = {
            key: value[index]
            for key, value in self.encodings.items()
        }

        item["labels"] = self.labels[index]

        return item

def train_bert(data, epochs=2):

    from transformers import (
        AutoTokenizer,
        AutoModelForSequenceClassification
    )

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    X_train, X_test, y_train, y_test, categories = prepare_data(data)

    model_name = "distilbert-base-uncased"

    print("\nLoading DistilBERT...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(categories)
    )

    model = model.to(DEVICE)

    train_dataset = BertEmailDataset(X_train, y_train, tokenizer)
    test_dataset = BertEmailDataset(X_test, y_test, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=4,
        shuffle=False
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    print("\nTraining DistilBERT...")

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for batch in train_loader:

            batch = {
                key: value.to(DEVICE)
                for key, value in batch.items()
            }

            optimizer.zero_grad()

            outputs = model(**batch)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Loss: {average_loss:.4f}"
        )

    model.eval()

    all_predictions = []
    all_actual = []
    all_probabilities = []

    with torch.no_grad():

        for batch in test_loader:

            labels = batch["labels"]

            inputs = {
                key: value.to(DEVICE)
                for key, value in batch.items()
                if key != "labels"
            }

            outputs = model(**inputs)

            probabilities = torch.softmax(outputs.logits, dim=1)
            predictions = torch.argmax(outputs.logits, dim=1)

            all_predictions.extend(predictions.cpu().numpy())
            all_actual.extend(labels.numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    metrics = calculate_metrics(
        all_actual,
        all_predictions,
        np.array(all_probabilities),
        categories
    )

    metrics["training_samples"] = len(X_train)
    metrics["model"] = "DistilBERT"

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    bert_path = ARTIFACTS_DIR / "bert_model"

    model.save_pretrained(bert_path)
    tokenizer.save_pretrained(bert_path)

    save_metrics(metrics, "bert_metrics.json")

    print("\nDistilBERT Results:")
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Precision:", round(metrics["precision"], 4))
    print("Recall:", round(metrics["recall"], 4))
    print("F1-score:", round(metrics["f1_score"], 4))
    print("ROC-AUC:", round(metrics["roc_auc"], 4))

    return metrics
