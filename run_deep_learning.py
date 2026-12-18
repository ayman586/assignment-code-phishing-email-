
import pandas as pd

from config import PROCESSED_FILE
from src.deep_learning import train_bert, train_lstm, train_cnn


# --------------------------------------------------
# LOAD PROCESSED DATA
# --------------------------------------------------

def load_data():

    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(
            "Processed dataset not found. "
            "Run python run_pipeline.py first."
        )

    data = pd.read_csv(PROCESSED_FILE)

    if len(data) < 20:
        raise ValueError(
            "At least 20 labelled emails are recommended "
            "for this demonstration."
        )

    return data


# --------------------------------------------------
# DISPLAY MODEL RESULTS
# --------------------------------------------------

def display_results(model_name, results):

    print(f"\n{model_name} Results")
    print("-" * 40)

    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1-score:  {results['f1_score']:.4f}")


# --------------------------------------------------
# MAIN DEEP LEARNING PIPELINE
# --------------------------------------------------

def main():

    print("=" * 55)
    print("CYBERSECURE ANALYTICS")
    print("DEEP LEARNING PIPELINE")
    print("=" * 55)

    # Step 1: Load the processed dataset
    print("\nSTEP 1: LOADING DATA")

    data = load_data()

    print(f"Number of emails: {len(data)}")

    # Step 2: Train LSTM
    print("\nSTEP 2: TRAINING LSTM")

    lstm_results = train_lstm(
        data,
        epochs=5
    )

    display_results("LSTM", lstm_results)

    # Step 3: Train CNN
    print("\nSTEP 3: TRAINING CNN")

    cnn_results = train_cnn(
        data,
        epochs=5
    )

    display_results("CNN", cnn_results)

    # Step 4: Train DistilBERT
    print("\nSTEP 4: TRAINING DISTILBERT")

    bert_results = train_bert(
        data,
        epochs=2
    )

    display_results("DistilBERT", bert_results)

    # Step 5: Complete
    print("\n" + "=" * 55)
    print("DEEP LEARNING PIPELINE COMPLETED")
    print("=" * 55)

    print("\nSaved model results:")
    print("- LSTM")
    print("- CNN")
    print("- DistilBERT")


if __name__ == "__main__":
    main()

