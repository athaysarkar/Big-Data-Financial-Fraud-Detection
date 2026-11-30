
import json
import time
import duckdb
import numpy as np

from pathlib import Path

# ==========================================
# 1. Project Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    ROOT / "models" /
    "final_weighted_random_forest.json"
)

DATA_PATH = (
    ROOT / "data" / "features" /
    "final_pre_transaction_features.parquet"
)

assert MODEL_PATH.exists(), "Saved model not found!"
# Use the lightweight demo dataset when
# the full feature dataset is unavailable.

if not DATA_PATH.exists():

    DATA_PATH = (
        ROOT / "data" / "demo" /
        "demo_transactions.parquet"
    )

assert DATA_PATH.exists(), "Demo dataset not found!"

# ==========================================
# 2. Load Saved Model
# ==========================================

model = json.loads(
    MODEL_PATH.read_text(encoding="utf-8")
)

THRESHOLD = float(model["optimal_threshold"])

assert len(model["trees"]) == 20
assert len(model["feature_names"]) == 19

# ==========================================
# 3. Decision Tree Prediction
# ==========================================

def predict_tree(node, features):

    while node["type"] != "leaf":

        value = features[
            node["feature_index"]
        ]

        if node["split_type"] == "continuous":

            go_left = value <= node["threshold"]

        else:

            go_left = (
                value in node["left_categories"]
            )

        node = (
            node["left"] if go_left
            else node["right"]
        )

    counts = np.asarray(
        node["class_counts"],
        dtype=float
    )

    total = counts.sum()

    if total > 0:
        return counts / total

    return np.zeros_like(counts)

# ==========================================
# 4. Random Forest Prediction
# ==========================================

def predict_transaction(record):

    labels = model["transaction_type_labels"]

    transaction_type = record["type"]

    type_index = (
        labels.index(transaction_type)
        if transaction_type in labels
        else len(labels)
    )

    features = [

        float(type_index)
        if feature == "type_index"
        else float(record[feature])

        for feature in model["feature_names"]
    ]

    probabilities = np.sum([

        predict_tree(tree, features)

        for tree in model["trees"]

    ], axis=0)

    assert probabilities.sum() > 0

    probabilities /= probabilities.sum()

    fraud_score = float(probabilities[1])

    prediction = int(
        fraud_score >= THRESHOLD
    )

    return fraud_score, prediction

# ==========================================
# 5. Load Demonstration Transactions
# ==========================================

def load_transactions(label, limit=1):

    con = duckdb.connect(":memory:")

    try:

        con.execute("SET memory_limit = '2GB'")
        con.execute("SET threads = 2")

        query = """
            SELECT *
            FROM read_parquet(?)

            WHERE step BETWEEN 595 AND 743
              AND isFraud = ?

            ORDER BY hash(
                step,
                type,
                amount,
                oldbalanceOrg,
                oldbalanceDest
            )

            LIMIT ?
        """

        result = con.execute(
            query,
            [DATA_PATH.as_posix(), label, limit]
        ).df()

        return result.to_dict("records")

    finally:

        con.close()

# ==========================================
# 6. Display Prediction Result
# ==========================================

def display_prediction(record, number=1):

    start = time.perf_counter()

    score, prediction = predict_transaction(
        record
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    actual = int(record["isFraud"])

    predicted_label = (
        "FRAUD ALERT"
        if prediction == 1
        else "LEGITIMATE"
    )

    actual_label = (
        "FRAUD"
        if actual == 1
        else "LEGITIMATE"
    )

    print("\n" + "=" * 60)

    print("TRANSACTION:", number)

    print("=" * 60)

    print("Transaction Step:", record["step"])

    print("Transaction Type:", record["type"])

    print(
        "Transaction Amount:",
        f'{record["amount"]:,.2f}'
    )

    print(
        "Origin Balance:",
        f'{record["oldbalanceOrg"]:,.2f}'
    )

    print(
        "Sender Velocity (24h):",
        record["velocity_24h"]
    )

    print(
        "Receiver Velocity (24h):",
        record["receiver_velocity_24h"]
    )

    print("\nMODEL PREDICTION")

    print(
        "Fraud Score:",
        f"{score:.6f}"
    )

    print("Decision Threshold:", THRESHOLD)

    print("Predicted Class:", predicted_label)

    print("Actual Class:", actual_label)

    print(
        "Result:",
        "CORRECT" if prediction == actual
        else "INCORRECT"
    )

    print(
        "Inference Time:",
        f"{elapsed:.3f} milliseconds"
    )

    return int(prediction == actual)

# ==========================================
# 7. Interactive Demonstration
# ==========================================

def main():

    print("=" * 60)

    print("FINANCIAL FRAUD DETECTION SYSTEM")

    print("=" * 60)

    print("Model: Weighted Random Forest")
    print("Decision Trees:", len(model["trees"]))
    print("Input Features:", len(model["feature_names"]))
    print("Decision Threshold:", THRESHOLD)

    print("Saved Model: LOADED")
    print("Model Retraining: NOT REQUIRED")

    while True:

        print("\n" + "-" * 60)

        print("1. Test Legitimate Transaction")
        print("2. Test Fraudulent Transaction")
        print("3. Mixed Transaction Batch")
        print("4. Exit")

        choice = input(
            "\nSelect an option (1-4): "
        ).strip()

        if choice == "1":

            records = load_transactions(0, 1)

        elif choice == "2":

            records = load_transactions(1, 1)

        elif choice == "3":

            records = (
                load_transactions(0, 5) +
                load_transactions(1, 5)
            )

        elif choice == "4":

            print("Demonstration Completed.")
            break

        else:

            print("Invalid option. Try again.")
            continue

        if not records:

            print("No transactions found.")
            continue

        correct = 0

        for i, record in enumerate(records, 1):

            correct += display_prediction(
                record, i
            )

        print("\n" + "=" * 60)

        print("DEMONSTRATION SUMMARY")

        print("=" * 60)

        print("Transactions Tested:", len(records))

        print("Correct Predictions:", correct)

        print(
            "Incorrect Predictions:",
            len(records) - correct
        )

        print(
            "Note: Class-selected demonstration samples;"
            " not an independent performance evaluation."
        )


if __name__ == "__main__":
    main()
