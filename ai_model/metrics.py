
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def calculate_metrics(y_true, y_pred):

    results = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(
            y_true, y_pred, zero_division=0
        )
    }

    return results


def compare_models(original_results, optimized_results):

    print("\nMODEL PERFORMANCE COMPARISON")
    print("--------------------------------")

    metrics = ["accuracy", "precision", "recall", "f1_score"]

    for metric in metrics:

        original = original_results[metric]
        optimized = optimized_results[metric]

        difference = optimized - original

        print(f"\n{metric.upper()}")
        print("Original Model :", round(original, 4))
        print("Optimized Model:", round(optimized, 4))
        print("Improvement    :", round(difference, 4))


def save_metrics(results, filename="results/metrics_report.txt"):

    import os

    os.makedirs("results", exist_ok=True)

    with open(filename, "w") as file:

        file.write("MODEL EVALUATION REPORT\n")
        file.write("=======================\n\n")

        file.write(f"Accuracy: {results['accuracy']:.4f}\n")
        file.write(f"Precision: {results['precision']:.4f}\n")
        file.write(f"Recall: {results['recall']:.4f}\n")
        file.write(f"F1 Score: {results['f1_score']:.4f}\n\n")

        file.write("Confusion Matrix:\n")
        file.write(str(results["confusion_matrix"]))

        file.write("\n\nClassification Report:\n")
        file.write(results["classification_report"])

    print("Metrics report saved successfully!")


if __name__ == "__main__":

    # Sample data for testing the metrics module
    actual = np.array([0, 1, 2, 1, 0, 2, 1, 0])

    predicted = np.array([0, 1, 2, 0, 0, 2, 1, 1])

    results = calculate_metrics(actual, predicted)

    print("\nEvaluation Metrics")

    for key, value in results.items():
        print(f"\n{key}:")
        print(value)

    save_metrics(results)
