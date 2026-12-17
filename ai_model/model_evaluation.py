
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Model and dataset paths
MODEL_PATH = "ai_model/deepfake_model.keras"
TEST_DATASET = "dataset/test"

RESULT_FOLDER = "results"
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Load test dataset
test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DATASET,
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

# Get actual labels
y_true = np.concatenate([
    labels.numpy() for images, labels in test_data
])

# Get model predictions
predictions = model.predict(test_data)

# Convert predictions into class labels
if predictions.ndim == 1 or predictions.shape[-1] == 1:
    y_pred = (predictions.reshape(-1) >= 0.5).astype(int)
else:
    y_pred = np.argmax(predictions, axis=1)

# Calculate evaluation metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print("\nMODEL EVALUATION RESULTS")
print("------------------------")

print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)

# Classification report
report = classification_report(
    y_true,
    y_pred,
    target_names=test_data.class_names,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# Save evaluation report
with open(
    os.path.join(RESULT_FOLDER, "evaluation_report.txt"),
    "w"
) as file:
    file.write("MODEL EVALUATION RESULTS\n")
    file.write(f"Accuracy: {accuracy:.4f}\n")
    file.write(f"Precision: {precision:.4f}\n")
    file.write(f"Recall: {recall:.4f}\n")
    file.write(f"F1 Score: {f1:.4f}\n\n")
    file.write(report)

# Generate confusion matrix
cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=test_data.class_names,
    yticklabels=test_data.class_names
)

plt.xlabel("Predicted Labels")
plt.ylabel("Actual Labels")
plt.title("DeepFake Detection Confusion Matrix")

plt.savefig(
    os.path.join(RESULT_FOLDER, "confusion_matrix.png")
)

plt.show()

print("\nEvaluation completed successfully!")
