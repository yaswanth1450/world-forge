
import os
import tensorflow as tf
import numpy as np

# Model and dataset paths
MODEL_PATH = "ai_model/deepfake_model.keras"
TRAIN_PATH = "dataset/train"
VALIDATION_PATH = "dataset/validation"

OUTPUT_PATH = "ai_model/optimized_model.keras"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Load training dataset
train_data = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Load validation dataset
validation_data = tf.keras.utils.image_dataset_from_directory(
    VALIDATION_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

# Load existing trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Evaluate original model
print("\nOriginal Model Performance:")

original_results = model.evaluate(
    validation_data,
    verbose=1
)

print("Original loss:", original_results[0])
print("Original accuracy:", original_results[1])

# Learning rates to test
learning_rates = [0.001, 0.0001, 0.00001]

best_accuracy = -1
best_model = None
best_learning_rate = None

# Hyperparameter optimization
for lr in learning_rates:

    print(f"\nTesting learning rate: {lr}")

    # Create a fresh copy of the original model
    optimized_model = tf.keras.models.clone_model(model)

    optimized_model.set_weights(model.get_weights())

    # Compile with new learning rate
    optimized_model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=lr
        ),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    # Train using the training dataset
    optimized_model.fit(
        train_data,
        validation_data=validation_data,
        epochs=3,
        verbose=1
    )

    # Evaluate optimized model
    results = optimized_model.evaluate(
        validation_data,
        verbose=0
    )

    loss = results[0]
    accuracy = results[1]

    print("Validation loss:", loss)
    print("Validation accuracy:", accuracy)

    # Select best model
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = optimized_model
        best_learning_rate = lr

# Save optimized model
if best_model is not None:

    os.makedirs("ai_model", exist_ok=True)

    best_model.save(OUTPUT_PATH)

    print("\nOptimization completed!")

    print("Best learning rate:", best_learning_rate)
    print("Best validation accuracy:", best_accuracy)

    print("Optimized model saved at:", OUTPUT_PATH)
