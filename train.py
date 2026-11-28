
import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

# -------------------------------
# 1. Basic Configuration
# -------------------------------

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64

tf.keras.utils.set_random_seed(SEED)

print("Loading CIFAR-10 dataset...")

# -------------------------------
# 2. Load Dataset
# -------------------------------

(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.cifar10.load_data()
)

class_names = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

y_train = y_train.flatten()
y_test = y_test.flatten()

# Normalize images between 0 and 1
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)

# -------------------------------
# 3. Data Augmentation
# -------------------------------

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
], name="data_augmentation")

# -------------------------------
# 4. Build CNN Model
# -------------------------------

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(32, 32, 3)),

    data_augmentation,

    # First Convolution Block
    tf.keras.layers.Conv2D(
        32, (3, 3), padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Second Convolution Block
    tf.keras.layers.Conv2D(
        64, (3, 3), padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Third Convolution Block
    tf.keras.layers.Conv2D(
        128, (3, 3), padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    tf.keras.layers.MaxPooling2D((2, 2)),

    # Fully Connected Layers
    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(128, activation="relu"),

    tf.keras.layers.Dropout(0.5),

    # Output Layer: 10 Classes
    tf.keras.layers.Dense(10, activation="softmax")
])

# -------------------------------
# 5. Compile Model
# -------------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------
# 6. Early Stopping
# -------------------------------

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=4,
    restore_best_weights=True,
    start_from_epoch=10
)

# -------------------------------
# 7. Train Model
# -------------------------------

print("\nStarting CNN Training...")

history = model.fit(
    x_train,
    y_train,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    validation_split=0.1,
    callbacks=[early_stopping],
    verbose=1
)

# -------------------------------
# 8. Evaluate Model
# -------------------------------

print("\nEvaluating Model...")

test_loss, test_accuracy = model.evaluate(
    x_test, y_test, verbose=1
)

print("\nTest Accuracy:", round(test_accuracy * 100, 2), "%")
print("Test Loss:", round(test_loss, 4))

# -------------------------------
# 9. Predictions
# -------------------------------

predictions = model.predict(x_test, verbose=1)

y_pred = np.argmax(predictions, axis=1)

# -------------------------------
# 10. Classification Report
# -------------------------------

print("\nClassification Report:\n")

print(classification_report(
    y_test,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# -------------------------------
# 11. Confusion Matrix
# -------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.title("CNN Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.show()

# -------------------------------
# 12. Training Accuracy Graph
# -------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.savefig("accuracy_graph.png")
plt.show()

# -------------------------------
# 13. Training Loss Graph
# -------------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.savefig("loss_graph.png")
plt.show()

# -------------------------------
# 14. Save Trained Model
# -------------------------------

model.save("cnn_image_classifier.keras")

print("\nModel saved successfully!")
print("All evaluation graphs generated.")
print("CNN Image Classification Completed!")
