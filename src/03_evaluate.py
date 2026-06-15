import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


IMG_SIZE = (224, 224)
BATCH_SIZE = 16


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--class_json", type=str, required=True)
    parser.add_argument("--result_dir", type=str, required=True)
    args = parser.parse_args()

    result_dir = Path(args.result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    test_dir = Path(args.data_dir) / "test"

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        shuffle=False
    )

    model = tf.keras.models.load_model(args.model_path)

    with open(args.class_json, "r") as file:
        class_names = json.load(file)

    loss, accuracy = model.evaluate(test_ds)

    y_true = []
    y_pred = []

    for images, labels in test_ds:
        predictions = model.predict(images)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(predictions, axis=1))

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4
    )

    print("\nHASIL EVALUASI")
    print(f"Test Loss     : {loss:.4f}")
    print(f"Test Accuracy : {accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    with open(result_dir / "classification_report.txt", "w") as file:
        file.write("HASIL EVALUASI MODEL\n")
        file.write(f"Test Loss     : {loss:.4f}\n")
        file.write(f"Test Accuracy : {accuracy:.4f}\n\n")
        file.write("Classification Report:\n")
        file.write(report)

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )
    disp.plot(ax=ax, xticks_rotation=45)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(result_dir / "confusion_matrix.png")
    plt.close()

    print(f"\nFile evaluasi tersimpan di: {result_dir}")
    print("File yang dibuat:")
    print("- classification_report.txt")
    print("- confusion_matrix.png")


if __name__ == "__main__":
    main()
