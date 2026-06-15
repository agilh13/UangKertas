import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet import preprocess_input


IMG_SIZE = (224, 224)
BATCH_SIZE = 16


def build_model(num_classes):
    data_augmentation = tf.keras.Sequential([
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
        layers.RandomTranslation(0.05, 0.05),
    ])

    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = preprocess_input(x)

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs)
    return model, base_model


def plot_history(history_1, history_2, result_path):
    acc = history_1.history["accuracy"] + history_2.history["accuracy"]
    val_acc = history_1.history["val_accuracy"] + history_2.history["val_accuracy"]
    loss = history_1.history["loss"] + history_2.history["loss"]
    val_loss = history_1.history["val_loss"] + history_2.history["val_loss"]

    plt.figure()
    plt.plot(acc, label="Training Accuracy")
    plt.plot(val_acc, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Training and Validation Accuracy")
    plt.savefig(result_path / "accuracy_plot.png")
    plt.close()

    plt.figure()
    plt.plot(loss, label="Training Loss")
    plt.plot(val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Training and Validation Loss")
    plt.savefig(result_path / "loss_plot.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--fine_tune_epochs", type=int, default=3)
    args = parser.parse_args()

    Path("models").mkdir(exist_ok=True)
    result_path = Path("results") / args.model_name
    result_path.mkdir(parents=True, exist_ok=True)

    train_dir = Path(args.data_dir) / "train"
    val_dir = Path(args.data_dir) / "val"

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="categorical"
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    print("Kelas terdeteksi:", class_names)

    train_ds = train_ds.shuffle(1000).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    model, base_model = build_model(num_classes)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=f"models/{args.model_name}_best.keras",
            monitor="val_accuracy",
            save_best_only=True
        )
    ]

    print("\nTraining tahap 1: Feature Extraction")
    history_1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks
    )

    print("\nTraining tahap 2: Fine Tuning")
    base_model.trainable = True

    for layer in base_model.layers[:-30]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    history_2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.fine_tune_epochs,
        callbacks=callbacks
    )

    model_path = f"models/{args.model_name}.keras"
    class_path = f"models/{args.model_name}_classes.json"

    model.save(model_path)

    with open(class_path, "w") as file:
        json.dump(class_names, file)

    plot_history(history_1, history_2, result_path)

    print("\nTraining selesai.")
    print(f"Model disimpan di: {model_path}")
    print(f"File kelas disimpan di: {class_path}")
    print(f"Grafik training disimpan di: {result_path}")


if __name__ == "__main__":
    main()
