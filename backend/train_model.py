import random
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from tensorflow.keras import layers, models


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "trained_model"
REPORTS_DIR = BASE_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = MODEL_DIR / "age_gender_model.keras"

IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 1
RANDOM_STATE = 42

MAX_IMAGES = None
# None = use every valid image found in the selected dataset folder.


def parse_utkface_filename(file_path: Path) -> Tuple[int, int] | None:
    try:
        parts = file_path.name.split("_")

        if len(parts) < 2:
            return None

        age = int(parts[0])
        gender = int(parts[1])

        if age < 1 or age > 100:
            return None

        if gender not in [0, 1]:
            return None

        return age, gender

    except Exception:
        return None


def count_valid_images(folder: Path) -> int:
    if not folder.exists():
        return 0

    count = 0

    for extension in ["*.jpg", "*.jpeg", "*.png"]:
        for image_path in folder.rglob(extension):
            if parse_utkface_filename(image_path) is not None:
                count += 1

    return count


def find_best_dataset_folder() -> Path:
    possible_folders = [
        DATASET_DIR / "utkface_aligned_cropped" / "UTKFace",
        DATASET_DIR / "UTKFace",
        DATASET_DIR / "utkface_aligned_cropped" / "crop_part1",
        DATASET_DIR / "crop_part1",
        DATASET_DIR,
    ]

    best_folder = DATASET_DIR
    best_count = 0

    print("Checking dataset folders...")

    for folder in possible_folders:
        count = count_valid_images(folder)
        print(f"{folder} => {count} valid images")

        if count > best_count:
            best_count = count
            best_folder = folder

    if best_count == 0:
        raise RuntimeError(
            f"No valid UTKFace images found inside: {DATASET_DIR}\n"
            "Image names must look like: 25_0_0_20170116174525125.jpg"
        )

    print("")
    print(f"Selected dataset folder: {best_folder}")
    print(f"Valid images in selected folder: {best_count}")
    print("")

    return best_folder


def collect_all_image_paths() -> Tuple[List[str], List[float], List[float]]:
    selected_folder = find_best_dataset_folder()

    all_paths: List[Path] = []

    for extension in ["*.jpg", "*.jpeg", "*.png"]:
        all_paths.extend(selected_folder.rglob(extension))

    items = []
    male_count = 0
    female_count = 0

    for image_path in all_paths:
        labels = parse_utkface_filename(image_path)

        if labels is None:
            continue

        age, gender = labels
        items.append((str(image_path), age / 100.0, float(gender)))

        if gender == 0:
            male_count += 1
        elif gender == 1:
            female_count += 1

    random.seed(RANDOM_STATE)
    random.shuffle(items)

    if MAX_IMAGES is not None:
        items = items[:MAX_IMAGES]

    image_paths = [item[0] for item in items]
    ages = [item[1] for item in items]
    genders = [item[2] for item in items]

    print(f"Male images found: {male_count}")
    print(f"Female images found: {female_count}")
    print(f"Total images used for training: {len(image_paths)}")
    print("")

    return image_paths, ages, genders


def calculate_gender_sample_weights(genders: List[float]) -> List[float]:
    genders_array = np.array(genders).astype(int)

    male_count = int(np.sum(genders_array == 0))
    female_count = int(np.sum(genders_array == 1))
    total = len(genders_array)

    male_weight = total / (2 * male_count) if male_count > 0 else 1.0
    female_weight = total / (2 * female_count) if female_count > 0 else 1.0

    weights = []

    for gender in genders_array:
        if gender == 0:
            weights.append(float(male_weight))
        else:
            weights.append(float(female_weight))

    print(f"Male sample weight: {male_weight:.4f}")
    print(f"Female sample weight: {female_weight:.4f}")
    print("")

    return weights


def load_and_preprocess_image(
    image_path: tf.Tensor,
    age: tf.Tensor,
    gender: tf.Tensor,
    gender_weight: tf.Tensor,
):
    image = tf.io.read_file(image_path)

    image = tf.image.decode_image(
        image,
        channels=3,
        expand_animations=False,
    )

    image.set_shape([None, None, 3])
    image = tf.image.resize(image, [IMAGE_SIZE, IMAGE_SIZE])
    image = tf.cast(image, tf.float32)

    labels = {
        "gender_output": gender,
        "age_output": age,
    }

    sample_weights = {
        "gender_output": gender_weight,
        "age_output": tf.constant(1.0, dtype=tf.float32),
    }

    return image, labels, sample_weights


def make_dataset(
    image_paths: List[str],
    ages: List[float],
    genders: List[float],
    gender_weights: List[float],
    shuffle: bool,
) -> tf.data.Dataset:
    dataset = tf.data.Dataset.from_tensor_slices(
        (
            image_paths,
            np.array(ages, dtype=np.float32),
            np.array(genders, dtype=np.float32),
            np.array(gender_weights, dtype=np.float32),
        )
    )

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=min(len(image_paths), 10000),
            seed=RANDOM_STATE,
            reshuffle_each_iteration=False,
        )

    dataset = dataset.map(
        load_and_preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    dataset = dataset.batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def build_model() -> tf.keras.Model:
    input_layer = layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="image_input")

    augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.03),
            layers.RandomZoom(0.06),
            layers.RandomContrast(0.08),
            layers.RandomBrightness(0.08),
        ],
        name="augmentation",
    )

    x = augmentation(input_layer)
    x = tf.keras.applications.efficientnet.preprocess_input(x)

    base_model = tf.keras.applications.EfficientNetB0(
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )

    base_model.trainable = True

    for layer in base_model.layers[:-45]:
        layer.trainable = False

    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)

    shared = layers.Dense(512, activation="relu")(x)
    shared = layers.BatchNormalization()(shared)
    shared = layers.Dropout(0.35)(shared)

    gender_branch = layers.Dense(256, activation="relu")(shared)
    gender_branch = layers.BatchNormalization()(gender_branch)
    gender_branch = layers.Dropout(0.3)(gender_branch)

    age_branch = layers.Dense(256, activation="relu")(shared)
    age_branch = layers.BatchNormalization()(age_branch)
    age_branch = layers.Dropout(0.3)(age_branch)

    gender_output = layers.Dense(1, activation="sigmoid", name="gender_output")(gender_branch)
    age_output = layers.Dense(1, activation="linear", name="age_output")(age_branch)

    model = models.Model(
        inputs=input_layer,
        outputs={
            "gender_output": gender_output,
            "age_output": age_output,
        },
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
        loss={
            "gender_output": "binary_crossentropy",
            "age_output": "huber",
        },
        loss_weights={
            "gender_output": 2.5,
            "age_output": 0.45,
        },
        metrics={
            "gender_output": ["accuracy", tf.keras.metrics.AUC(name="auc")],
            "age_output": ["mae"],
        },
    )

    return model


def save_training_accuracy_plot(history: tf.keras.callbacks.History) -> None:
    plt.figure(figsize=(9, 5))

    plt.plot(history.history.get("gender_output_accuracy", []), label="Training Gender Accuracy")
    plt.plot(history.history.get("gender_output_auc", []), label="Training Gender AUC")

    plt.title("One Epoch Training Performance")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = REPORTS_DIR / "training_accuracy.png"
    plt.savefig(output_path, dpi=180)
    plt.close()

    print(f"Saved accuracy chart: {output_path}")


def predict_on_dataset(
    model: tf.keras.Model,
    image_paths: List[str],
    ages: List[float],
    genders: List[float],
    gender_weights: List[float],
):
    dataset = make_dataset(
        image_paths,
        ages,
        genders,
        gender_weights,
        shuffle=False,
    )

    predictions = model.predict(dataset, verbose=1)

    if isinstance(predictions, dict):
        gender_probabilities = predictions["gender_output"].reshape(-1)
        predicted_ages = predictions["age_output"].reshape(-1) * 100.0
    else:
        gender_probabilities = predictions[0].reshape(-1)
        predicted_ages = predictions[1].reshape(-1) * 100.0

    return gender_probabilities, predicted_ages


def save_confusion_matrix(
    model: tf.keras.Model,
    image_paths: List[str],
    ages: List[float],
    genders: List[float],
    gender_weights: List[float],
) -> None:
    gender_probabilities, _ = predict_on_dataset(
        model,
        image_paths,
        ages,
        genders,
        gender_weights,
    )

    y_true = np.array(genders).astype(int)
    y_pred = (gender_probabilities >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Male", "Female"],
    )

    display.plot(cmap="YlOrBr", values_format="d")
    plt.title(f"Training Dataset Confusion Matrix - Accuracy: {accuracy:.2%}")
    plt.tight_layout()

    output_path = REPORTS_DIR / "gender_confusion_matrix.png"
    plt.savefig(output_path, dpi=180)
    plt.close()

    print(f"Training Dataset Gender Accuracy: {accuracy:.2%}")
    print(f"Saved confusion matrix heatmap: {output_path}")


def save_age_error_plot(
    model: tf.keras.Model,
    image_paths: List[str],
    ages: List[float],
    genders: List[float],
    gender_weights: List[float],
) -> None:
    _, predicted_ages = predict_on_dataset(
        model,
        image_paths,
        ages,
        genders,
        gender_weights,
    )

    real_age = np.array(ages) * 100.0
    age_error = np.abs(predicted_ages - real_age)
    mean_error = np.mean(age_error)

    plt.figure(figsize=(8, 5))
    plt.hist(age_error, bins=30, color="#aa3bff")
    plt.title(f"Training Dataset Age Error - MAE: {mean_error:.2f} years")
    plt.xlabel("Age Error in Years")
    plt.ylabel("Number of Images")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = REPORTS_DIR / "age_error_distribution.png"
    plt.savefig(output_path, dpi=180)
    plt.close()

    print(f"Training Dataset Age MAE: {mean_error:.2f} years")
    print(f"Saved age error chart: {output_path}")


def main() -> None:
    print("Collecting all dataset images...")
    image_paths, ages, genders = collect_all_image_paths()
    gender_weights = calculate_gender_sample_weights(genders)

    print("Creating one-epoch full dataset pipeline...")
    train_dataset = make_dataset(
        image_paths,
        ages,
        genders,
        gender_weights,
        shuffle=True,
    )

    print(f"Total images in one epoch: {len(image_paths)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Steps in one epoch: {int(np.ceil(len(image_paths) / BATCH_SIZE))}")
    print("")

    model = build_model()
    model.summary()

    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_PATH),
        monitor="loss",
        mode="min",
        save_best_only=True,
        verbose=1,
    )

    print("Training model for exactly one epoch using every image once...")
    history = model.fit(
        train_dataset,
        epochs=EPOCHS,
        callbacks=[checkpoint],
        verbose=1,
    )

    model.save(MODEL_PATH)
    print(f"Model saved: {MODEL_PATH}")

    print("Creating reports on the same full training dataset...")
    save_training_accuracy_plot(history)
    save_confusion_matrix(model, image_paths, ages, genders, gender_weights)
    save_age_error_plot(model, image_paths, ages, genders, gender_weights)

    print("")
    print("DONE: one full epoch finished. Every valid image was used once.")


if __name__ == "__main__":
    main()