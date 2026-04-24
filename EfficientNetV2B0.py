import os
import time
from datetime import datetime, timedelta
import sys
from collections import defaultdict

import numpy as np  # type: ignore
import tensorflow as tf  # type: ignore
import matplotlib.pyplot as plt  # type: ignore
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix  # type: ignore
from sklearn.utils import class_weight  # type: ignore
from tensorflow.keras import layers, models, mixed_precision  # type: ignore
from tensorflow.keras.applications.efficientnet_v2 import EfficientNetV2B0, preprocess_input  # type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau  # type: ignore


print("=" * 80)
print("Starting Professional EfficientNetV2B0 Training")
print(f"TensorFlow version: {tf.__version__}")
print(f"GPU Available: {tf.config.list_physical_devices('GPU')}")
print("=" * 80)

os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"
tf.keras.utils.set_random_seed(42)

try:
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
except RuntimeError:
    pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


report_dir = r"/mnt/c/Users/Nano/OneDrive/Attachments/Desktop/Mango_Reports"
train_dir = r"/mnt/c/imagemango/Train"
val_dir = r"/mnt/c/imagemango/Valid"
test_dir = r"/mnt/c/imagemango/Test"

os.makedirs(report_dir, exist_ok=True)
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
report_file = os.path.join(report_dir, f"training_report_{timestamp}.txt")
best_model_path = os.path.join(report_dir, "best_mango_model.keras")


def log_and_print(message):
    print(message)
    with open(report_file, "a", encoding="utf-8") as f:
        f.write(str(message) + "\n")


def format_time(seconds):
    return str(timedelta(seconds=int(seconds)))


def combine_histories(*histories):
    combined = {}
    epochs_so_far = 0
    for history in histories:
        current = history.history
        current_epoch_count = len(next(iter(current.values())))

        for key in list(combined.keys()):
            if key not in current:
                combined[key].extend([np.nan] * current_epoch_count)

        for key, values in current.items():
            if key not in combined:
                combined[key] = [np.nan] * epochs_so_far
            combined[key].extend(values)

        epochs_so_far += current_epoch_count
    return combined


def save_training_curves(history_dict, output_path, warmup_epochs):
    epochs = range(1, len(history_dict["loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].plot(epochs, history_dict["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history_dict["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.7, label="Fine-tune Start")
    axes[0].legend()

    axes[1].plot(epochs, history_dict["accuracy"], label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, history_dict["val_accuracy"], label="Val Accuracy", linewidth=2)
    if "top_2_acc" in history_dict and "val_top_2_acc" in history_dict:
        axes[1].plot(epochs, history_dict["top_2_acc"], label="Train Top-2 Accuracy", linestyle="--", alpha=0.8)
        axes[1].plot(epochs, history_dict["val_top_2_acc"], label="Val Top-2 Accuracy", linestyle="--", alpha=0.8)
    axes[1].set_title("Training Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].grid(alpha=0.3)
    axes[1].axvline(warmup_epochs + 0.5, color="gray", linestyle="--", alpha=0.7, label="Fine-tune Start")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(y_true, y_pred, class_names, output_path, normalize=False):
    cm = confusion_matrix(y_true, y_pred, normalize="true" if normalize else None)
    fig, ax = plt.subplots(figsize=(12, 12))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    value_format = ".2f" if normalize else "d"
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False, values_format=value_format)
    ax.set_title("Normalized Confusion Matrix" if normalize else "Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_misclassified_images(images, y_true, y_pred, class_names, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for index, (image, true_idx, pred_idx) in enumerate(zip(images, y_true, y_pred), start=1):
        clipped = np.clip(image, 0, 255).astype(np.uint8)
        true_name = class_names[true_idx].replace(" ", "_")
        pred_name = class_names[pred_idx].replace(" ", "_")
        filename = f"{index:04d}_true-{true_name}_pred-{pred_name}.png"
        plt.imsave(os.path.join(output_dir, filename), clipped)


def apply_mixup(images, labels, alpha=0.2):
    batch_size = tf.shape(images)[0]
    shuffled_indices = tf.random.shuffle(tf.range(batch_size))
    shuffled_images = tf.gather(images, shuffled_indices)
    shuffled_labels = tf.gather(labels, shuffled_indices)

    mix_weight = tf.random.gamma([batch_size], alpha, beta=1.0)
    mix_weight_b = tf.random.gamma([batch_size], alpha, beta=1.0)
    mix_weight = mix_weight / (mix_weight + mix_weight_b)
    mix_weight_x = tf.reshape(mix_weight, (batch_size, 1, 1, 1))
    mix_weight_y = tf.reshape(mix_weight, (batch_size, 1))

    mixed_images = images * mix_weight_x + shuffled_images * (1.0 - mix_weight_x)
    mixed_labels = labels * mix_weight_y + shuffled_labels * (1.0 - mix_weight_y)
    return mixed_images, mixed_labels


@tf.keras.utils.register_keras_serializable()
class CategoricalFocalLoss(tf.keras.losses.Loss):
    def __init__(
        self,
        gamma=2.0,
        alpha=0.25,
        label_smoothing=0.0,
        reduction="sum_over_batch_size",
        name="categorical_focal_loss",
    ):
        super().__init__(reduction=reduction, name=name)
        self.gamma = gamma
        self.alpha = alpha
        self.label_smoothing = label_smoothing

    def call(self, y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        if self.label_smoothing > 0:
            num_classes = tf.cast(tf.shape(y_true)[-1], tf.float32)
            y_true = y_true * (1.0 - self.label_smoothing) + (self.label_smoothing / num_classes)

        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())
        cross_entropy = -y_true * tf.math.log(y_pred)
        focal_weight = self.alpha * tf.pow(1.0 - y_pred, self.gamma)
        loss = focal_weight * cross_entropy
        return tf.reduce_mean(tf.reduce_sum(loss, axis=-1))

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "gamma": self.gamma,
                "alpha": self.alpha,
                "label_smoothing": self.label_smoothing,
            }
        )
        return config


log_and_print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


AUTOTUNE = tf.data.AUTOTUNE
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
WARMUP_EPOCHS = 10
FINE_TUNE_EPOCHS = 60
FINE_TUNE_AT = 180
USE_MIXUP = True
MIXUP_ALPHA = 0.2
USE_FOCAL_LOSS = True
FOCAL_GAMMA = 2.0
FOCAL_ALPHA = 0.25
MAX_MISCLASSIFIED_TO_SAVE = 200

data_augmentation = tf.keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.10),
    ],
    name="data_augmentation",
)


def preprocess_efficientnet(image, label, training=False):
    image = tf.cast(image, tf.float32)
    if training:
        image = data_augmentation(image, training=True)
    image = preprocess_input(image)
    return image, label


log_and_print("\nLoading Dataset...")
train_raw = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=42,
)
val_raw = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)
test_raw = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

class_names = train_raw.class_names
num_classes = len(class_names)

train_ds = train_raw.map(
    lambda image, label: preprocess_efficientnet(image, label, training=True),
    num_parallel_calls=AUTOTUNE,
)
if USE_MIXUP:
    train_ds = train_ds.map(
        lambda image, label: apply_mixup(image, label, alpha=MIXUP_ALPHA),
        num_parallel_calls=AUTOTUNE,
    )
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_raw.map(preprocess_efficientnet, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)
test_ds = test_raw.map(preprocess_efficientnet, num_parallel_calls=AUTOTUNE).cache().prefetch(AUTOTUNE)


y_train = np.concatenate([y.numpy() for _, y in train_raw], axis=0)
y_labels = np.argmax(y_train, axis=1)
weights = class_weight.compute_class_weight("balanced", classes=np.unique(y_labels), y=y_labels)
class_weights = dict(enumerate(weights))
log_and_print(f"Class weights calculated for {num_classes} classes.")
effective_class_weights = None if USE_MIXUP else class_weights
if USE_MIXUP:
    log_and_print("MixUp enabled: class_weight is disabled to avoid conflicting soft-label weighting.")


mixed_precision.set_global_policy("mixed_float16")

if USE_FOCAL_LOSS:
    warmup_loss = CategoricalFocalLoss(gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA, label_smoothing=0.05)
    fine_tune_loss = CategoricalFocalLoss(gamma=FOCAL_GAMMA, alpha=FOCAL_ALPHA, label_smoothing=0.02)
else:
    warmup_loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1)
    fine_tune_loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05)


def create_model():
    base_model = EfficientNetV2B0(include_top=False, input_shape=IMG_SIZE + (3,), weights="imagenet")
    base_model.trainable = False

    inputs = tf.keras.Input(shape=IMG_SIZE + (3,))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return models.Model(inputs, outputs), base_model


model, base_model = create_model()

early_stop = EarlyStopping(
    monitor="val_accuracy",
    mode="max",
    patience=10,
    restore_best_weights=True,
    verbose=1,
)
checkpoint = ModelCheckpoint(
    best_model_path,
    monitor="val_accuracy",
    mode="max",
    save_best_only=True,
    verbose=1,
)
reduce_lr = ReduceLROnPlateau(
    monitor="val_accuracy",
    mode="max",
    factor=0.3,
    patience=3,
    min_lr=1e-7,
    verbose=1,
)


log_and_print("\nPhase 1: Warm-up (Training Top Layers)...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss=warmup_loss,
    metrics=["accuracy"],
)

warmup_start = time.time()
warmup_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=WARMUP_EPOCHS,
    class_weight=effective_class_weights,
    callbacks=[reduce_lr, checkpoint],
)
log_and_print(f"Warm-up duration: {format_time(time.time() - warmup_start)}")


log_and_print("\nPhase 2: Fine-tuning (Partial Unfreeze)...")
base_model.trainable = True
for layer in base_model.layers[:FINE_TUNE_AT]:
    layer.trainable = False
for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss=fine_tune_loss,
    metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=2, name="top_2_acc")],
)

fine_tune_start = time.time()
fine_tune_history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=WARMUP_EPOCHS + FINE_TUNE_EPOCHS,
    initial_epoch=WARMUP_EPOCHS,
    class_weight=effective_class_weights,
    callbacks=[reduce_lr, early_stop, checkpoint],
)
log_and_print(f"Fine-tuning duration: {format_time(time.time() - fine_tune_start)}")

combined_history = combine_histories(warmup_history, fine_tune_history)
training_curve_path = os.path.join(report_dir, f"training_curves_{timestamp}.png")
save_training_curves(combined_history, training_curve_path, WARMUP_EPOCHS)
log_and_print(f"Training curves saved at: {training_curve_path}")


log_and_print("\nEvaluating on Test Set...")
custom_objects = {"CategoricalFocalLoss": CategoricalFocalLoss} if USE_FOCAL_LOSS else None
model = tf.keras.models.load_model(best_model_path, custom_objects=custom_objects)
y_true, y_pred = [], []
misclassified_images = []
misclassified_true = []
misclassified_pred = []
for raw_images, labels in test_raw:
    images = preprocess_input(tf.cast(raw_images, tf.float32))
    preds = model.predict(images, verbose=0)
    y_pred.extend(np.argmax(preds, axis=1))
    y_true.extend(np.argmax(labels.numpy(), axis=1))

    batch_pred = np.argmax(preds, axis=1)
    batch_true = np.argmax(labels.numpy(), axis=1)
    batch_images = raw_images.numpy()
    for image, true_idx, pred_idx in zip(batch_images, batch_true, batch_pred):
        if true_idx != pred_idx and len(misclassified_images) < MAX_MISCLASSIFIED_TO_SAVE:
            misclassified_images.append(image)
            misclassified_true.append(int(true_idx))
            misclassified_pred.append(int(pred_idx))

report = classification_report(np.array(y_true), np.array(y_pred), target_names=class_names)
log_and_print(report)

confusion_matrix_path = os.path.join(report_dir, f"confusion_matrix_{timestamp}.png")
save_confusion_matrix_plot(y_true, y_pred, class_names, confusion_matrix_path)
log_and_print(f"Confusion matrix saved at: {confusion_matrix_path}")

normalized_confusion_matrix_path = os.path.join(report_dir, f"confusion_matrix_normalized_{timestamp}.png")
save_confusion_matrix_plot(y_true, y_pred, class_names, normalized_confusion_matrix_path, normalize=True)
log_and_print(f"Normalized confusion matrix saved at: {normalized_confusion_matrix_path}")

misclassified_dir = os.path.join(report_dir, f"misclassified_{timestamp}")
save_misclassified_images(misclassified_images, misclassified_true, misclassified_pred, class_names, misclassified_dir)
log_and_print(f"Misclassified images saved at: {misclassified_dir} ({len(misclassified_images)} files)")


final_path = os.path.join(report_dir, f"mango_model_final_{timestamp}.keras")
model.save(final_path)
log_and_print(f"Training Completed! Model saved at: {final_path}")
