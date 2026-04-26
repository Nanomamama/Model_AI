# ==============================================================
# ติดตั้ง package ที่จำเป็น:
# pip install tensorflow matplotlib scikit-learn numpy seaborn
#
# เวอร์ชันที่ใช้:
# tensorflow → 2.16.1  |  matplotlib → 3.10.6
# scikit-learn → 1.7.2  |  numpy → 1.26.4
# seaborn → 0.13.2      |  pandas → 2.3.3
# ==============================================================

import os
import gc
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from tensorflow.keras.applications import VGG16                      # type: ignore
from tensorflow.keras import layers, models, backend as K            # type: ignore
from tensorflow.keras.callbacks import (                             # type: ignore
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TerminateOnNaN
)
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


tf.random.set_seed(42)
np.random.seed(42)


print("=" * 55)
print("🔍 ตรวจสอบ GPU...")

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f"✅ พบ GPU จำนวน {len(gpus)} ตัว:")
    for i, gpu in enumerate(gpus):
        print(f"   GPU {i}: {gpu.name}")
else:
    print("⚠️  ไม่พบ GPU — รันบน CPU แทน (ช้ากว่ามาก)")

print(f"📦 TensorFlow : {tf.__version__}")
print(f"🔧 Built with CUDA: {tf.test.is_built_with_cuda()}")
print("=" * 55)


# DATA_ROOT   = r"E:\CrossValidation_Result"
DATA_ROOT = "/mnt/e/CrossValidation_Result"
MODEL_TYPE  = "VGG16"
IMG_SIZE    = (224, 224)
EPOCHS      = 10
NUM_CLASSES = 7
BATCH_SIZE  = 32


WINDOWS_USER_PROFILE = os.environ.get("USERPROFILE", os.path.expanduser("~"))
OUTPUT_DIR = os.path.join(WINDOWS_USER_PROFILE, "Desktop", f"MangoDB_Results_{MODEL_TYPE}")

for sub in ["models", "graphs", "confusion_matrix", "reports"]:
    os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)

print(f"\n📁 Output: {OUTPUT_DIR}")
print(f"⚙️  IMG_SIZE={IMG_SIZE} | EPOCHS={EPOCHS} | BATCH_SIZE={BATCH_SIZE}\n")


def build_model(num_classes):
    K.clear_session()
    gc.collect()

    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

    for layer in base_model.layers[:-8]:
        layer.trainable = False
    for layer in base_model.layers[-8:]:
        layer.trainable = True

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ==============================================================
# 🔧 Custom Callback: เปลี่ยน key ใน history จาก val_ → test_
#    ทำให้ ModelCheckpoint และ EarlyStopping ใช้ชื่อ test_accuracy
#    และ test_loss ได้โดยตรง แทนที่จะเป็น val_accuracy / val_loss
# ==============================================================
class RenameValToTest(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        # คัดลอก key ที่ขึ้นต้นด้วย val_ แล้วสร้าง key ใหม่ที่ขึ้นต้นด้วย test_
        keys_to_rename = [k for k in list(logs.keys()) if k.startswith("val_")]
        for key in keys_to_rename:
            new_key = "test_" + key[4:]   # ตัด "val_" (4 ตัว) แล้วใส่ "test_" แทน
            logs[new_key] = logs.pop(key)


all_fold_results = []

for fold in range(1, 6):
    print(f"\n{'='*55}")
    print(f"🚀 Fold {fold}/5")
    print(f"{'='*55}")

    train_dir = os.path.join(DATA_ROOT, f"fold_{fold}", "train")
    test_dir  = os.path.join(DATA_ROOT, f"fold_{fold}", "test")

    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
    )
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode='categorical'
    )
    test_gen = test_datagen.flow_from_directory(
        test_dir, target_size=IMG_SIZE,
        batch_size=BATCH_SIZE, class_mode='categorical',
        shuffle=False
    )

    class_names   = list(train_gen.class_indices.keys())
    class_indices = train_gen.class_indices

    train_counts = {cls: 0 for cls in class_names}
    test_counts  = {cls: 0 for cls in class_names}
    for cls, idx in class_indices.items():
        train_counts[cls] = int(np.sum(train_gen.classes == idx))
        test_counts[cls]  = int(np.sum(test_gen.classes  == idx))

    print(f"\n{'─'*55}")
    print(f"📂 Dataset — Fold {fold}")
    print(f"{'─'*55}")
    print(f"  {'Class':<20} {'Train':>7} {'Test':>7} {'Total':>7}")
    print(f"{'─'*55}")
    for cls in class_names:
        tr = train_counts[cls]
        te = test_counts[cls]
        print(f"  {cls:<20} {tr:>7,} {te:>7,} {tr+te:>7,}")
    print(f"{'─'*55}")
    print(f"  {'TOTAL':<20} {train_gen.n:>7,} {test_gen.n:>7,} {train_gen.n+test_gen.n:>7,}")
    print(f"{'─'*55}")
    print(f"  Classes  : {NUM_CLASSES} คลาส → {class_names}")
    print(f"  IMG Size : {IMG_SIZE[0]}×{IMG_SIZE[1]} px")
    print(f"  Batch    : {BATCH_SIZE} → Train {len(train_gen)} steps | Test {len(test_gen)} steps")
    print(f"{'─'*55}\n")

    model = build_model(NUM_CLASSES)

    model_save_path = os.path.join(OUTPUT_DIR, "models", f"model_fold_{fold}_best.keras")
    callbacks = [
        RenameValToTest(),                                              # ✅ ต้องอยู่อันดับแรก
        ModelCheckpoint(model_save_path, monitor='test_accuracy',      # ✅ test_accuracy
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor='test_accuracy', patience=7,             # ✅ test_accuracy
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='test_loss', factor=0.5,             # ✅ test_loss
                          patience=3, min_lr=1e-6, verbose=1),
        TerminateOnNaN(),
    ]

    history = model.fit(
        train_gen, epochs=EPOCHS,
        validation_data=test_gen,
        callbacks=callbacks, verbose=1
    )

    # ดึง key จาก history — หลัง RenameValToTest จะเป็น test_accuracy, test_loss
    acc_key  = 'test_accuracy' if 'test_accuracy' in history.history else 'val_accuracy'
    loss_key = 'test_loss'     if 'test_loss'     in history.history else 'val_loss'

    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train')
    plt.plot(history.history[acc_key],    label='Test')
    plt.title(f'Fold {fold} — Accuracy (Train vs Test)')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'],     label='Train')
    plt.plot(history.history[loss_key],   label='Test')
    plt.title(f'Fold {fold} — Loss (Train vs Test)')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "graphs", f"graph_fold_{fold}.png"), dpi=150)
    plt.close('all')

    preds        = model.predict(test_gen, verbose=0)
    pred_classes = np.argmax(preds, axis=1)
    true_classes = test_gen.classes

    cm = confusion_matrix(true_classes, pred_classes)
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix — Fold {fold}')
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix", f"cm_fold_{fold}.png"), dpi=150)
    plt.close('all')

    report = classification_report(true_classes, pred_classes, target_names=class_names)
    with open(os.path.join(OUTPUT_DIR, "reports", f"report_fold_{fold}.txt"), "w", encoding="utf-8") as f:
        f.write(f"=== Classification Report — Fold {fold} ===\n\n{report}")

    best_test_acc = max(history.history[acc_key])
    all_fold_results.append(best_test_acc)
    print(f"✅ Fold {fold} Best Test Accuracy: {best_test_acc:.4f}")

    del model, history, train_gen, test_gen
    gc.collect()
    K.clear_session()
    print(f"🧹 ล้าง Memory Fold {fold} เรียบร้อย")


summary_path = os.path.join(OUTPUT_DIR, "summary.txt")

if all_fold_results:
    mean_acc = np.mean(all_fold_results)
    std_acc  = np.std(all_fold_results)

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("=== สรุปผล 5-Fold Cross Validation ===\n\n")
        f.write(f"Model      : {MODEL_TYPE}\n")
        f.write(f"Epochs Max : {EPOCHS} | Batch Size: {BATCH_SIZE}\n")
        f.write(f"IMG Size   : {IMG_SIZE[0]}x{IMG_SIZE[1]}\n")
        f.write(f"GPU        : {gpus[0].name if gpus else 'CPU only'}\n\n")
        for i, acc in enumerate(all_fold_results, 1):
            f.write(f"Fold {i}: Best Test Accuracy = {acc:.4f}\n")
        f.write(f"\nMean Accuracy : {mean_acc:.4f}\n")
        f.write(f"Std  Accuracy : {std_acc:.4f}\n")

    print(f"\n{'='*55}")
    print(f"✅ เสร็จครบ {len(all_fold_results)} Fold!")
    print(f"📁 ผลลัพธ์: {OUTPUT_DIR}")
    print(f"📈 Mean Test Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"{'='*55}")
else:
    print(f"\n{'='*55}")
    print("⚠️  ไม่มีผลลัพธ์ — ทุก Fold อาจ fail ระหว่างเทรน")
    print("    กรุณาตรวจสอบ path ข้อมูลและ error log ด้านบน")
    print(f"{'='*55}")