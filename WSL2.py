# ============================================================
# ติดตั้งก่อนรัน (ใน WSL2 Terminal):
#   pip install "tensorflow[and-cuda]" matplotlib scikit-learn seaborn numpy
#
# ตรวจสอบ GPU:
#   nvidia-smi       ← ดู GPU และ Driver
#   nvcc --version   ← ดู CUDA version
# ============================================================

import os
import gc
import numpy as np
import matplotlib
matplotlib.use('Agg')  # ป้องกัน GUI error ใน WSL2
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models, backend as K
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ============================================================
# 🔧 ตั้งค่าคงที่หลัก (แก้ที่นี่ที่เดียว)
# ============================================================
BATCH_SIZE = 32          # ปรับตาม VRAM (16/32/64)
EPOCHS = 10              # จำนวน epoch สูงสุด (EarlyStopping จะหยุดก่อน)
IMG_SIZE = (224, 224)
NUM_CLASSES = 7
MODEL_TYPE = "VGG16"

DATA_ROOT = "/mnt/c/imagemango/CrossValidation_Result"   # ❗ เปลี่ยนเป็น path จริง

# ============================================================
# ตั้งค่า GPU
# ============================================================
print("=" * 55)
print("🔍 ตรวจสอบ GPU...")

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ พบ GPU จำนวน {len(gpus)} ตัว:")
        for i, gpu in enumerate(gpus):
            print(f"   GPU {i}: {gpu.name}")
    except RuntimeError as e:
        print(f"⚠️  ไม่สามารถตั้งค่า memory growth: {e}")
else:
    print("⚠️  ไม่พบ GPU — รันบน CPU แทน (ช้ากว่ามาก)")

print(f"📦 TensorFlow : {tf.__version__}")
print(f"🔧 Built with CUDA: {tf.test.is_built_with_cuda()}")
print("=" * 55)

# ============================================================
# ตั้งค่าโฟลเดอร์ Output (ใช้ Desktop บน Windows)
# ============================================================
WINDOWS_USER = os.environ.get('USERNAME') or os.environ.get('USER')
if WINDOWS_USER:
    OUTPUT_DIR = f"/mnt/c/Users/{WINDOWS_USER}/Desktop/MangoDB_Results_{MODEL_TYPE}"
else:
    OUTPUT_DIR = os.path.join(os.path.expanduser("~"), f"MangoDB_Results_{MODEL_TYPE}")

for sub in ["models", "graphs", "confusion_matrix", "reports"]:
    os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)

print(f"\n📁 Output: {OUTPUT_DIR}\n")

# ============================================================
# ฟังก์ชันสร้างโมเดล
# ============================================================
def build_model(num_classes):
    K.clear_session()
    gc.collect()

    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    for layer in base_model.layers:
        layer.trainable = False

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

# ============================================================
# วนลูปเทรน 5 Fold
# ============================================================
all_fold_results = []

for fold in range(1, 6):
    print(f"\n{'='*55}")
    print(f"🚀 Fold {fold}/5")
    print(f"{'='*55}")

    train_dir = os.path.join(DATA_ROOT, f"fold_{fold}", "train")
    test_dir  = os.path.join(DATA_ROOT, f"fold_{fold}", "test")

    if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
        print(f"❌ ไม่พบโฟลเดอร์ train/test สำหรับ fold {fold} ที่ {DATA_ROOT}")
        continue

    # 1. Data Generator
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
        batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
    )

    class_names = list(train_gen.class_indices.keys())
    class_indices = train_gen.class_indices

    # แสดงข้อมูล Dataset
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

    # 2. สร้างโมเดลใหม่
    model = build_model(NUM_CLASSES)

    model_save_path = os.path.join(OUTPUT_DIR, "models", f"model_fold_{fold}_best.keras")
    callbacks = [
        ModelCheckpoint(model_save_path, monitor='val_accuracy',
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=7,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=3, min_lr=1e-6, verbose=1),
    ]

    # 3. เทรน
    history = model.fit(
        train_gen, epochs=EPOCHS,
        validation_data=test_gen,
        callbacks=callbacks, verbose=1
    )

    # 4. บันทึกกราฟ Accuracy & Loss
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train')
    plt.plot(history.history['val_accuracy'], label='Val')
    plt.title(f'Fold {fold} — Accuracy')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train')
    plt.plot(history.history['val_loss'], label='Val')
    plt.title(f'Fold {fold} — Loss')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "graphs", f"graph_fold_{fold}.png"), dpi=150)
    plt.close('all')

    # 5. Confusion Matrix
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

    # 6. Classification Report
    report = classification_report(true_classes, pred_classes, target_names=class_names)
    with open(os.path.join(OUTPUT_DIR, "reports", f"report_fold_{fold}.txt"), "w", encoding="utf-8") as f:
        f.write(f"=== Classification Report — Fold {fold} ===\n\n{report}")

    best_val_acc = max(history.history['val_accuracy'])
    all_fold_results.append(best_val_acc)
    print(f"✅ Fold {fold} Best Val Accuracy: {best_val_acc:.4f}")

    # 7. Cleanup
    del model, history, train_gen, test_gen
    gc.collect()
    K.clear_session()
    tf.compat.v1.reset_default_graph()
    print(f"🧹 ล้าง Memory Fold {fold} เรียบร้อย")

# ============================================================
# สรุปผลรวม
# ============================================================
if all_fold_results:
    summary_path = os.path.join(OUTPUT_DIR, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("=== สรุปผล 5-Fold Cross Validation ===\n\n")
        f.write(f"Model      : {MODEL_TYPE}\n")
        f.write(f"Epochs Max : {EPOCHS} | Batch Size: {BATCH_SIZE}\n")
        f.write(f"GPU        : {gpus[0].name if gpus else 'CPU only'}\n\n")
        for i, acc in enumerate(all_fold_results, 1):
            f.write(f"Fold {i}: Best Val Accuracy = {acc:.4f}\n")
        f.write(f"\nMean Accuracy : {np.mean(all_fold_results):.4f}\n")
        f.write(f"Std  Accuracy : {np.std(all_fold_results):.4f}\n")

    print(f"\n{'='*55}")
    print(f"✅ เสร็จครบ {len(all_fold_results)} Fold!")
    print(f"📁 ผลลัพธ์: {OUTPUT_DIR}")
    print(f"📈 Mean Val Accuracy: {np.mean(all_fold_results):.4f} ± {np.std(all_fold_results):.4f}")
    print(f"{'='*55}")
else:
    print("\n❌ ไม่มี Fold ใดทำงานสำเร็จ กรุณาตรวจสอบ path ข้อมูล")