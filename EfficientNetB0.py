# ==============================================================
# ติดตั้ง package ที่จำเป็น:
# pip install tensorflow matplotlib scikit-learn numpy seaborn
# โมเดล: EfficientNetB0 + 5-Fold Cross Validation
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

from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore
from tensorflow.keras.applications import EfficientNetB0             # type: ignore
from tensorflow.keras import layers, models, backend as K            # type: ignore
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
    print("⚠️  ไม่พบ GPU — รันบน CPU แทน")
print(f"📦 TensorFlow : {tf.__version__}")
print(f"🔧 Built with CUDA: {tf.test.is_built_with_cuda()}")
print("=" * 55)


# DATA_ROOT   = r"E:\CrossValidation_Result"
DATA_ROOT = "/mnt/e/CrossValidation_Result"
MODEL_TYPE  = "EfficientNetB0"
IMG_SIZE    = (224, 224)
EPOCHS      = 10
NUM_CLASSES = 7
BATCH_SIZE  = 32
PATIENCE_ES = 7     # EarlyStopping patience
PATIENCE_LR = 3     # ReduceLROnPlateau patience
LR_FACTOR   = 0.5
MIN_LR      = 1e-6
INIT_LR     = 1e-3


WINDOWS_USER_PROFILE = os.environ.get("USERPROFILE", os.path.expanduser("~"))
OUTPUT_DIR = os.path.join(WINDOWS_USER_PROFILE, "Desktop", f"MangoDB_Results_{MODEL_TYPE}")
for sub in ["models", "graphs", "confusion_matrix", "reports"]:
    os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)

print(f"\n📁 Output: {OUTPUT_DIR}")
print(f"⚙️  IMG_SIZE={IMG_SIZE} | EPOCHS={EPOCHS} | BATCH_SIZE={BATCH_SIZE}\n")


def build_model(num_classes):
    K.clear_session()
    gc.collect()

    # EfficientNetB0: input_shape (224,224,3)
    # weights='imagenet' → pre-trained บน ImageNet
    # include_top=False  → ตัด classifier เดิมออก ใส่ของเราแทน
    # EfficientNetB0 มี ~236 layers — freeze ทุก layer ยกเว้น 20 layer สุดท้าย
    # (block7 + top) เพื่อ fine-tune เฉพาะส่วนที่เรียนรู้ feature เฉพาะทาง
    base_model = EfficientNetB0(weights='imagenet', include_top=False,
                                input_shape=(224, 224, 3))

    # Freeze ทุก layer ยกเว้น 20 layer สุดท้าย
    for layer in base_model.layers[:-20]:
        layer.trainable = False
    for layer in base_model.layers[-20:]:
        layer.trainable = True

    model = models.Sequential([
        base_model,
        # GlobalAveragePooling2D → ลด feature map → vector
        layers.GlobalAveragePooling2D(),
        # BatchNormalization → ช่วย stabilize การเทรนของ EfficientNet
        layers.BatchNormalization(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    return model


all_fold_results = []

for fold in range(1, 6):
    print(f"\n{'='*55}")
    print(f"🚀 Fold {fold}/5")
    print(f"{'='*55}")

    train_dir = os.path.join(DATA_ROOT, f"fold_{fold}", "train")
    test_dir  = os.path.join(DATA_ROOT, f"fold_{fold}", "test")

    # EfficientNetB0 มี preprocessing built-in อยู่แล้ว
    # → ไม่ต้อง rescale=1./255 แต่ส่งค่า pixel 0-255 เข้าไปตรงๆ
    train_datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
    )
    test_datagen = ImageDataGenerator()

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
        tr = train_counts[cls]; te = test_counts[cls]
        print(f"  {cls:<20} {tr:>7,} {te:>7,} {tr+te:>7,}")
    print(f"{'─'*55}")
    print(f"  {'TOTAL':<20} {train_gen.n:>7,} {test_gen.n:>7,} {train_gen.n+test_gen.n:>7,}")
    print(f"{'─'*55}")
    print(f"  Classes  : {NUM_CLASSES} คลาส → {class_names}")
    print(f"  IMG Size : {IMG_SIZE[0]}×{IMG_SIZE[1]} px")
    print(f"  Batch    : {BATCH_SIZE} → Train {len(train_gen)} steps | Test {len(test_gen)} steps")
    print(f"{'─'*55}\n")

    # ──────────────────────────────────────────────
    # 🏗️ สร้างโมเดล + optimizer + loss
    # ──────────────────────────────────────────────
    model = build_model(NUM_CLASSES)
    optimizer  = tf.keras.optimizers.Adam(learning_rate=INIT_LR)
    loss_fn    = tf.keras.losses.CategoricalCrossentropy()
    train_loss = tf.keras.metrics.Mean()
    train_acc  = tf.keras.metrics.CategoricalAccuracy()
    test_loss  = tf.keras.metrics.Mean()
    test_acc   = tf.keras.metrics.CategoricalAccuracy()

    # ──────────────────────────────────────────────
    # 📝 history สำหรับเก็บผล
    # ──────────────────────────────────────────────
    history = {
        'accuracy':      [],
        'loss':          [],
        'test_accuracy': [],
        'test_loss':     [],
    }

    best_test_acc_val  = 0.0
    best_weights       = None
    es_counter         = 0   # EarlyStopping counter
    lr_counter         = 0   # ReduceLROnPlateau counter
    best_lr_loss       = np.inf
    model_save_path    = os.path.join(OUTPUT_DIR, "models", f"model_fold_{fold}_best.keras")

    # ──────────────────────────────────────────────
    # @tf.function เร่งความเร็ว train/test step
    # ──────────────────────────────────────────────
    @tf.function
    def train_step(x, y):
        with tf.GradientTape() as tape:
            preds = model(x, training=True)
            loss  = loss_fn(y, preds)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        train_loss.update_state(loss)
        train_acc.update_state(y, preds)

    @tf.function
    def test_step(x, y):
        preds = model(x, training=False)
        loss  = loss_fn(y, preds)
        test_loss.update_state(loss)
        test_acc.update_state(y, preds)

    for epoch in range(1, EPOCHS + 1):
        # reset metrics
        train_loss.reset_state(); train_acc.reset_state()
        test_loss.reset_state();  test_acc.reset_state()

        # ── Train ──────────────────────────────
        progbar = tf.keras.utils.Progbar(
            len(train_gen),
            stateful_metrics=['accuracy', 'loss', 'test_accuracy', 'test_loss']
        )
        print(f"Epoch {epoch}/{EPOCHS}")
        for step in range(len(train_gen)):
            x_batch, y_batch = next(train_gen)
            x_batch = tf.cast(x_batch, tf.float32)
            train_step(x_batch, y_batch)
            progbar.update(step + 1, values=[
                ('loss',     train_loss.result().numpy()),
                ('accuracy', train_acc.result().numpy()),
            ])

        # ── Evaluate on Test ───────────────────
        test_gen.reset()
        for _ in range(len(test_gen)):
            x_batch, y_batch = next(test_gen)
            x_batch = tf.cast(x_batch, tf.float32)
            test_step(x_batch, y_batch)

        t_acc  = train_acc.result().numpy()
        t_loss = train_loss.result().numpy()
        ts_acc = test_acc.result().numpy()
        ts_loss= test_loss.result().numpy()
        cur_lr = float(optimizer.learning_rate)

        # อัปเดต progbar บรรทัดสุดท้ายให้แสดงครบทั้ง 4 metric
        progbar.update(len(train_gen), values=[
            ('loss',          t_loss),
            ('accuracy',      t_acc),
            ('test_loss',     ts_loss),
            ('test_accuracy', ts_acc),
        ], finalize=True)

        print(f"  lr: {cur_lr:.2e}")

        history['accuracy'].append(t_acc)
        history['loss'].append(t_loss)
        history['test_accuracy'].append(ts_acc)
        history['test_loss'].append(ts_loss)

        # ── ModelCheckpoint ────────────────────
        if ts_acc > best_test_acc_val:
            best_test_acc_val = ts_acc
            best_weights      = model.get_weights()
            model.save(model_save_path)
            print(f"  💾 Saved best model (test_accuracy={best_test_acc_val:.4f})")
            es_counter = 0
        else:
            es_counter += 1

        # ── ReduceLROnPlateau (monitor test_loss) ─
        if ts_loss < best_lr_loss:
            best_lr_loss = ts_loss
            lr_counter   = 0
        else:
            lr_counter += 1
            if lr_counter >= PATIENCE_LR:
                new_lr = max(float(optimizer.learning_rate) * LR_FACTOR, MIN_LR)
                optimizer.learning_rate.assign(new_lr)
                print(f"  📉 ReduceLROnPlateau → lr={new_lr:.2e}")
                lr_counter   = 0
                best_lr_loss = ts_loss

        # ── EarlyStopping ──────────────────────
        if es_counter >= PATIENCE_ES:
            print(f"  ⏹️  EarlyStopping at epoch {epoch} (no improvement for {PATIENCE_ES} epochs)")
            if best_weights is not None:
                model.set_weights(best_weights)
                print(f"  ✅ Restored best weights (test_accuracy={best_test_acc_val:.4f})")
            break

        # ── TerminateOnNaN ─────────────────────
        if np.isnan(t_loss) or np.isnan(ts_loss):
            print("  ❌ NaN detected — stopping training")
            break

    # ── กราฟ ──────────────────────────────────────
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'],      label='Train')
    plt.plot(history['test_accuracy'], label='Test')
    plt.title(f'Fold {fold} — Accuracy (Train vs Test)')
    plt.xlabel('Epoch'); plt.ylabel('Accuracy'); plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history['loss'],      label='Train')
    plt.plot(history['test_loss'], label='Test')
    plt.title(f'Fold {fold} — Loss (Train vs Test)')
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "graphs", f"graph_fold_{fold}.png"), dpi=150)
    plt.close('all')

    # ── Confusion Matrix ───────────────────────────
    test_gen.reset()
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

    # ── Report ────────────────────────────────────
    report = classification_report(true_classes, pred_classes, target_names=class_names)
    with open(os.path.join(OUTPUT_DIR, "reports", f"report_fold_{fold}.txt"), "w", encoding="utf-8") as f:
        f.write(f"=== Classification Report — Fold {fold} ===\n\n{report}")

    all_fold_results.append(best_test_acc_val)
    print(f"✅ Fold {fold} Best Test Accuracy: {best_test_acc_val:.4f}")

    del model, train_gen, test_gen, best_weights
    gc.collect()
    K.clear_session()
    print(f"🧹 ล้าง Memory Fold {fold} เรียบร้อย")


# ── Summary ───────────────────────────────────────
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
    print("⚠️  ไม่มีผลลัพธ์ — กรุณาตรวจสอบ path และ error log")