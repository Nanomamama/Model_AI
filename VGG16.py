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
matplotlib.use('Agg')  # ใช้ backend แบบไม่มีหน้าต่าง GUI เหมาะสำหรับ server หรือ script
import matplotlib.pyplot as plt
import tensorflow as tf
from PIL import ImageFile

# ✅ แก้ปัญหา OSError เมื่อไฟล์ภาพถูกตัดทอน (truncated)
# บางครั้งไฟล์ภาพที่โหลดมาไม่สมบูรณ์ ตัวเลือกนี้บอกให้ PIL อ่านต่อแม้ข้อมูลไม่ครบ
ImageFile.LOAD_TRUNCATED_IMAGES = True

from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from tensorflow.keras.applications import VGG16                      # type: ignore
from tensorflow.keras import layers, models, backend as K            # type: ignore
from tensorflow.keras.callbacks import (                             # type: ignore
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TerminateOnNaN
)
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


# ==============================================================
# 🌱 ตั้งค่า Random Seed — เพื่อให้ผลลัพธ์ reproducible
# ทำให้ทุกครั้งที่รันโค้ดใหม่ได้ผลเหมือนเดิม
# เหมาะสำหรับงานวิจัยที่ต้องการความสม่ำเสมอ
# ==============================================================
tf.random.set_seed(42)
np.random.seed(42)


# ==============================================================
# 🔍 ตรวจสอบและตั้งค่า GPU
# set_memory_growth = True → ให้ TensorFlow จอง VRAM แบบค่อยๆ เพิ่ม
# แทนที่จะจองทั้งหมดตั้งแต่ต้น ป้องกัน OOM Error บนเครื่องที่มี VRAM จำกัด
# ==============================================================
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


# ==============================================================
# ⚙️ ตั้งค่าหลักของโปรเจกต์
# DATA_ROOT  → โฟลเดอร์ที่เก็บข้อมูลภาพแบ่ง fold ไว้แล้ว
# MODEL_TYPE → ชื่อโมเดลที่ใช้ (ใช้ตั้งชื่อโฟลเดอร์ผลลัพธ์)
# IMG_SIZE   → ขนาดภาพที่ VGG16 ต้องการ (224×224 px)
# EPOCHS     → จำนวนรอบสูงสุดในการเทรน (EarlyStopping อาจหยุดก่อน)
# NUM_CLASSES→ จำนวนคลาส (ประเภทมะม่วง) ที่ต้องจำแนก
# BATCH_SIZE → จำนวนภาพต่อ batch (ลดเป็น 16 ถ้า VRAM < 6GB)
# ==============================================================
DATA_ROOT   = r"C:\imagemango\CrossValidation_Result"
MODEL_TYPE  = "VGG16"
IMG_SIZE    = (224, 224)
EPOCHS      = 10
NUM_CLASSES = 7
BATCH_SIZE  = 32


# ==============================================================
# 📁 สร้างโฟลเดอร์เก็บผลลัพธ์บน Desktop ของ Windows
# ใช้ USERPROFILE แทน os.popen เพราะอ่านตรงจาก environment variable
# ซึ่งเสถียรและรวดเร็วกว่า ไม่ต้องพึ่ง shell command
# ==============================================================
WINDOWS_USER_PROFILE = os.environ.get("USERPROFILE", os.path.expanduser("~"))
OUTPUT_DIR = os.path.join(WINDOWS_USER_PROFILE, "Desktop", f"MangoDB_Results_{MODEL_TYPE}")

for sub in ["models", "graphs", "confusion_matrix", "reports"]:
    os.makedirs(os.path.join(OUTPUT_DIR, sub), exist_ok=True)

print(f"\n📁 Output: {OUTPUT_DIR}")
print(f"⚙️  IMG_SIZE={IMG_SIZE} | EPOCHS={EPOCHS} | BATCH_SIZE={BATCH_SIZE}\n")


# ==============================================================
# 🏗️ ฟังก์ชันสร้างโมเดล VGG16
# - K.clear_session() + gc.collect() → ล้าง memory ก่อนสร้างโมเดลใหม่
#   ป้องกัน memory leak ระหว่าง fold
# - weights='imagenet' → ใช้ weight ที่ pre-train มาจาก ImageNet
#   ทำให้โมเดลเข้าใจ feature พื้นฐาน (ขอบ, พื้นผิว, รูปทรง) ได้ทันที
# - include_top=False → ตัด fully-connected layer เดิมออก
#   เพื่อใส่ layer ของเราแทน ให้เหมาะกับ NUM_CLASSES ของเรา
# ==============================================================
def build_model(num_classes):
    K.clear_session()
    gc.collect()

    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

    # ✅ Partial Fine-tuning: Freeze เฉพาะ layer ต้นๆ ของ VGG16
    # layer ต้นๆ เรียนรู้ feature ทั่วไป (ขอบ, สี) → freeze ได้เลย
    # layer ปลายๆ เรียนรู้ feature เฉพาะทาง → ให้ปรับตามข้อมูลมังคุดของเรา
    # [:-8] = freeze ทุก layer ยกเว้น 8 layer สุดท้าย
    for layer in base_model.layers[:-8]:
        layer.trainable = False
    for layer in base_model.layers[-8:]:
        layer.trainable = True

    model = models.Sequential([
        base_model,
        # GlobalAveragePooling2D → ลด feature map เป็น vector เดียว
        # ช่วยลด parameter และป้องกัน overfitting ได้ดีกว่า Flatten
        layers.GlobalAveragePooling2D(),
        # Dense 256 → เรียนรู้ pattern เฉพาะของข้อมูลมังคุด
        layers.Dense(256, activation='relu'),
        # Dropout 0.5 → ปิด neuron 50% แบบสุ่มระหว่างเทรน ป้องกัน overfitting
        layers.Dropout(0.5),
        # Dense สุดท้าย → จำนวน node = จำนวนคลาส, softmax ให้ผลเป็นความน่าจะเป็น
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer='adam',                   # Adam: optimizer ที่ปรับ learning rate อัตโนมัติ
        loss='categorical_crossentropy',    # loss function สำหรับ classification หลายคลาส
        metrics=['accuracy']
    )
    return model


# ==============================================================
# 🔄 วนลูปเทรน 5-Fold Cross Validation
# แต่ละ fold ใช้ข้อมูลชุดต่างกันเป็น test set
# ทำให้ประเมินโมเดลได้ครอบคลุมกว่า train/test split ธรรมดา
# ==============================================================
all_fold_results = []

for fold in range(1, 6):
    print(f"\n{'='*55}")
    print(f"🚀 Fold {fold}/5")
    print(f"{'='*55}")

    train_dir = os.path.join(DATA_ROOT, f"fold_{fold}", "train")
    test_dir  = os.path.join(DATA_ROOT, f"fold_{fold}", "test")

    # ----------------------------------------------------------
    # 📦 Data Generator — โหลดและ Augment ภาพ
    # train_datagen: เพิ่มความหลากหลายของภาพ (augmentation)
    #   - rescale     → normalize pixel จาก [0,255] → [0,1]
    #   - rotation    → หมุนภาพสุ่มไม่เกิน 15 องศา
    #   - width/height shift → เลื่อนภาพสุ่มในแนวนอน/แนวตั้ง
    #   - horizontal_flip → กลับภาพซ้าย-ขวา
    # test_datagen: rescale อย่างเดียว ไม่ augment เพราะเป็นชุดทดสอบ
    # ----------------------------------------------------------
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
        shuffle=False   # ❗ ต้องไม่ shuffle เพื่อให้ลำดับ prediction ตรงกับ true label
    )

    # ----------------------------------------------------------
    # 📊 แสดงสถิติข้อมูลแต่ละ Fold
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # 🏗️ สร้างโมเดลใหม่ทุก Fold
    # ----------------------------------------------------------
    model = build_model(NUM_CLASSES)

    # ----------------------------------------------------------
    # 📋 Callbacks — ควบคุมการเทรน
    # ModelCheckpoint  → บันทึก model ที่ val_accuracy ดีที่สุดเท่านั้น
    # EarlyStopping    → หยุดเทรนถ้า val_accuracy ไม่ดีขึ้นใน 7 epoch
    #                    restore_best_weights=True → โหลด weight ที่ดีที่สุดกลับมา
    # ReduceLROnPlateau→ ลด learning rate ลงครึ่งหนึ่งถ้า val_loss ไม่ลดใน 3 epoch
    #                    ช่วยให้โมเดล converge ได้ละเอียดขึ้น
    # TerminateOnNaN   → หยุดทันทีถ้า loss กลายเป็น NaN (เกิดจาก numerical instability)
    # ----------------------------------------------------------
    model_save_path = os.path.join(OUTPUT_DIR, "models", f"model_fold_{fold}_best.keras")
    callbacks = [
        ModelCheckpoint(model_save_path, monitor='val_accuracy',
                        save_best_only=True, verbose=1),
        EarlyStopping(monitor='val_accuracy', patience=7,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=3, min_lr=1e-6, verbose=1),
        TerminateOnNaN(),
    ]

    # ----------------------------------------------------------
    # 🏋️ เทรนโมเดล
    # ----------------------------------------------------------
    history = model.fit(
        train_gen, epochs=EPOCHS,
        validation_data=test_gen,
        callbacks=callbacks, verbose=1
    )

    # ----------------------------------------------------------
    # 📈 บันทึกกราฟ Accuracy & Loss
    # ดูได้ว่าโมเดล overfit หรือ underfit หรือไม่
    # ----------------------------------------------------------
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

    # ----------------------------------------------------------
    # 🔲 Confusion Matrix
    # แสดงว่าโมเดลจำแนกถูก/ผิดคลาสไหนบ้าง
    # แนวทแยง = ทำนายถูก | นอกแนวทแยง = ทำนายผิด
    # ----------------------------------------------------------
    preds        = model.predict(test_gen, verbose=0)
    pred_classes = np.argmax(preds, axis=1)  # เลือก class ที่มี probability สูงสุด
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

    # ----------------------------------------------------------
    # 📄 Classification Report
    # แสดง Precision, Recall, F1-score แต่ละคลาส
    # ช่วยวิเคราะห์ว่าคลาสไหนโมเดลยังทำได้ไม่ดี
    # ----------------------------------------------------------
    report = classification_report(true_classes, pred_classes, target_names=class_names)
    with open(os.path.join(OUTPUT_DIR, "reports", f"report_fold_{fold}.txt"), "w", encoding="utf-8") as f:
        f.write(f"=== Classification Report — Fold {fold} ===\n\n{report}")

    best_val_acc = max(history.history['val_accuracy'])
    all_fold_results.append(best_val_acc)
    print(f"✅ Fold {fold} Best Val Accuracy: {best_val_acc:.4f}")

    # ----------------------------------------------------------
    # 🧹 ล้าง Memory หลังแต่ละ Fold
    # del → ลบตัวแปรออกจาก Python
    # gc.collect() → บังคับ garbage collector เก็บ memory คืน
    # K.clear_session() → ล้าง TensorFlow graph และ session
    # ❌ ลบ tf.compat.v1.reset_default_graph() ออกแล้ว
    #    เพราะใน TF2 ไม่มี default graph แบบ TF1
    #    K.clear_session() ทำหน้าที่นี้แทนครบถ้วนแล้ว
    # ----------------------------------------------------------
    del model, history, train_gen, test_gen
    gc.collect()
    K.clear_session()
    print(f"🧹 ล้าง Memory Fold {fold} เรียบร้อย")


# ==============================================================
# 📋 สรุปผลรวม 5-Fold Cross Validation
# ✅ เพิ่มการ guard กรณี all_fold_results ว่างเปล่า
#    ป้องกัน crash ถ้าทุก Fold เกิด error ระหว่างเทรน
# ==============================================================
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
            f.write(f"Fold {i}: Best Val Accuracy = {acc:.4f}\n")
        f.write(f"\nMean Accuracy : {mean_acc:.4f}\n")
        f.write(f"Std  Accuracy : {std_acc:.4f}\n")

    print(f"\n{'='*55}")
    print(f"✅ เสร็จครบ {len(all_fold_results)} Fold!")
    print(f"📁 ผลลัพธ์: {OUTPUT_DIR}")
    print(f"📈 Mean Val Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
    print(f"{'='*55}")
else:
    # ✅ กรณีที่ทุก Fold fail → แจ้งเตือนแทนที่จะ crash
    print(f"\n{'='*55}")
    print("⚠️  ไม่มีผลลัพธ์ — ทุก Fold อาจ fail ระหว่างเทรน")
    print("    กรุณาตรวจสอบ path ข้อมูลและ error log ด้านบน")
    print(f"{'='*55}")