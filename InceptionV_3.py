import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns

# ==========================================
# 1. ตั้งค่าโฟลเดอร์ผลลัพธ์ที่ Desktop
# ==========================================
tf.random.set_seed(42)
np.random.seed(42)

# RESULT_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "Mango_Results")
RESULT_DIR = r'C:\Users\Nano\OneDrive\Attachments\Desktop\Mango_Results'
MODEL_DIR = os.path.join(RESULT_DIR, "models")
PLOT_DIR = os.path.join(RESULT_DIR, "plots")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
print(f"📁 ผลลัพธ์ทั้งหมดจะถูกเก็บไว้ที่: {RESULT_DIR}")

# ==========================================
# 2. ตรวจสอบและตั้งค่า GPU
# ==========================================
devices = tf.config.list_physical_devices('GPU')
if devices:
    print(f"✅ พบ GPU: {devices}")
    for device in devices:
        tf.config.experimental.set_memory_growth(device, True)
else:
    print("⚠️ ไม่พบ GPU ระบบจะรันบน CPU แทน")

# ==========================================
# 3. ตั้งค่า Hyperparameters
# ==========================================
# BASE_DATASET_PATH = r'/mnt/e/CrossValidation_Result'
BASE_DATASET_PATH = r'E:\CrossValidation_Result'
IMG_SIZE = (299, 299)
BATCH_SIZE = 32
EPOCHS = 10

all_folds_accuracy = []
result_log_path = os.path.join(RESULT_DIR, "results.txt")

# ==========================================
# 4. เริ่มวนลูป 5-Fold Cross-Validation
# ==========================================
for fold in range(1, 6):
    print(f"\n🚀 กำลังเริ่มรัน Fold ที่ {fold} / 5")

    train_dir = os.path.join(BASE_DATASET_PATH, f'fold_{fold}', 'train')
    test_dir  = os.path.join(BASE_DATASET_PATH, f'fold_{fold}', 'test')

    train_datagen = ImageDataGenerator(
        rescale=1./255, rotation_range=40, width_shift_range=0.2,
        height_shift_range=0.2, shear_range=0.2, zoom_range=0.2,
        horizontal_flip=True, fill_mode='nearest',
        validation_split=0.2
    )
    test_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', subset='training'
    )

    val_generator = train_datagen.flow_from_directory(
        train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', subset='validation', shuffle=False
    )

    test_generator = test_datagen.flow_from_directory(
        test_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE,
        class_mode='categorical', shuffle=False
    )

    # ==========================================
    # ✅ ตรวจสอบข้อมูลที่โหลดเข้ามา
    # ==========================================
    class_names = list(train_generator.class_indices.keys())

    print(f"\n📂 Fold {fold} — ตรวจสอบข้อมูล:")
    print(f"  📁 Train dir : {train_dir}")
    print(f"  📁 Test dir  : {test_dir}")
    print(f"  🏷️  Classes   : {class_names}")
    print(f"  🔢 จำนวน class: {len(class_names)}")
    print(f"  🖼️  Train samples (80%): {train_generator.samples}")
    print(f"  🖼️  Val samples  (20%): {val_generator.samples}")
    print(f"  🖼️  Test samples      : {test_generator.samples}")
    print(f"  📦 Train batches: {len(train_generator)}")
    print(f"  📦 Val batches  : {len(val_generator)}")
    print(f"  📦 Test batches : {len(test_generator)}")

    print(f"\n  📊 จำนวนรูปแต่ละ class:")
    for class_name, idx in train_generator.class_indices.items():
        train_count = np.sum(np.array(train_generator.classes) == idx)
        val_count   = np.sum(np.array(val_generator.classes) == idx)
        test_count  = np.sum(np.array(test_generator.classes) == idx)
        print(f"    - {class_name}: train={train_count}, val={val_count}, test={test_count}")

    # ==========================================
    # สร้างโมเดล
    # ==========================================
    tf.keras.backend.clear_session()
    base_model = InceptionV3(weights='imagenet', include_top=False, input_shape=(299, 299, 3))
    base_model.trainable = False

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(len(class_names), activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    model_save_path = os.path.join(MODEL_DIR, f'best_inception_fold_{fold}.keras')
    checkpoint = ModelCheckpoint(model_save_path, monitor='val_accuracy', save_best_only=True, verbose=1)
    early_stop  = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = model.fit(
        train_generator, epochs=EPOCHS,
        validation_data=val_generator,
        callbacks=[early_stop, checkpoint], verbose=1
    )

    loss, accuracy = model.evaluate(test_generator, verbose=0)
    all_folds_accuracy.append(accuracy)
    print(f"📊 Fold {fold} — Test Accuracy: {accuracy * 100:.2f}%")

    with open(result_log_path, "a", encoding="utf-8") as f:
        f.write(f"Fold {fold}: {accuracy:.4f}\n")

    # ==========================================
    # 5. วาดและเซฟกราฟ
    # ==========================================
    plt.figure(figsize=(14, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.legend()
    plt.title(f'Fold {fold} Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Val Loss')
    plt.legend()
    plt.title(f'Fold {fold} Loss')

    plt.savefig(os.path.join(PLOT_DIR, f'accuracy_loss_fold_{fold}.png'))
    plt.close()

    predictions = model.predict(test_generator)
    y_pred = np.argmax(predictions, axis=1)
    cm = confusion_matrix(test_generator.classes, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - Fold {fold}')
    plt.savefig(os.path.join(PLOT_DIR, f'cm_fold_{fold}.png'))
    plt.close()

# ==========================================
# 6. สรุปผล
# ==========================================
mean_acc = np.mean(all_folds_accuracy)
std_acc  = np.std(all_folds_accuracy)

print(f"\n🎉 สรุปผล: โมเดลและกราฟทั้งหมดอยู่ใน: {RESULT_DIR}")
print(f"➡️  ความแม่นยำเฉลี่ย: {mean_acc * 100:.2f}% ± {std_acc * 100:.2f}%")

with open(result_log_path, "a", encoding="utf-8") as f:
    f.write(f"\nMean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}\n")