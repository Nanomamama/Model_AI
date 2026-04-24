import sys
sys.stdout.reconfigure(encoding='utf-8')

import os
from PIL import Image

def scan_and_manage_by_fold(root_path):
    valid_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff'}

    summary = {}
    total_deleted = 0

    print(f"🔍 เริ่มสแกน: {root_path}")
    print("=" * 60)

    for fold in sorted(os.listdir(root_path)):
        fold_path = os.path.join(root_path, fold)
        if not os.path.isdir(fold_path):
            continue

        print(f"\n📂 กำลังสแกน {fold}")
        print("-" * 50)

        corrupted = []

        for split in ['train', 'test']:
            split_path = os.path.join(fold_path, split)
            if not os.path.exists(split_path):
                continue

            for cls in os.listdir(split_path):
                cls_path = os.path.join(split_path, cls)
                if not os.path.isdir(cls_path):
                    continue

                for file in os.listdir(cls_path):
                    file_path = os.path.join(cls_path, file)

                    print(f"กำลังเช็ค: {file[:40]}...", end='\r')

                    ext = os.path.splitext(file)[1].lower()
                    if ext not in valid_extensions:
                        continue

                    try:
                        with Image.open(file_path) as img:
                            img.verify()
                    except:
                        corrupted.append(file_path)

        # ===== แสดงผล =====
        print("\n" + "-" * 50)

        if not corrupted:
            print(f"✅ {fold} ไม่มีไฟล์เสีย")
            summary[fold] = 0
            continue

        print(f"⚠️ {fold} พบไฟล์เสีย {len(corrupted)} ไฟล์")
        for f in corrupted:
            print(f"  - {f}")

        # ===== ปุ่มตัดสินใจ =====
        choice = input(f"\n👉 ลบไฟล์เสียทั้งหมดใน {fold} ไหม? (y/n): ").lower()

        if choice == 'y':
            deleted = 0
            for f in corrupted:
                try:
                    os.remove(f)
                    deleted += 1
                except Exception as e:
                    print(f"❌ ลบไม่ได้: {e}")

            print(f"✅ ลบใน {fold} แล้ว {deleted} ไฟล์")
            summary[fold] = deleted
            total_deleted += deleted

        else:
            print(f"⏭ ข้าม {fold}")
            summary[fold] = 0

    # ===== สรุปรวม =====
    print("\n" + "=" * 60)
    print("📊 สรุปผลทั้งหมด")
    print("=" * 60)

    for fold, count in summary.items():
        print(f"{fold} → ลบ {count} ไฟล์")

    print("-" * 50)
    print(f"🔥 ลบรวมทั้งหมด: {total_deleted} ไฟล์")


# ==========================
# RUN
# ==========================
if __name__ == "__main__":
    ROOT = r"C:\imagemango\CrossValidation_Result"
    scan_and_manage_by_fold(ROOT)