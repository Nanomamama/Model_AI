import os

def rename_in_folder(target_path):
    count = 0
    # ใช้ os.walk เพื่อเข้าไปจัดการทุกโฟลเดอร์ย่อย (train/test และโฟลเดอร์พันธุ์มะม่วง)
    for root, dirs, files in os.walk(target_path):
        for filename in files:
            if " - Copy" in filename:
                new_name = filename.replace(" - Copy", "")
                old_file_path = os.path.join(root, filename)
                new_file_path = os.path.join(root, new_name)
                
                # จัดการกรณีชื่อซ้ำ
                base, extension = os.path.splitext(new_name)
                counter = 1
                while os.path.exists(new_file_path):
                    new_file_path = os.path.join(root, f"{base}_{counter}{extension}")
                    counter += 1
                
                os.rename(old_file_path, new_file_path)
                count += 1
    return count

# --- แก้ไข Path ตรงนี้ให้เป็น fold_1 ของคุณ ---
target_fold = r'C:\imagemango\CrossValidation_Result\fold_5'

if os.path.exists(target_fold):
    print(f"กำลังเริ่มเปลี่ยนชื่อไฟล์ใน: {target_fold}")
    result = rename_in_folder(target_fold)
    print(f"\n--- สรุปผลสำหรับ {os.path.basename(target_fold)} ---")
    print(f"เปลี่ยนชื่อไฟล์ไปแล้วทั้งหมด: {result} ไฟล์")
else:
    print("หาโฟลเดอร์ไม่เจอ กรุณาตรวจสอบ Path อีกครั้งครับ")