import os
import shutil
import random

# Đường dẫn tới thư mục chứa ảnh ban đầu
source_dir = r"D:\HocPython\deep learning\Computer Vision\Face Mask Detection Project\data\without_mask"

# Đường dẫn tới thư mục train và test
train_dir = r"D:\HocPython\deep learning\Computer Vision\Face Mask Detection Project\data\without_mask_train"
test_dir = r"D:\HocPython\deep learning\Computer Vision\Face Mask Detection Project\data\without_mask_test"

# Tỷ lệ test
test_ratio = 0.2

# Tạo thư mục train/test nếu chưa tồn tại
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

# Lấy toàn bộ danh sách ảnh
all_images = [f for f in os.listdir(source_dir)
              if os.path.isfile(os.path.join(source_dir, f))]

# Xáo trộn
random.shuffle(all_images)

# Tính số lượng ảnh cho test
test_size = int(len(all_images) * test_ratio)

# Chia danh sách ảnh
test_images = all_images[:test_size]
train_images = all_images[test_size:]

# Copy vào thư mục test
for img in test_images:
    shutil.copy(os.path.join(source_dir, img), os.path.join(test_dir, img))

# Copy vào thư mục train
for img in train_images:
    shutil.copy(os.path.join(source_dir, img), os.path.join(train_dir, img))

print("Done!")
print(f"Tổng số ảnh: {len(all_images)}")
print(f"Số ảnh train: {len(train_images)}")
print(f"Số ảnh test: {len(test_images)}")
