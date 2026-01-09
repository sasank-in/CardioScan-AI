import os
import random
import shutil
from tqdm import tqdm

random.seed(42)

src_dir = "/content/drive/MyDrive/fi-pro"   # change if needed
dst_dir = "/content/drive/MyDrive/xray_cls_dataset_split"

train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

classes = os.listdir(src_dir)

for split in ["train", "val", "test"]:
    for cls in classes:
        os.makedirs(os.path.join(dst_dir, split, cls), exist_ok=True)

for cls in classes:
    cls_path = os.path.join(src_dir, cls)
    images = os.listdir(cls_path)
    random.shuffle(images)

    n = len(images)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_imgs = images[:n_train]
    val_imgs = images[n_train:n_train + n_val]
    test_imgs = images[n_train + n_val:]

    for img in train_imgs:
        shutil.copy2(os.path.join(cls_path, img), os.path.join(dst_dir, "train", cls, img))

    for img in val_imgs:
        shutil.copy2(os.path.join(cls_path, img), os.path.join(dst_dir, "val", cls, img))

    for img in test_imgs:
        shutil.copy2(os.path.join(cls_path, img), os.path.join(dst_dir, "test", cls, img))

print("Dataset split completed!")