import torch
from torch.utils.data import Dataset, DataLoader
import os
import pickle
import numpy as np
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

class FaceMark_Dataset(Dataset):
    def __init__(self, root, train=True, transform = None):
        self.image_paths = []
        self.labels = []
        self.categories = ["with_mask","without_mask"]
        self.transform = transform
        data_path = os.path.join(root,"face_mask")

        if train:
            data_path = os.path.join(data_path,"train")
        else:
            data_path = os.path.join(data_path,"test")

        for i, category in enumerate(self.categories):
            data_files = os.path.join(data_path, category)
            for item in os.listdir(data_files):
                path = os.path.join(data_files, item)
                self.image_paths.append(path)
                self.labels.append(i)

    def __len__(self):
        return  len(self.labels)

    def __getitem__(self, index):
        image_path = self.image_paths[index]

        # Dùng with để đảm bảo ảnh luôn được đóng đúng cách
        with Image.open(image_path) as img:
            # Chuyển sang RGB đúng chuẩn
            if img.mode == "P":
                img = img.convert("RGBA").convert("RGB")
            elif img.mode == "RGBA":
                img = img.convert("RGB")
            elif img.mode != "RGB":
                img = img.convert("RGB")

            if self.transform:
                img = self.transform(img)

        # img lúc này là ảnh đã convert và KHÔNG còn giữ file open
        label = self.labels[index]
        return img, label

if __name__ == '__main__':
    transform = Compose([
        Resize((224, 224)),
        ToTensor(),
    ])
    dataset = FaceMark_Dataset(root="./data", train=True, transform=transform)
    train_dataloader = DataLoader(
        dataset=dataset,
        batch_size=4,
        shuffle=True
    )
    for images, labels in train_dataloader:
        print(images.shape)
        print(labels)