import os
import random
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset

class MultiScaleSimCLRDataset(Dataset):
    def __init__(self, root_dir, scales=[1.0, 0.5, 0.25], transform=None):
        self.image_paths = [
            os.path.join(root_dir, f) for f in os.listdir(root_dir)
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.tif'))
        ]
        self.scales = scales
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path).convert('RGB')

        # 随机选择两个不同尺度
        scale1, scale2 = random.sample(self.scales, 2)
        w, h = img.size
        img1 = img.resize((int(w * scale1), int(h * scale1)), Image.BICUBIC)
        img2 = img.resize((int(w * scale2), int(h * scale2)), Image.BICUBIC)

        # 随机增强
        if self.transform:
            x_i = self.transform(img1)
            x_j = self.transform(img2)
        else:
            x_i, x_j = img1, img2

        return x_i, x_j
