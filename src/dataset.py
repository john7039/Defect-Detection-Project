import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from glob import glob

IMG_EXTENSIONS = ['.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG', '.bmp', '.BMP']

class DefectDataset(Dataset):
    def __init__(self, file_paths, labels, transform=None):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        file_path = self.file_paths[idx]
        label = self.labels[idx]

        # 이미지 로드 (BGR -> RGB)
        image = cv2.imread(file_path)
        if image is None:
            # 혹시 깨진 이미지가 있을 경우 대비
            print(f"⚠️ 이미지 로드 실패: {file_path}")
            return torch.zeros((3, 224, 224)), torch.tensor(label, dtype=torch.long)
            
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return image, torch.tensor(label, dtype=torch.long) # 이진 분류여도 long 타입 유지

def get_transforms(mode='train', img_size=224):
    if mode == 'train':
        return A.Compose([
            A.Resize(height=img_size, width=img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

def create_dataloaders(data_dir, batch_size=32, img_size=224, val_split=0.2, seed=42):
    """
    수정된 구조: data_dir/archive/Negative, data_dir/archive/Positive
    """
    # 1. archive 폴더 안으로 진입
    archive_dir = os.path.join(data_dir, 'archive')
    
    # 2. 명시적인 라벨 매핑 (Negative=0, Positive=1)
    # 보통 표면 결함 데이터셋에서 Positive는 '결함 있음'을 뜻합니다.
    class_map = {'Negative': 0, 'Positive': 1} 
    class_names = ['Negative', 'Positive']
    
    all_image_paths = []
    all_labels = []

    print(f"📂 데이터 검색 경로: {archive_dir}")

    for cls_name, label_idx in class_map.items():
        cls_dir = os.path.join(archive_dir, cls_name)
        if not os.path.exists(cls_dir):
            print(f"❌ 폴더를 찾을 수 없음: {cls_dir}")
            continue
            
        # 해당 폴더의 이미지 파일 수집
        cls_files = []
        for ext in IMG_EXTENSIONS:
            cls_files.extend(glob(os.path.join(cls_dir, f"*{ext}")))
        
        print(f"   - {cls_name} (Label {label_idx}): {len(cls_files)}장 발견")
        
        all_image_paths.extend(cls_files)
        all_labels.extend([label_idx] * len(cls_files))

    if len(all_image_paths) == 0:
        raise ValueError("이미지를 하나도 찾지 못했습니다! 경로를 다시 확인해주세요.")

    # Train / Validation 분리
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        all_image_paths, all_labels, test_size=val_split, stratify=all_labels, random_state=seed
    )

    train_dataset = DefectDataset(train_paths, train_labels, transform=get_transforms('train', img_size))
    val_dataset = DefectDataset(val_paths, val_labels, transform=get_transforms('valid', img_size))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0) # 맥/윈도우 충돌 방지위해 workers=0 추천
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, class_names