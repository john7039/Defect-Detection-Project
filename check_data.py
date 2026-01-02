# check_data.py
from src.dataset import create_dataloaders

# "data" 폴더 안에 "archive" 폴더가 들어있는 구조이므로 root는 './data'로 주면 됨
DATA_DIR = './data' 

try:
    train_loader, val_loader, class_names = create_dataloaders(DATA_DIR, batch_size=4)
    print(f"🎉 성공! Train: {len(train_loader.dataset)}장, Valid: {len(val_loader.dataset)}장")
    print(f"클래스 이름: {class_names}") # ['Negative', 'Positive'] 나와야 함
except Exception as e:
    print(f"오류: {e}")