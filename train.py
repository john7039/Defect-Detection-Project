import torch
import torch.nn as nn
import torch.optim as optim
from src.dataset import create_dataloaders
from src.model import DefectClassifier
from src.trainer import Trainer

# === 하이퍼파라미터 설정 ===
DATA_DIR = './data'      
BATCH_SIZE = 32          
EPOCHS = 5               
LEARNING_RATE = 0.0001   

# 만약 여전히 너무 느리면 아래 'resnet18' 주석을 풀고 swin을 주석 처리해서 돌려보세요!
MODEL_NAME = 'swin_tiny_patch4_window7_224' 
# MODEL_NAME = 'resnet18' # 테스트용 가벼운 모델
# ========================

def main():
    # 1. 디바이스 설정 (Mac MPS / NVIDIA CUDA / CPU 자동 선택)
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"💻 사용 장치: NVIDIA GPU ({torch.cuda.get_device_name(0)})")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("💻 사용 장치: Apple Silicon GPU (MPS 가속 켜짐 🚀)")
    else:
        device = torch.device('cpu')
        print("💻 사용 장치: CPU (속도가 느릴 수 있음 🐢)")
    
    # 2. 데이터 로더 생성
    print("📂 데이터 로딩 중...")
    train_loader, val_loader, class_names = create_dataloaders(DATA_DIR, batch_size=BATCH_SIZE)
    print(f"   - 클래스: {class_names}")
    print(f"   - 학습 데이터: {len(train_loader.dataset)}장")
    print(f"   - 검증 데이터: {len(val_loader.dataset)}장")
    
    # 3. 모델 초기화
    print(f"🧠 모델 생성 중... ({MODEL_NAME})")
    model = DefectClassifier(model_name=MODEL_NAME, num_classes=len(class_names))
    model.to(device) # 모델을 해당 장치(MPS 등)로 이동
    
    # 4. 손실함수 & 최적화함수 설정
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    # 5. 트레이너 생성 및 학습 시작
    trainer = Trainer(model, train_loader, val_loader, criterion, optimizer, device)
    trainer.fit(epochs=EPOCHS)

if __name__ == '__main__':
    main()