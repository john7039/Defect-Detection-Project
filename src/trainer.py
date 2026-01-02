import torch
import torch.nn as nn
from tqdm import tqdm # 진행바 표시
import os

class Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, device, save_dir='./saved_models'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.save_dir = save_dir
        
        os.makedirs(self.save_dir, exist_ok=True)

    def train_one_epoch(self):
        self.model.train() # 학습 모드 전환
        running_loss = 0.0
        correct = 0
        total = 0
        
        # tqdm으로 진행률 표시
        pbar = tqdm(self.train_loader, desc="Training")
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()      # 기울기 초기화
            outputs = self.model(images)    # 모델 예측
            loss = self.criterion(outputs, labels) # 오차 계산
            
            loss.backward()  # 역전파
            self.optimizer.step() # 가중치 갱신
            
            # 통계 계산
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # 진행바에 실시간 Loss/Acc 표시
            pbar.set_postfix({'loss': running_loss/total, 'acc': 100 * correct / total})
            
        return running_loss / len(self.train_loader), 100 * correct / total

    def validate(self):
        self.model.eval() # 평가 모드 전환 (Dropout 끔)
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad(): # 검증 땐 기울기 계산 안 함 (메모리 절약)
            for images, labels in tqdm(self.val_loader, desc="Validating"):
                images, labels = images.to(self.device), labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        return running_loss / len(self.val_loader), 100 * correct / total

    def fit(self, epochs):
        best_acc = 0.0
        print(f"🚀 학습 시작! (Device: {self.device})")
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            # 1. 학습
            train_loss, train_acc = self.train_one_epoch()
            
            # 2. 검증
            val_loss, val_acc = self.validate()
            
            print(f"📊 Result: Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            
            # 3. 모델 저장 (신기록 갱신 시에만)
            if val_acc > best_acc:
                print(f"✅ 최고 성능 갱신! ({best_acc:.2f}% -> {val_acc:.2f}%) 모델 저장 중...")
                best_acc = val_acc
                torch.save(self.model.state_dict(), os.path.join(self.save_dir, 'best_model.pth'))
        
        print("\n🏆 학습 완료. Best Validation Accuracy: {:.2f}%".format(best_acc))