import torch
import cv2
import argparse
import albumentations as A
from albumentations.pytorch import ToTensorV2
from src.model import DefectClassifier

# 설정
MODEL_PATH = './saved_models/best_model.pth' # 학습 후 저장된 모델 경로
IMG_SIZE = 224
DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

def get_transform():
    return A.Compose([
        A.Resize(height=IMG_SIZE, width=IMG_SIZE),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def predict(image_path):
    # 1. 모델 로드
    print(f"🔄 모델 로딩 중... ({MODEL_PATH})")
    model = DefectClassifier(num_classes=2) # 학습할 때와 똑같은 설정
    
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    except FileNotFoundError:
        print("❌ 오류: 학습된 모델 파일(best_model.pth)이 없습니다! 먼저 train.py를 실행하세요.")
        return

    model.to(DEVICE)
    model.eval()

    # 2. 이미지 전처리
    image = cv2.imread(image_path)
    if image is None:
        print("❌ 이미지를 찾을 수 없습니다.")
        return
    
    original_image = image.copy() # 시각화용 복사
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    transform = get_transform()
    img_tensor = transform(image=image)['image'].unsqueeze(0).to(DEVICE) # (1, 3, 224, 224)

    # 3. 추론 (Inference)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1) # 확률 계산
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_idx].item() * 100

    # 4. 결과 출력
    class_names = ['Negative (정상)', 'Positive (불량)']
    result = class_names[pred_idx]
    
    print(f"\n🔍 분석 결과: {result}")
    print(f"📊 확신도(Confidence): {confidence:.2f}%")
    
    return result, confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_path', type=str, required=True, help='테스트할 이미지 경로')
    args = parser.parse_args()
    
    predict(args.image_path)