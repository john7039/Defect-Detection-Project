#  Vision Transformer 기반 산업용 표면 결함 탐지 (Defect Detection)

![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Swin Transformer](https://img.shields.io/badge/Model-Swin_Transformer-blue)
![MPS](https://img.shields.io/badge/Hardware-Apple_Silicon_MPS-gray)

## 1.  Project Overview (프로젝트 개요)
제조 공정에서 발생하는 제품의 표면 결함(Crack, Scratch 등)은 제품의 품질과 안전에 직결됩니다. 본 프로젝트는 육안 검사에 의존하던 기존 방식을 자동화하기 위해 **딥러닝(Deep Learning)** 기술을 도입하였습니다.

기존 CNN 모델의 한계인 지역적 특징(Local Feature) 의존성을 극복하기 위해, 전체적인 문맥을 파악하는 **Vision Transformer(Swin Transformer)** 모델을 적용하여 미세한 결함까지 정확하게 탐지하는 시스템을 구축했습니다.

---

## 2.  Goals & Features (목표 및 특징)

###  Project Goal
* **자동화:** 육안 검사를 대체할 수 있는 고정확도 이진 분류(Pass/Fail) 모델 개발
* **경량화:** 현장 적용을 고려한 Tiny 모델 기반의 빠른 추론 속도 확보
* **최적화:** Mac(Apple Silicon) 환경에서의 학습 효율성 극대화

###  Dataset
* **데이터셋 명:** Industrial Surface Defect Dataset (예: NEU-DET 변형)
* **구성:** `Normal`(정상) / `Defect`(불량) 두 가지 클래스로 구성된 이미지 데이터
* **전처리:** `Albumentations`를 활용한 기하학적 증강(Augmentation) 적용

---

## 3.  Tech Stack (사용 기술)

| Category | Technology | Description |
| :--- | :--- | :--- |
| **Language** | Python 3.10 | 안정성 및 라이브러리 호환성 확보 |
| **Framework** | PyTorch | 딥러닝 모델 설계 및 학습 파이프라인 구축 |
| **Model** | **Swin Transformer** | `timm` 라이브러리의 Pre-trained 모델을 활용한 전이 학습 |
| **Hardware** | **Apple Silicon (MPS)** | `mps` 가속을 통한 학습 속도 최적화 (GPU Utilization) |
| **VCS** | Git & GitHub | 모듈 단위 형상 관리 및 버전 제어 |

---

## 4.  Directory Structure (폴더 구조)
유지보수와 확장성을 고려하여 데이터 처리, 모델 설계, 학습 로직을 모듈화(Modularization) 하였습니다.

```bash
 Defect-Detection-Project
 ┣ src
 ┃ ┣  dataset.py       # 데이터 로드 및 전처리 (CustomDataset)
 ┃ ┣  model.py         # Swin Transformer 모델 정의 및 Head 수정
 ┃ ┗  trainer.py       # 학습(Train) 및 검증(Val) 엔진
 ┣  train.py           # 하이퍼파라미터 설정 및 학습 실행 (Main)
 ┣  inference.py       # 단일 이미지 추론 테스트
 ┣  check_data.py      # 데이터 무결성 검사 도구
 ┗  requirements.txt   # 의존성 패키지 목록
```

---

## 5.  Key Features & Optimization (기능 및 최적화)

### 1) 판단 로직 (Decision Logic)
본 시스템은 제조 표면 이미지를 입력받아 다음과 같은 과정을 거쳐 결함 유무를 판단합니다.
1.  **Input:** 이미지를 `224x224` 크기로 리사이징하고 정규화(Normalize)를 수행합니다.
2.  **Feature Extraction:** **Swin Transformer**의 계층적 구조(Hierarchical Architecture)를 통과하며, 이미지의 전체적인 문맥(Global Context)과 미세한 결함 패턴(Local Feature)을 동시에 추출합니다.
3.  **Classification:** 추출된 특징맵(Feature Map)을 최종 분류기(Head)에 통과시켜 **Pass(정상)** 또는 **Fail(불량)** 확률을 계산합니다.

### 2) 성능 최적화 (Optimization)
* **MPS 가속 (Mac OS):** NVIDIA GPU가 없는 Apple Silicon(M1/M2) 환경에서도 빠른 학습이 가능하도록 `torch.backends.mps`를 활용하여 Metal 가속을 적용했습니다.
* **Best Model Checkpoint:** 학습 중 검증 데이터셋(Validation Set)에 대한 손실(Loss)이 가장 낮은 시점의 모델 가중치를 자동으로 저장하여 **과적합(Overfitting)**을 방지합니다.
* **Data Pipeline 효율화:** `Albumentations` 라이브러리를 적용하여 학습 시 실시간으로 데이터를 회전(Rotate)하거나 뒤집는(Flip) 등 증강 작업을 수행합니다.

---

## 6. How to Run (실행 방법)

### 1) 환경 설정 (Installation)
```bash
# 1. 저장소 복제
git clone [https://github.com/john7039/Defect-Detection-Project.git](https://github.com/john7039/Defect-Detection-Project.git)
cd Defect-Detection-Project

# 2. 필요 라이브러리 설치
pip install -r requirements.txt

# 3. 모델 학습(Training)
python train.py
(학습이 완료되면 프로젝트 폴더에 'best_model.pth' 파일 생성)

# 4. 추론 테스트(Inference)
# 사용법: python inference.py --image_path "이미지_경로"
python inference.py --image_path "./data/test/Defect/crack_sample.jpg"

결과 예시: [Result] Defect Detected (Confidence: 99.8%)
```


---

## 7.  Experiment Results (실험 결과)

### Inference Demo (실제 테스트 결과)
학습된 모델을 사용하여 실제 표면 이미지를 추론한 결과, **100%의 확신도(Confidence)**로 정상/불량을 정확하게 판별했습니다.

* **Test Environment:** Apple Silicon (Mac Local)
* **Terminal Output:**
```bash
(venv) john@Mac Defect-Detection-Project % python inference.py --image_path "data/archive/Negative/12000.jpg"
🔄 모델 로딩 중... (./saved_models/best_model.pth)

🔍 분석 결과: Negative (정상)
📊 확신도(Confidence): 100.00%
```

---

## 8. Future Improvements (개선 방향)
이 프로젝트를 실제 산업 현장에서 사용할 수 있는 수준으로 발전시키기 위해 다음 기능을 추가할 계획입니다.

1.  **GUI Dashboard:**
    * `PyQt` 또는 `Streamlit`을 활용하여 비전문가도 쉽게 이미지를 업로드하고 판정 결과를 확인할 수 있는 사용자 인터페이스 개발.
2.  **Explainable AI (XAI):**
    * `Grad-CAM` 기법을 적용하여, AI가 이미지의 **어느 부분(Crack/Scratch)**을 보고 불량으로 판단했는지 시각화(Heatmap)하는 기능 추가.
3.  **Docker Deployment:**
    * 실행 환경의 일관성을 위해 Docker Container로 패키징하여, 어느 컴퓨터에서든 즉시 실행 가능한 배포 환경 구축.


 
 
















 
 
 