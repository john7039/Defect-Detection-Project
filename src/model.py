# src/model.py 앞부분 수정
import torch
import torch.nn as nn
import timm

class DefectClassifier(nn.Module):
    # num_classes 기본값을 6에서 2로 변경!
    def __init__(self, model_name='swin_tiny_patch4_window7_224', num_classes=2, pretrained=True):
        super(DefectClassifier, self).__init__()
        self.model = timm.create_model(model_name, pretrained=pretrained)
        
        n_inputs = self.model.get_classifier().in_features
        self.model.reset_classifier(num_classes)

    def forward(self, x):
        return self.model(x)