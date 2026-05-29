import torch
import torch.nn as nn
import torchvision.models as models


class GazeResNet18(nn.Module):
    """
    Simple gaze regression model based on ResNet18.
    Input: [B, 3, 224, 224] face image
    Output: [B, 2] -> (XCam, YCam)
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, 2)  # output XCam, YCam

    def forward(self, x):
        return self.backbone(x)
