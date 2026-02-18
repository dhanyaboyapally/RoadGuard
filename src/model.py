import torch
import torch.nn as nn
from torchvision.models.video import r3d_18, R3D_18_Weights

class VideoRiskModel(nn.Module):
    def __init__(self, pretrained=True, num_classes=1, dropout=0.5):
        super(VideoRiskModel, self).__init__()
        
        # Load weights if pretrained
        weights = R3D_18_Weights.DEFAULT if pretrained else None
        self.backbone = r3d_18(weights=weights)
        
        # Replace the head
        # The original fc layer is: (fc): Linear(in_features=512, out_features=400, bias=True)
        in_features = self.backbone.fc.in_features
        
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes) 
            # Output is raw logits or continuous value. 
            # Sigmoid/Softmax should be applied in loss function or inference.
        )
        
    def forward(self, x):
        # x shape: (B, C, T, H, W)
        return self.backbone(x)
