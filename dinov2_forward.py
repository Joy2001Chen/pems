import torch
import torch.nn as nn
from transformers import AutoModel

class DINOv2FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        #self.model = AutoModel.from_pretrained("facebook/dinov2-vitb14")
        self.model = torch.load("dinov2_feature_extractor.pt", map_location="cpu")

    def forward(self, x):
        with torch.no_grad():
            output = self.model(x)
            return output.last_hidden_state.mean(dim=1)
