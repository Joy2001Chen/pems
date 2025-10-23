import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from transformers import AutoImageProcessor
from dinov2_forward import DINOv2FeatureExtractor

# 初始化模型和预处理器
#processor = AutoImageProcessor.from_pretrained("facebook/dinov2-vitb14")
processor = torch.load("dinov2_feature_extractor.pt", map_location="cpu")
model = DINOv2FeatureExtractor()
model.eval()

# 读取图像
img = Image.open("your_image.png").convert("RGB")
inputs = processor(images=img, return_tensors="pt")

# 提取特征
with torch.no_grad():
    feat = model(inputs["pixel_values"])  # shape: [1, 768]

# 保存特征
np.save("feature.npy", feat.numpy())
print("Saved feature with shape:", feat.shape)
