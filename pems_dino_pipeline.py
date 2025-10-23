# 📦 安装依赖
!pip install -q transformers torchvision pandas

# 📁 导入必要模块
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image
from tqdm import tqdm
import torch
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel


# 🧹 步骤 1：解析原始 PeMS CSV 数据
df = pd.read_csv("pems_raw.csv", header=None)
df.columns = ['timestamp', 'detector_id'] + list(range(2, df.shape[1]))

def extract_occupancy(row):
    occ_values = []
    for i in range(9, len(row), 5):  # 假设每个 lane 数据跨度为 5
        try:
            occ = float(row[i])
            if not np.isnan(occ):
                occ_values.append(occ)
        except:
            continue
    return np.mean(occ_values) if occ_values else np.nan

df['occupancy'] = df.apply(extract_occupancy, axis=1)
df['timestamp'] = pd.to_datetime(df['timestamp'])

occupancy_matrix = df.pivot_table(index='timestamp', columns='detector_id', values='occupancy')
occupancy_matrix = occupancy_matrix.fillna(method='ffill').fillna(0)
occupancy_matrix = occupancy_matrix.iloc[:288]  # 可选：只取一天
occupancy_matrix.head()


# 🎨 步骤 2：生成热力图图像序列
os.makedirs("frames", exist_ok=True)

def save_heatmap(frame_vector, save_path, shape=(8, 8)):
    arr = frame_vector.values.reshape(shape)
    cmap = cm.viridis(arr)
    img = (cmap[:, :, :3] * 255).astype(np.uint8)
    Image.fromarray(img).save(save_path)

for i, (ts, row) in enumerate(occupancy_matrix.iterrows()):
    save_heatmap(row, f"frames/frame_{i:03d}.png", shape=(8, 8))


# 🧠 步骤 3：DINOv2 特征提取
processor = AutoImageProcessor.from_pretrained("facebook/dinov2-vitb14")
model = AutoModel.from_pretrained("facebook/dinov2-vitb14").cuda().eval()

image_paths = sorted([os.path.join("frames", f) for f in os.listdir("frames") if f.endswith(".png")])
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

features = []
with torch.no_grad():
    for path in tqdm(image_paths):
        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to("cuda")
        outputs = model(**inputs)
        feat = outputs.last_hidden_state.mean(dim=1)
        features.append(feat.cpu().numpy())

features = np.concatenate(features, axis=0)  # [T, C]
np.save("pems_dino_features.npy", features)
print("Feature shape:", features.shape)


# 🔁 步骤 4：时间模型示例（Transformer）
import torch.nn as nn

class TemporalTransformer(nn.Module):
    def __init__(self, dim=768, seq_len=12, num_layers=2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.head = nn.Linear(dim, 1)  # 可改为分类数

    def forward(self, x):
        x = x.permute(1, 0, 2)  # [T, B, C]
        x = self.transformer(x)
        x = x.mean(0)
        return self.head(x)

model = TemporalTransformer().cuda()


