
# 使用加权采样器的代码示例
import torch
from torch.utils.data import WeightedRandomSampler
import yaml

# 加载权重
with open('sample_weights.yaml', 'r') as f:
    config = yaml.safe_load(f)

weights = [config['weights'].get(img, 0.1) for img in dataset.image_files]
sampler = WeightedRandomSampler(
    weights=weights,
    num_samples=len(weights),
    replacement=True
)

dataloader = DataLoader(dataset, batch_size=16, sampler=sampler)
