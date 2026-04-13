import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal

# 1. 基础设置：128x128 网格
size = 128
x = np.linspace(0, size - 1, size)
y = np.linspace(0, size - 1, size)
X, Y = np.meshgrid(x, y)
pos = np.dstack((X, Y))

# 2. 随机生成 5~10 个正态分布（可调整）
n_distributions = np.random.randint(5, 11)  # 5-10个
heatmap_data = np.zeros((size, size))      # 初始化叠加矩阵

# 3. 逐个生成独立中心点、独立方差的分布并叠加
for _ in range(n_distributions):
    # 随机中心点
    cx = np.random.uniform(0, size - 1)
    cy = np.random.uniform(0, size - 1)
    mean = [cx, cy]
    
    # 每个分布 独立随机方差（2~10，保证扩散自然）
    var = np.random.uniform(2, 10)
    cov = [[var, 0], [0, var]]  # 独立协方差矩阵
    
    # 生成该分布密度并叠加
    rv = multivariate_normal(mean, cov)
    heatmap_data += rv.pdf(pos)

# 4. 关键：非线性映射规则 + 归一化
# 目标：让 0.8-1.0 范围的密度变化更明显
heatmap_data = heatmap_data / np.max(heatmap_data)  # 0~1

# 应用指数变换（映射规则）：增强高密度区域的对比度
# 使用 x^1.5 让高值区域更宽，颜色变化更剧烈
heatmap_data = np.power(heatmap_data, 1.5)

# 缩放并偏移，确保最小值 > 0.1，最大值为 1.0
min_val = np.min(heatmap_data)
heatmap_data = (heatmap_data - min_val) / (1.0 - min_val + 1e-8) * 0.89 + 0.11

# 5. 绘图
plt.figure(figsize=(8, 8))
im = plt.imshow(heatmap_data, cmap='gray', interpolation='bilinear', vmin=0, vmax=1)
plt.colorbar(im, shrink=0.8)
plt.title(f'128×128 | 归一化热力图', fontsize=14)
plt.xticks([])
plt.yticks([])
plt.tight_layout()
plt.show()

# 打印验证（确保满足要求）
print(f"生成分布数量：{n_distributions}")
print(f"热力图最小值：{np.min(heatmap_data):.4f}")
print(f"热力图最大值：{np.max(heatmap_data):.4f}")