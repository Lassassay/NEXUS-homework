import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import PowerNorm

# 设置图像大小（与 car.py 一致）
img_size = 128

# 生成单中心二维高斯人口密度热图（按照 car.py 的方式）
x = np.linspace(0, img_size - 1, img_size)
y = np.linspace(0, img_size - 1, img_size)
X, Y = np.meshgrid(x, y)

center_x = np.random.uniform(0, img_size - 1)
center_y = np.random.uniform(0, img_size - 1)
sigma = np.random.uniform(img_size * 0.12, img_size * 0.22)
amplitude = np.random.uniform(0.6, 1.0)

pop_map = amplitude * np.exp(-((X - center_x)**2 + (Y - center_y)**2) / (2 * sigma**2))
pop_map = np.clip(pop_map, 0, None)
pop_map = (pop_map - pop_map.min()) / (pop_map.max() - pop_map.min() + 1e-8)

# 显示图像
plt.figure(figsize=(6, 6))
plt.imshow(pop_map, cmap='gray', vmin=0, vmax=1)
plt.title(f'Generated Population Heatmap\nCenter: ({center_x:.1f}, {center_y:.1f})')
plt.colorbar()
plt.axis('off')
plt.show()
