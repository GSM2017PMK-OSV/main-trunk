import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

# --- 1. Вершины тессеракта: все комбинации (±1, ±1, ±1, ±1) ---
verts = np.array([[sx, sy, sz, sw]
                  for sx in (-1, 1) for sy in (-1, 1)
                  for sz in (-1, 1) for sw in (-1, 1)], dtype=float)

# Рёбра: пары вершин, отличающиеся ровно одной координатой
edges = [(i, j) for i in range(16) for j in range(i + 1, 16)
         if sum(verts[i] != verts[j]) == 1]

# --- 2. Матрица поворота 4x4 в заданной плоскости (i, j) ---
def rot4(i, j, theta):
    R = np.eye(4)
    c, s = np.cos(theta), np.sin(theta)
    R[i, i] = c; R[i, j] = -s
    R[j, i] = s; R[j, j] = c
    return R

# --- 3. Перспективная проекция по четвёртой оси ---
def project(points, dist=3.0):
    x, y, z, w = points.T
    scale = dist / (dist - w)          # 4D -> 3D (перспективно)
    return np.column_stack((x * scale, y * scale, z * scale))

# --- 4. Анимация: вращение в плоскостях XW и YZ ---
fig = plt.figure(figsize=(6, 6), facecolor='black')
ax = fig.add_subplot(111, projection='3d', facecolor='black')
ax.set_axis_off()
ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_zlim(-1.6, 1.6)
lines = [ax.plot([], [], [], lw=1.2, color='#4fc3f7')[0] for _ in edges]

def update(frame):
    t = frame * 0.05
    R = rot4(3, 0, t) @ rot4(2, 1, t * 0.7)   # XW и YZ
    pts3 = project(verts @ R.T)
    # лёгкий поворот камеры в 3D, чтобы сцену было видно со всех сторон
    ax.view_init(elev=20, azim=frame * 1.5)
    for line, (i, j) in zip(lines, edges):
        line.set_data(pts3[[i, j], 0], pts3[[i, j], 1])
        line.set_3d_properties(pts3[[i, j], 2])
    return lines

anim = FuncAnimation(fig, update, frames=120, interval=50, blit=False)
anim.save('tesseract.gif', writer=PillowWriter(fps=20))
print('GIF сохранён:', 'tesseract.gif')
