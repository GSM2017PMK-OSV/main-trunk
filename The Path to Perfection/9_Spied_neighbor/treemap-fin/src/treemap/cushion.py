from __future__ import annotations
import math

def profile(t: float) -> float:
    """Параболический профиль подушки: 0 на краях, 1 в центре."""
    if t <= 0.0 or t >= 1.0:
        return 0.0
    return 4.0 * t * (1.0 - t)


def profile_deriv(t: float) -> float:
    """Производная профиля."""
    return 4.0 * (1.0 - 2.0 * t)


def cushion_height(x: float, y: float, rect: tuple[float, float, float, float],
                   gamma: float = 0.7, depth: int = 0) -> float:
    rx, ry, rw, rh = rect
    if rw <= 0 or rh <= 0:
        return 0.0
    tx = (x - rx) / rw
    ty = (y - ry) / rh
    return (gamma ** depth) * profile(tx) * profile(ty)


def cushion_normal(x: float, y: float, rect: tuple[float, float, float, float],
                   gamma: float = 0.7, depth: int = 0) -> tuple[float, float, float]:
    rx, ry, rw, rh = rect
    if rw <= 0 or rh <= 0:
        return (0.0, 0.0, 1.0)
    tx = (x - rx) / rw
    ty = (y - ry) / rh
    c = gamma ** depth
    zx = c * profile_deriv(tx) / rw * profile(ty)
    zy = c * profile(tx) * profile_deriv(ty) / rh
    nx, ny, nz = -zx, -zy, 1.0
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    return (nx / norm, ny / norm, nz / norm)


def lambert(normal: tuple[float, float, float],
            light: tuple[float, float, float] = (-0.4, -0.6, 0.8),
            ambient: float = 0.35, diffuse: float = 0.65) -> float:
    nx, ny, nz = normal
    lx, ly, lz = light
    ln = math.sqrt(lx * lx + ly * ly + lz * lz) or 1.0
    dot = max(0.0, (nx * lx + ny * ly + nz * lz) / ln)
    return min(1.0, ambient + diffuse * dot)
