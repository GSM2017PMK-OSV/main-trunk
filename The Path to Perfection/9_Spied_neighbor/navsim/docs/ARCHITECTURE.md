# Архитектура

## Слои

1. **Сенсоры** (`imu.py`, `rtk.py`, `dvl.py`, `echo.py`, `acoustic.py`)
   — генерируют измерения `(z, R)`.
2. **Фильтр** (`filter.py`) — EKF 18D, асинхронные обновления.
3. **Рой** (`swarm/`) — агенты, консенсус, формации, связь.
4. **Визуализация** (`viz/`) — 2D/3D графики.

## Поток данных
state_true ──▶ sensors ──▶ (z, R) ──▶ EKF ──▶ state_hat
▲
│
swarm/consensus

```

## Агент роя

```python
class Agent:
    state: np.ndarray      # 18D
    P: np.ndarray          # 18x18
    neighbors: list[int]
    def step(self, dt, sensors, comms): ...
```

Распределённый EKF (Consensus EKF)

Каждый агент i:

1. Прогноз: x_i^- = Φ x_i, P_i^- = Φ P_i Φ^T + Q.
2. Локальное обновление по своим сенсорам.
3. Консенсус с соседями:
   ```
   x_i ← x_i + ε Σ_j (x_j - x_i)
   P_i ← P_i + ε Σ_j (P_j - P_i)
   ```
4. Повтор 3 k раз (k — степень связности графа).

```

---

## `docs/MATH.md`

```markdown
# Математика

## Системы координат
- WGS-84 ↔ ECEF ↔ NED (см. `frames.py`)
- Кватернион q = [w, x, y, z], R(q) ∈ SO(3)

## Механизация INS
```

ṙ = v
v̇ = R f + g - (2Ω_ie + Ω_en) × v
Ṙ = R [ω]× - [ω_in]× R

```

## Модель ошибок
```

ω̃ = ω + b_g + η_g
f̃ = f + b_a + η_a
ḃ_g = η_bg,  ḃ_a = η_ba

```

## Сенсоры
- RTK: `z = r + ε`, σ ≈ 1 см
- DVL: `z = R^T v + ε`, σ ≈ 0.02 м/с
- Эхолот: `z = h_апп - h_дна`, σ ≈ 0.5 м
- USBL: `r_a = R [cosα cosβ, sinα cosβ, sinβ]^T`
- LBL: `R_j = ||r - r_j||`

## EKF
```

x⁻ = Φ x
P⁻ = Φ P Φ^T + Q
K  = P⁻ H^T (H P⁻ H^T + R)⁻¹
x  = x⁻ + K (z - H x⁻)
P  = (I - K H) P⁻

```

## Рой
- Консенсус: `x_i ← x_i + ε Σ_j a_ij (x_j - x_i)`
- Формация: `x_i^des = x_leader + R_leader d_i`
- Связность: граф G = (V, E), лапласиан L = D - A
