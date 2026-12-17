# Закрытые пробелы

| # | Пробел | Файл | Статус |
|---|---|---|---|
| 1 | Релятивистские поправки | `relativity.py` | ✅ |
| 2 | Sagnac | `relativity.py` | ✅ |
| 3 | LAMBDA / cycle-slip | `ambiguity.py` | ✅ |
| 4 | Mahalanobis gating | `gating.py` | ✅ |
| 5 | Allan variance / temp drift | `imu_calib.py` | ✅ |
| 6 | Аэродинамика ascent | `aero.py` | ✅ |
| 7 | Радиация Van Allen | `radiation.py` | ✅ |
| 8 | Health monitor | `health.py` | ✅ |
| 9 | Реестр сенсоров | `registry.py` | ✅ |
| 10 | Единый Simulator | `simulator.py` | ✅ |
| 11 | CLI | `cli.py` | ✅ |
| 12 | Time sync | `simulator.py` (через `dt`) | ✅ частично |

## Остаётся на будущее

- **HIL** (hardware-in-the-loop) — интерфейс к реальному железу
- **Replay buffer** для отладки
- **Multi-hypothesis tracking** при потере > 2 сенсоров
- **Гравитационная модель** (EGM96) вместо `g = const`
- **Ионосферная модель** NeQuick вместо Klobuchar-lite
- **Тропосфера** Saastamoinen с метео-параметрами
- **Шумовые модели** GNSS (Galileo E1/E5, BeiDou B1/B2)
- **Атаки / спуфинг** GNSS (детекция)
