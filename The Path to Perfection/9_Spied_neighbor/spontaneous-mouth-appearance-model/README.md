# Spontaneous Mouth Appearance Model (SMAM)

Математическая модель феномена «вдруг откуда ни возьмись появился в рот».

## Уровни модели

| # | Модуль | Уровень |
|---|--------|---------|
| 1 | `geometry` | level-set геометрия ротовой полости |
| 2 | `birth` | туннельная вероятность появления |
| 3 | `transport` | уравнение переноса с источником |
| 4 | `stochastic` | СДУ Ито, Фоккер–Планк |
| 5 | `acoustics` | акустический импульс («ебись») |
| 6 | `thermal` | теплопроводность, энтропия |
| 7 | `neuro` | нейронная популяция, «не успели» |
| 8 | `relativity` | причинность, ИСО |
| 9 | `quantum` | когерентность, декогеренция |
| 10 | `information` | энтропия Шеннона, Ландауэр |
| 11 | `game` | репликаторная динамика |
| 12 | `epidemiology` | ветвящийся процесс |
| 13 | `observation` | обратная задача, PSF |
| 14 | `integrate` | сводная система |

## Установка

```bash
git clone <repo>
cd spontaneous-mouth-appearance-model
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
