# Космический сегмент

## Переход фаз

| Фаза | Высота | Сенсоры |
|---|---|---|
| UNDERWATER | < -1 м | IMU, DVL, эхолот, LBL, USBL |
| SURFACE | -1…100 м | IMU, RTK, DVL, эхолот, USBL |
| ASCENT | 100 м…100 км | IMU, GNSS, star tracker, GNSS-RO |
| ORBIT | > 100 км | IMU, GNSS, star tracker, GNSS-RO, GNSS-R, XNAV |

## Орбитальная механика

- Кеплер: `kepler_to_rv(a, e, i, Ω, ω, ν)`
- J2: `j2_acceleration(r)`
- Прогноз: `propagate_kepler`, `propagate_j2`
- Гоман: `hohmann_delta_v(r1, r2)`

## Multi-GNSS

- GPS (20200 км), GLONASS (19100 км), Galileo (23222 км), BeiDou (21528 км)
- Псевдодальность: `ρ = ||r_s - r_r|| + c·δt + ионо + тропо + шум`
- DOP: `GDOP = sqrt(trace((H^T H)^{-1}))`
- Least-squares: `Δx = (H^T H)^{-1} H^T Δρ`

## GNSS-RO (радиозатмение)

- Луч касается атмосферы → угол рефракции `α(p)`
- Профиль температуры/влажности по `α(p)`

## GNSS-R (рефлектометрия)

- Зеркальная точка на поверхности
- Delay-Doppler Map → скорость ветра, высота волн, влажность почвы

## Star Tracker

- Абсолютная ориентация, σ ~ 5″ (arcsec)
- Полярное разложение для ортогонализации

## XNAV

- Пульсары: 4 направления, TOA
- `t_i = t + (n_i · r)/c + шум`
- Least-squares: `r = (H^T H)^{-1} H^T c·(TOA - t)`

## Связность с подводным сегментом

- **Под водой** — акустика (USBL/LBL)
- **На поверхности** — RTK (см-точность)
- **На орбите** — multi-GNSS + star tracker + XNAV
- **Между фазами** — IMU как «мост» (инерциальная память)
