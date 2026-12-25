"""
Рекомендации для нейросети/агента: как «вынуть камень» в типовых сценариях.

Агент должен:
  1) Нормализовать A, b (масштаб).
  2) Вызвать farkas_certificate.
  3) Проверить сертификат verify_certificate.
  4) Если degenerate — попробовать:
       - увеличить max_y_norm,
       - ослабить tol,
       - переформулировать (добавить/убрать избыточные строки),
       - проверить rank(A).
  5) Вернуть ОДИН объект: x или y, с пометкой типа.
"""
from __future__ import annotations
import numpy as np
from .core import farkas_certificate
from .certificates import verify_certificate


def robust_extract(A, b, tries=3):
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float).reshape(-1)
    # нормализация масштаба
    scale = max(1.0, float(np.max(np.abs(A))), float(np.max(np.abs(b))))
    A_n = A / scale
    b_n = b / scale

    for k in range(tries):
        tol = 1e-9 * (10 ** k)
        max_y_norm = 1.0 * (10 ** k)
        res = farkas_certificate(A_n, b_n, tol=tol, max_y_norm=max_y_norm)
        chk = verify_certificate(A_n, b_n, res, tol=1e-6)
        if chk["ok"]:
            return res, chk
    return res, chk


RECOMMENDATIONS = """
1. Всегда нормализуйте A и b по максимальному модулю.
2. Если kind == 'degenerate':
   - проверьте rank(A) и удалите линейно зависимые строки;
   - увеличьте max_y_norm (свидетель может быть большим);
   - ослабьте tol до 1e-7.
3. Никогда не возвращайте оба x и y одновременно: лемма гарантирует
   взаимоисключение. Если оба прошли проверку — ошибка в допусках.
4. Для визуализации в 2D используйте geometry.plot_farkas_2d.
5. Для агента: фиксируйте в логе kind, residual и проверку сертификата.
"""

AGENT_PROTOCOL = """
Протокол агента (расширенный):

ШАГ 1. Нормализация.
  scale = max(|A|, |b|, 1); A/=scale; b/=scale.

ШАГ 2. Извлечение сертификата.
  res = farkas_certificate(A, b).

ШАГ 3. Проверка.
  chk = verify_certificate(A, b, res).
  Если not chk['ok'] — повторить с ослабленным tol / большим max_y_norm.

ШАГ 4. Объяснение.
  out = extract_and_explain(A, b).
  Вернуть out['human'] пользователю.

ШАГ 5. Визуализация (опционально).
  plot_all_coordinate_projections(A, b, res).

ШАГ 6. Связь с двойственностью (опционально).
  Если есть целевая функция c: solve_primal_dual(A, b, c).
  Если игра: minimax_value(M).

ЗАПРЕТЫ:
  - Не возвращать x и y одновременно.
  - Не принимать сертификат без verify_certificate.
  - Не путать «несовместна» и «вырождена».

ЛОГИРОВАТЬ:
  kind, residual, chk['ok'], gap (если есть).
"""
