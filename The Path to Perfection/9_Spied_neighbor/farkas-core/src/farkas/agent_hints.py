AGENT_PROTOCOL_V2 = """
Протокол агента (v2, с «вниманием камня»):

ШАГ 1. Нормализация.
  scale = max(|A|, |b|, 1); A/=scale; b/=scale.

ШАГ 2. Извлечение.
  res = farkas_certificate(A, b).

ШАГ 3. Проверка.
  chk = verify_certificate(A, b, res).
  Если not chk['ok'] — повторить с ослабленным tol / большим max_y_norm.

ШАГ 4. Внимание.
  att = attention_report(A, b, res).
  Если att.confidence < 0.5 или att.warnings — НЕ принимать сертификат
  без пометки. Записать warnings в лог.

ШАГ 5. Объяснение.
  out = extract_and_explain(A, b).
  Вернуть out['human'], out['attention'].

ШАГ 6. Валидация JSON.
  ok, errs = validate_response(payload).
  Если not ok — исправить payload, не отправлять пользователю.

ЗАПРЕТЫ:
  - Не возвращать x и y одновременно.
  - Не принимать сертификат без verify_certificate.
  - Не заявлять confidence выше, чем даёт attention_report.
  - Не путать «несовместна» и «вырождена».

ЛОГИРОВАТЬ:
  kind, residual, chk['ok'], att.confidence, att.warnings,
  att.recommended_action.
"""
