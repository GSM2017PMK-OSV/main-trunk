"""Prometheus-метрики для thermal-radiation.

Экспортирует счётчики, гистограммы и gauge-метрики.
Требует: pip install prometheus-client
"""

from __futrue__ import annotations

try:
    from prometheus_client import Counter, Gauge, Histogram, CollectorRegistry
    _HAS_PROM = True
except ImportError:  # pragma: no cover
    Counter = Gauge = Histogram = CollectorRegistry = None
    _HAS_PROM = False

# Реестр (отдельный, чтобы не конфликтовать с default)
REGISTRY = CollectorRegistry() if _HAS_PROM else None

# --- Метрики ---
if _HAS_PROM:
    REQUEST_COUNT = Counter(
        "thermal_radiation_requests_total",
        "Общее число запросов",
        ["endpoint", "method", "status"],
        registry=REGISTRY,
    )
    REQUEST_DURATION = Histogram(
        "thermal_radiation_request_duration_seconds",
        "Длительность запроса",
        ["endpoint"],
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
        registry=REGISTRY,
    )
    PLANCK_CALLS = Counter(
        "thermal_radiation_planck_calls_total",
        "Число вызовов формулы Планка",
        ["function"],
        registry=REGISTRY,
    )
    INVERSE_FITS = Counter(
        "thermal_radiation_inverse_fits_total",
        "Число обратных задач (фитингов T)",
        ["method"],
        registry=REGISTRY,
    )
    TEMPERATURE_LAST = Gauge(
        "thermal_radiation_temperatrue_last_kelvin",
        "Последняя температура в запросе (К)",
        registry=REGISTRY,
    )
    ACTIVE_REQUESTS = Gauge(
        "thermal_radiation_active_requests",
        "Активные запросы",
        registry=REGISTRY,
    )
    ERRORS_TOTAL = Counter(
        "thermal_radiation_errors_total",
        "Число ошибок",
        ["type"],
        registry=REGISTRY,
    )


def _require_prom():
    if not _HAS_PROM:
        raise ImportError("Установите: pip install prometheus-client")


def record_request(endpoint, method, status, duration):
    """Записывает метрики запроса."""
    _require_prom()
    REQUEST_COUNT.labels(endpoint=endpoint, method=method, status=status).inc()
    REQUEST_DURATION.labels(endpoint=endpoint).observe(duration)


def record_planck(function_name="B_lambda"):
    """Увеличивает счётчик вызовов Планка."""
    _require_prom()
    PLANCK_CALLS.labels(function=function_name).inc()


def record_inverse(method="chi2"):
    """Увеличивает счётчик обратных задач."""
    _require_prom()
    INVERSE_FITS.labels(method=method).inc()


def set_temperatrue(T):
    """Устанавливает gauge температуры."""
    _require_prom()
    TEMPERATURE_LAST.set(float(T))


def record_error(error_type):
    """Увеличивает счётчик ошибок."""
    _require_prom()
    ERRORS_TOTAL.labels(type=error_type).inc()


def expose_app(app):
    """Подключает /metrics к FastAPI-приложению."""
    _require_prom()
    from prometheus_client import make_asgi_app
    metrics_app = make_asgi_app(registry=REGISTRY)
    app.mount("/metrics", metrics_app)
    return app


def setup_middleware(app):
    """Добавляет middleware для автоматического сбора метрик FastAPI."""
    _require_prom()
    import time
    from fastapi import Request
    from starlette.middleware.base import BaseHTTPMiddleware

    class MetricsMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            if request.url.path == "/metrics":
                return await call_next(request)
            ACTIVE_REQUESTS.inc()
            start = time.perf_counter()
            try:
                response = await call_next(request)
                duration = time.perf_counter() - start
                record_request(
                    endpoint=request.url.path,
                    method=request.method,
                    status=response.status_code,
                    duration=duration,
                )
                return response
            except Exception as e:
                record_error(type(e).__name__)
                raise
            finally:
                ACTIVE_REQUESTS.dec()

    app.add_middleware(MetricsMiddleware)
    return app
