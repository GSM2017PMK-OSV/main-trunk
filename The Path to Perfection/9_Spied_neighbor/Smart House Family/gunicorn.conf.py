import multiprocessing

# Для IO-нагрузки (FastAPI) не нужно (2*CPU)+1 — хватит CPU+1
workers = min(multiprocessing.cpu_count() + 1, 4)

worker_class = "uvicorn.workers.UvicornWorker"
bind = "0.0.0.0:8000"
timeout = 120
graceful_timeout = 30
keepalive = 5

# Логи в stdout/stderr — Docker их подхватит
accesslog = "-"
errorlog = "-"
loglevel = "info"
