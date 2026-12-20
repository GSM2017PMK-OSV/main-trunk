markdown
# OpenTelemetry eBPF Auto-Instrumentation

Авто-инструментация без изменения кода.

## Go
Требует eBPF sidecar + privileged [citation:6][citation:13]:
```yaml
annotations:
  instrumentation.opentelemetry.io/inject-go: "true"
  instrumentation.opentelemetry.io/otel-go-auto-target-exe: "/path/to/app"
```

Python

```yaml
annotations:
  instrumentation.opentelemetry.io/inject-python: "true"
```

Multi-container pods

```yaml
annotations:
  instrumentation.opentelemetry.io/container-names: "app,worker"
```

Ограничения

· Go: только один контейнер (не multi-container) .
· Go: требует privileged: true, runAsUser: 0.
· Init containers: не поддерживается для Go/Apache/NGINX.
