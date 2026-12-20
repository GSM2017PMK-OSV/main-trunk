# OpenTelemetry eBPF

## Go
```yaml
annotations:
  instrumentation.opentelemetry.io/inject-go: "true"
  instrumentation.opentelemetry.io/otel-go-auto-target-exe: "/path/to/app"
```

Требует privileged: true, runAsUser: 0 .

Python

```yaml
annotations:
  instrumentation.opentelemetry.io/inject-python: "true"
```

Ограничения

· Go: только один контейнер .
· Init containers: не для Go/Apache/NGINX.
