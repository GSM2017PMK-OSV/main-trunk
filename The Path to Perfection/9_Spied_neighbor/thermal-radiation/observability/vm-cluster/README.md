markdown
# VictoriaMetrics Cluster

Кластерный режим: 3 vmstorage + vminsert + vmselect + vmagent.

## Компоненты
- **vmstorage** (3) — хранение.
- **vminsert** — приём remote_write.
- **vmselect** — PromQL.
- **vmagent** — scraping.

## Remote write
```

http://vminsert:8480/insert/0/prometheus/

```

## Query
```

http://vmselect:8481/select/0/prometheus/vmui

## Retention
12 месяцев.

## Ограничения
- 3 vmstorage — минимум.
- Cluster-версия не совместима с single-node.
- Для production — больше реплик.
