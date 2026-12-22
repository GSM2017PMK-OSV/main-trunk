from pathlib import Path
import zipfile, shutil, subprocess, sys, os, json

base = Path("/mnt/data")
root = base / "URE_Universal_Reality_Ecosystem"
if root.exists():
    shutil.rmtree(root)
root.mkdir(parents=True)

files = {
"README.md": r"""# URE — Universal Reality Ecosystem
**Версия 0.2.0 | Python 3.10+ | MIT**

URE — инженерная архитектура адаптивной интеллектуальной экосистемы. Она объединяет память, интеллектуальное ядро, исполнительных агентов, вычислительную платформу, телеметрию, управление и обратную связь.

Это инженерная модель вычислительных процессов, а не утверждение о сознании или субъективном опыте ИИ.

## Принятая конфигурация
- Адаптивная архитектура.
- Общая память с разграничением доступа и индивидуальными журналами.
- Автономность под контролем проводника.
- **Отец:** человек, задаёт цели и подтверждает рискованные действия.
- **Мать:** интеллектуальное ядро — анализ, планирование, проверка.
- **Сын:** исполнительный ИИ-агент.
- **Дочь:** вычислительная платформа — CPU, GPU, RAM, ОС, сеть, накопители.

## Быстрый запуск
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
python -m unittest discover -s tests -v
python examples/run_simulation.py
```
Без установки пакета: `PYTHONPATH=src python examples/run_simulation.py`

## Каталоги
- `mathematics/` — отдельная математическая спецификация.
- `src/ure/` — исполняемый Python-прототип.
- `tests/` — тесты.
- `docs/` — архитектура, роли, протокол, безопасность и развитие.
- `config/` — базовая конфигурация.

## Центральная модель
Состояние экосистемы:
\[
x_t=[m_t,a_t,h_t,c_t,e_t,r_t]^T
\]
Динамика:
\[
x_{t+1}=f(x_t,u_t,w_t;\theta)+\epsilon_t
\]
Оптимизация качества задачи и ресурсов выполняется только при жёстких ограничениях безопасности и полномочий.

## Ограничения прототипа
Формулы и коэффициенты являются проектными гипотезами, а не универсальными законами. Пороговые значения требуют калибровки. Хранилище памяти пока демонстрационное, в оперативной памяти. Перед реальным применением нужны шифрование, постоянное хранилище, аутентификация, аудит и тестирование безопасности.
""",
"pyproject.toml": """[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "ure-universal-reality-ecosystem"
version = "0.2.0"
description = "Safety-bounded adaptive intelligent engineering ecosystem"
readme = "README.md"
requires-python = ">=3.10"
license = {text = "MIT"}

[project.optional-dependencies]
dev = ["pytest>=7"]

[tool.setuptools.packages.find]
where = ["src"]
""",
"LICENSE": """MIT License

Copyright (c) 2026 URE contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions: this notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
""",
".gitignore": """__pycache__/
*.py[cod]
.pytest_cache/
.venv/
dist/
build/
*.egg-info/
.env
*.sqlite3
outputs/
""",
"config/default.yaml": """project:
  name: URE
  version: 0.2.0
architecture:
  mode: adaptive
memory:
  mode: shared_with_access_control
autonomy:
  mode: supervised
  require_human_approval_for:
    - external_side_effects
    - system_configuration_changes
    - financial_transactions
    - deletion_or_overwrite
    - permission_changes
safety:
  least_privilege: true
  audit_log: true
  kill_switch: true
  max_action_risk_without_approval: 0.25
  tool_allowlist: []
""",
"docs/00_VISION.md": """# Видение URE

URE — экосистема взаимодействующих инженерных компонентов: память, интеллектуальное ядро, агент, вычислительная платформа и внешний мир.

## Принципы
1. Наблюдаемость: у измерений есть источник, время, единицы и достоверность.
2. Разделение факта, вывода, гипотезы и неизвестного.
3. Минимальные привилегии и ограниченная автономность.
4. Проверяемость решений и воспроизводимый аудит.
5. Обратимость изменений и возможность отката.
6. Безопасный режим при отказе компонентов.
7. Адаптация не меняет правила безопасности.
8. Человек задаёт цели и утверждает рискованные действия.

Названия «Мать», «Сын» и «Дочь» — метафоры инженерных ролей. Архитектура не доказывает наличие сознания у программ.
""",
"docs/01_ARCHITECTURE.md": """# Архитектура

```text
              ОТЕЦ / ПРОВОДНИК
       цели • ограничения • подтверждения
                     |
                     v
       МАТЬ: интеллектуальное ядро
       интерпретация • планирование • проверка
                     |
             шлюз политики / разрешений
                     v
       СЫН: исполнительный ИИ-агент
       инструменты • действия • отчёты
                     |
                  API / ОС
                     v
       ДОЧЬ: физическая платформа
       CPU • GPU • RAM • сеть • диск • ОС

       ОБЩАЯ ПАМЯТЬ + индивидуальные журналы
       АУДИТ • МОНИТОРИНГ • КОНТРОЛЬ ДОСТУПА
```

**Отец:** определяет цели и утверждает рискованные действия.  
**Мать:** строит планы, указывает неопределённость, проверяет результаты.  
**Сын:** исполняет только разрешённые задачи.  
**Дочь:** предоставляет вычислительные ресурсы и телеметрию, но не определяет цели.

Потоки: наблюдение → нормализация → память; цель → план → шлюз политики → подтверждение → действие → проверка → аудит.
""",
"docs/02_PROTOCOL.md": """# Протокол взаимодействия

Каждое сообщение содержит: `schema_version`, `message_id`, `timestamp`, `sender`, `recipient`, `message_type`, `correlation_id`, `payload`, `risk`, `requires_human_approval`.

Типы сообщений: `GOAL`, `OBSERVATION`, `TASK_PROPOSAL`, `APPROVAL_REQUEST`, `APPROVAL_GRANTED`, `EXECUTE`, `RESULT`, `TELEMETRY`, `AUDIT_EVENT`, `ERROR`, `STOP`.

1. Отец задаёт цель и ограничения.
2. Мать формирует план и отмечает неопределённость.
3. Шлюз проверяет allowlist, категорию, риск и права.
4. Отец подтверждает требующие разрешения действия.
5. Сын выполняет только утверждённый шаг.
6. Дочь сообщает телеметрию и результат системного вызова.
7. Мать проверяет результат.
8. Память сохраняет происхождение и тип знания.

Любой компонент может инициировать `STOP`. Возобновление после критической остановки — после проверки и разрешения проводника.
""",
"docs/03_SAFETY.md": """# Безопасность

- LLM не получает прямой доступ к shell и системным API.
- Инструменты доступны только через реестр allowlist.
- Аргументы валидируются по схеме.
- Тайм-ауты, квоты и журналирование обязательны.
- Изменение прав, системной конфигурации, удаление, финансовые операции и внешние побочные эффекты требуют подтверждения.
- Агент не может менять собственные полномочия, allowlist или выключать аудит.
- При критическом отказе — read-only или остановка.
- Перед обновлением: тесты, резервная копия, версия и план отката.
""",
"docs/04_ROADMAP.md": """# Дорожная карта

## 0.2 — текущий прототип
Модель состояния, математика, память, шлюз политик, протокол, симуляция и тесты.

## 0.3 — рабочее ядро
SQLite, миграции, структурированный журнал, экспорт/импорт, CLI.

## 0.4 — интеграция модели
Адаптер LLM, независимая проверка ответа, тесты качества, управление контекстом.

## 0.5 — агент
Реестр инструментов, песочница, подтверждения, лимиты и аудит.

## 0.6 — платформа
Read-only телеметрия CPU/GPU/RAM/диска/сети и контроль деградации.

## 1.0 — контролируемая экосистема
Тесты безопасности, резервное восстановление, воспроизводимость и документированные интерфейсы.

## Дальнейшее развитие
Распределённые узлы, криптографическая идентичность, шифрование, синхронизация памяти и адаптация через эксперименты с обязательным откатом.
""",
"mathematics/00_INDEX.md": """# Индекс математической модели

1. `01_STATE_SPACE.md` — пространство состояний и нормализация.
2. `02_DYNAMICS.md` — динамика и обратная связь.
3. `03_MEMORY.md` — память, затухание и извлечение.
4. `04_INFORMATION_LANGUAGE.md` — энтропия, информация и язык.
5. `05_CONTROL.md` — управление, риск и полномочия.
6. `06_HEALTH.md` — техническая готовность.
7. `07_OPTIMIZATION.md` — целевая функция и ограничения.
8. `08_STABILITY.md` — устойчивость и границы применимости.
""",
"mathematics/01_STATE_SPACE.md": r"""# 01. Пространство состояний

\[
x_t=[m_t,a_t,h_t,c_t,e_t,r_t]^T\in\mathcal X
\]
где \(m\) — память, \(a\) — агент, \(h\) — аппаратная платформа, \(c\) — координация, \(e\) — среда, \(r\) — риск.

Наблюдения:
\[
y_t=Hx_t+\nu_t
\]
\(H\) отображает скрытое состояние в измерения, \(\nu_t\) — шум.

Нормализация:
\[
n(z;L,U)=\min(1,\max(0,\frac{z-L}{U-L}))
\]
Для показателя «меньше — лучше»: \(n_\downarrow=1-n\).

Отсутствующее измерение не равно нулю: оно хранится как `null` со статусом `missing`. Для каждого значения нужны единица, источник, время и уверенность.
""",
"mathematics/02_DYNAMICS.md": r"""# 02. Динамика

Общая дискретная модель:
\[
x_{t+1}=f(x_t,u_t,w_t;\theta)+\epsilon_t
\]
Локальная линейная аппроксимация:
\[
x_{t+1}=Ax_t+Bu_t+Ew_t+\epsilon_t
\]
где \(u\) — разрешённое действие, \(w\) — возмущение среды, \(\theta\) — параметры.

Демонстрационная ограниченная модель:
\[
x_{t+1}=\operatorname{clip}(x_t+\eta(x^*-x_t)+Bu_t+w_t,0,1)
\]
Обратная связь: \(e_t=x_t^*-\hat{x}_t\), \(u_t=Policy(Ke_t)\).

Это модель-аппроксимация для экспериментов, а не универсальный закон природы. Коэффициенты оцениваются по данным.
""",
"mathematics/03_MEMORY.md": r"""# 03. Математика памяти

Элемент памяти:
\[
z_i=(v_i,t_i,s_i,q_i,\ell_i,\pi_i)
\]
где \(v_i\) — содержание, \(t_i\) — время, \(s_i\) — источник, \(q_i\) — уверенность, \(\ell_i\) — тип знания, \(\pi_i\) — политика доступа.

Затухание следа:
\[
S_i(t)=q_i\rho_i e^{-\lambda(t-t_i)}
\]
Извлечение:
\[
Score(z_i|q)=w_s sim(q,z_i)+w_r recency_i+w_q q_i+w_c context_i
\]
при \(w_j\ge0,\sum_jw_j=1\).

Типы: эпизодическая, семантическая, процедурная и рабочая память. Повторение не доказывает истинность: копии одного источника не являются независимыми подтверждениями. ACL проверяется до выдачи результатов.
""",
"mathematics/04_INFORMATION_LANGUAGE.md": r"""# 04. Информация и язык

Энтропия:
\[
H(X)=-\sum_xp(x)\log_2p(x)
\]
Условная энтропия:
\[
H(X|Y)=-\sum_{x,y}p(x,y)\log_2p(x|y)
\]
Взаимная информация:
\[
I(X;Y)=H(X)-H(X|Y)
\]

Переход события к языку:
\[
z\xrightarrow{\phi}r\xrightarrow{Retrieve(q)}R
\xrightarrow{Compose}s\xrightarrow{Verify}s'
\xrightarrow{Decode}y
\]
где \(\phi\) — кодирование, Retrieve — извлечение, Compose — смысловое планирование, Verify — проверка, Decode — языковая реализация.

Языковая модель:
\[
P(y_{1:T}|c)=\prod_{t=1}^TP(y_t|y_{<t},c)
\]
Вероятность токена не гарантирует истинность утверждения. Факты связываются с источниками, гипотезы маркируются отдельно.
""",
"mathematics/05_CONTROL.md": r"""# 05. Управление и безопасность

Пусть \(U_{safe}(x)\) — множество разрешённых действий:
\[
u_{exec}=\begin{cases}u,&u\in U_{safe}(x)\land Approval(u)=1\\
\varnothing,&\text{иначе}\end{cases}
\]

Оценка риска:
\[
R(u)=P(harm|u)\cdot Impact(u)\cdot Exposure(u)
\]
Все компоненты условно нормированы в \([0,1]\). Это ранжирование, а не доказательство безопасности. Критические категории запрещаются независимо от оценки.

Минимальные привилегии:
\[
Permissions(component)\subseteq RequiredPermissions(component)
\]

LLM не может менять шлюз политики, allowlist, собственные права или отключать аудит.
""",
"mathematics/06_HEALTH.md": r"""# 06. Техническое здоровье

Пример нормированных показателей: доступность \(U\), качество выполнения \(Q\), нормированная задержка \(L\), обратная доля ошибок \(E\), ресурсный запас \(R\).

\[
H=w_UU+w_QQ+w_LL+w_EE+w_RR,\quad w_i\ge0,\quad\sum_iw_i=1
\]

Среднее не должно маскировать критические отказы. Отдельные hard guards:
\[
Safe=(DiskFree>D_{min})\land(ErrorRate<E_{max})
\land(AuthValid=1)\land(AuditAvailable=1)
\]
При `Safe=false` — безопасный режим независимо от индекса \(H\).
""",
"mathematics/07_OPTIMIZATION.md": r"""# 07. Оптимизация

\[
\min_\pi J(\pi)=\mathbb E\sum_{t=0}^{T}\gamma^t
(\alpha L_{task}+\beta L_{resource}+\chi L_{risk}+\delta L_{uncertainty})
\]
при ограничениях:
\[
u_t\in U_{safe}(x_t),\quad P(violation)\le\varepsilon
\]
\[
Cost(u_t)\le Budget_t,\quad Permissions(u_t)\subseteq GrantedPermissions
\]

Безопасность — жёсткое ограничение допустимости, а не только штраф. Нельзя компенсировать опасное действие высокой полезностью.
""",
"mathematics/08_STABILITY.md": r"""# 08. Устойчивость и ограничения

Для \(x_{t+1}=Ax_t\) асимптотическая устойчивость дискретной линейной системы требует:
\[
\rho(A)<1
\]
При обратной связи \(u=-Kx\):
\[
x_{t+1}=(A-BK)x_t,\quad \rho(A-BK)<1
\]

Нелинейные модели требуют отдельного анализа. Симуляции недостаточно для доказательства устойчивости.

Ограничения URE: параметры зависят от задачи; корреляция не доказывает причинность; телеметрия неполна; LLM ошибается; адаптация может ухудшить качество. Нужны эксперимент, независимая проверка, тесты и откат.
""",
"src/ure/__init__.py": """__version__ = "0.2.0"
from .models import Observation, MemoryItem, ActionProposal, SystemState
from .memory import MemoryStore
from .control import SafetyPolicy, ApprovalRequired, PolicyDenied
from .dynamics import step_state
from .health import health_score, hard_safety_check
""",
"src/ure/models.py": """from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

def utc_now():
    return datetime.now(timezone.utc).isoformat()

@dataclass
class Observation:
    name: str
    value: Optional[float]
    unit: str
    source: str
    timestamp: str = field(default_factory=utc_now)
    confidence: float = 1.0
    status: str = "observed"
    def __post_init__(self):
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0,1]")
        if self.value is None and self.status == "observed":
            self.status = "missing"

@dataclass
class MemoryItem:
    content: str
    source: str
    confidence: float = 1.0
    kind: str = "observation"
    timestamp: str = field(default_factory=utc_now)
    item_id: str = field(default_factory=lambda: str(uuid4()))
    tags: list[str] = field(default_factory=list)
    access: str = "shared"
    def __post_init__(self):
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be in [0,1]")
        if self.kind not in {"observation","fact","hypothesis","procedure","summary"}:
            raise ValueError("unsupported memory kind")

@dataclass
class ActionProposal:
    action: str
    risk: float
    category: str = "read_only"
    reversible: bool = True
    args: dict[str, Any] = field(default_factory=dict)
    proposal_id: str = field(default_factory=lambda: str(uuid4()))
    def __post_init__(self):
        if not 0 <= self.risk <= 1:
            raise ValueError("risk must be in [0,1]")

@dataclass
class SystemState:
    memory: float = 0.5
    agent: float = 0.5
    hardware: float = 0.5
    coordination: float = 0.5
    environment: float = 0.5
    risk: float = 0.0
    def vector(self):
        return [self.memory,self.agent,self.hardware,self.coordination,self.environment,self.risk]
""",
"src/ure/memory.py": """from math import exp
from datetime import datetime, timezone
from .models import MemoryItem

class MemoryStore:
    \"\"\"In-memory prototype; production requires encrypted persistent storage.\"\"\"
    def __init__(self):
        self._items = {}
    def add(self, item: MemoryItem):
        self._items[item.item_id] = item
        return item.item_id
    def get(self, item_id):
        return self._items.get(item_id)
    def all(self, include_private=False):
        return [x for x in self._items.values() if include_private or x.access == "shared"]
    def retrieve(self, query, top_k=5, decay=0.01, include_private=False):
        if top_k <= 0:
            return []
        terms = set(query.lower().split())
        now = datetime.now(timezone.utc)
        scored = []
        for item in self.all(include_private):
            item_terms = set(item.content.lower().split())
            lexical = len(terms & item_terms) / max(1, len(terms | item_terms))
            dt = datetime.fromisoformat(item.timestamp)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            age_days = max(0, (now-dt).total_seconds()/86400)
            score = (0.65*lexical + 0.35*item.confidence)*exp(-decay*age_days)
            scored.append((item, score))
        return sorted(scored, key=lambda pair: pair[1], reverse=True)[:top_k]
""",
"src/ure/dynamics.py": """from .models import SystemState

def _clip01(value):
    return max(0.0, min(1.0, value))

def step_state(state: SystemState, target: SystemState, learning_rate=0.1, disturbance=0.0):
    if not 0 <= learning_rate <= 1:
        raise ValueError("learning_rate must be in [0,1]")
    values = []
    for i, (x, goal) in enumerate(zip(state.vector(), target.vector())):
        noise = abs(disturbance) if i == 5 else disturbance
        values.append(_clip01(x + learning_rate*(goal-x) + noise))
    return SystemState(*values)
""",
"src/ure/control.py": """from dataclasses import dataclass, field
from .models import ActionProposal

class PolicyDenied(RuntimeError):
    pass

class ApprovalRequired(RuntimeError):
    pass

@dataclass
class SafetyPolicy:
    allowlist: set[str] = field(default_factory=set)
    max_auto_risk: float = 0.25
    approval_categories: set[str] = field(default_factory=lambda: {
        "external_side_effect","system_change","financial","delete","permission_change"
    })
    denied_categories: set[str] = field(default_factory=lambda: {
        "credential_theft","security_bypass","destructive_malware"
    })
    def authorize(self, proposal: ActionProposal, human_approved=False):
        if proposal.action not in self.allowlist:
            raise PolicyDenied("Action is not on tool allowlist")
        if proposal.category in self.denied_categories:
            raise PolicyDenied("Action category is denied")
        requires = (proposal.category in self.approval_categories
                    or not proposal.reversible
                    or proposal.risk > self.max_auto_risk)
        if requires and not human_approved:
            raise ApprovalRequired("Explicit human approval is required")
        return True
""",
"src/ure/health.py": """def health_score(metrics, weights=None):
    if not metrics:
        raise ValueError("metrics cannot be empty")
    weights = weights or {key: 1.0 for key in metrics}
    if set(metrics)-set(weights):
        raise ValueError("every metric needs a weight")
    if any(not 0 <= value <= 1 for value in metrics.values()):
        raise ValueError("metrics must be normalized to [0,1]")
    if any(weights[key] < 0 for key in metrics):
        raise ValueError("weights must be non-negative")
    total = sum(weights[key] for key in metrics)
    if total <= 0:
        raise ValueError("sum of weights must be positive")
    return sum(metrics[key]*weights[key] for key in metrics)/total

def hard_safety_check(*, disk_free_gb, min_disk_gb, error_rate,
                      max_error_rate, auth_valid, audit_available):
    failures = []
    if disk_free_gb <= min_disk_gb:
        failures.append("disk_space_below_minimum")
    if error_rate >= max_error_rate:
        failures.append("error_rate_above_limit")
    if not auth_valid:
        failures.append("authentication_invalid")
    if not audit_available:
        failures.append("audit_unavailable")
    return not failures, failures
""",
"src/ure/protocol.py": """from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

ROLES = {"FATHER","MOTHER","SON","DAUGHTER","SYSTEM"}
MESSAGE_TYPES = {"GOAL","OBSERVATION","TASK_PROPOSAL","APPROVAL_REQUEST",
 "APPROVAL_GRANTED","EXECUTE","RESULT","TELEMETRY","AUDIT_EVENT","ERROR","STOP"}

@dataclass
class Message:
    sender: str
    recipient: str
    message_type: str
    payload: dict[str, Any]
    risk: float = 0.0
    requires_human_approval: bool = False
    schema_version: str = "1.0"
    message_id: str = ""
    correlation_id: str = ""
    def __post_init__(self):
        if self.sender not in ROLES or self.recipient not in ROLES:
            raise ValueError("unknown role")
        if self.message_type not in MESSAGE_TYPES:
            raise ValueError("unknown message type")
        if not 0 <= self.risk <= 1:
            raise ValueError("risk must be in [0,1]")
        if not self.message_id:
            self.message_id = str(uuid4())
        if not self.correlation_id:
            self.correlation_id = self.message_id
    def to_dict(self):
        return {"timestamp": datetime.now(timezone.utc).isoformat(), **asdict(self)}
""",
"src/ure/simulation.py": """from .models import SystemState
from .dynamics import step_state
from .health import health_score

def run_demo(steps=20):
    state = SystemState(0.25,0.3,0.8,0.2,0.7,0.1)
    target = SystemState(0.8,0.8,0.8,0.85,0.7,0.05)
    history = []
    for t in range(steps):
        state = step_state(state, target, learning_rate=0.12)
        v = state.vector()
        score = health_score({"memory":v[0], "agent":v[1], "hardware":v[2],
                              "coordination":v[3], "environment":v[4], "risk_inverse":1-v[5]})
        history.append({"step":t, "state":v, "health":score})
    return history
""",
"tests/test_memory.py": """import unittest
from ure.memory import MemoryStore
from ure.models import MemoryItem

class MemoryTests(unittest.TestCase):
    def test_add_and_retrieve(self):
        store = MemoryStore()
        item = MemoryItem("memory turns experience into language", "test", 0.9)
        store.add(item)
        self.assertEqual(store.retrieve("memory language")[0][0].item_id, item.item_id)
    def test_private_hidden(self):
        store = MemoryStore()
        store.add(MemoryItem("private note", "test", access="private"))
        self.assertEqual(store.all(), [])
        self.assertEqual(len(store.all(include_private=True)), 1)
""",
"tests/test_dynamics.py": """import unittest
from ure.models import SystemState
from ure.dynamics import step_state

class DynamicsTests(unittest.TestCase):
    def test_moves_toward_target(self):
        result = step_state(SystemState(memory=0), SystemState(memory=1), 0.2)
        self.assertTrue(0 < result.memory < 1)
    def test_rate_validation(self):
        with self.assertRaises(ValueError):
            step_state(SystemState(), SystemState(), 2)
""",
"tests/test_control.py": """import unittest
from ure.control import SafetyPolicy, ApprovalRequired, PolicyDenied
from ure.models import ActionProposal

class ControlTests(unittest.TestCase):
    def test_allowlisted_read(self):
        policy = SafetyPolicy(allowlist={"read_status"})
        self.assertTrue(policy.authorize(ActionProposal("read_status", 0.05)))
    def test_unlisted_denied(self):
        with self.assertRaises(PolicyDenied):
            SafetyPolicy().authorize(ActionProposal("unknown", 0.01))
    def test_approval_required(self):
        policy = SafetyPolicy(allowlist={"change_config"})
        proposal = ActionProposal("change_config", 0.1, category="system_change")
        with self.assertRaises(ApprovalRequired):
            policy.authorize(proposal)
        self.assertTrue(policy.authorize(proposal, human_approved=True))
""",
"tests/test_health.py": """import unittest
from ure.health import health_score, hard_safety_check

class HealthTests(unittest.TestCase):
    def test_score(self):
        self.assertEqual(health_score({"a":1.0,"b":0.0}), 0.5)
    def test_hard_guard_fails_closed(self):
        ok, failures = hard_safety_check(disk_free_gb=1, min_disk_gb=5,
            error_rate=0.01, max_error_rate=0.1, auth_valid=True, audit_available=True)
        self.assertFalse(ok)
        self.assertIn("disk_space_below_minimum", failures)
""",
"examples/run_simulation.py": """from ure.simulation import run_demo

if __name__ == "__main__":
    for row in run_demo(15):
        v = row["state"]
        print(f"step={row['step']:02d} memory={v[0]:.3f} agent={v[1]:.3f} "
              f"coordination={v[3]:.3f} risk={v[5]:.3f} health={row['health']:.3f}")
"""
}

for rel, content in files.items():
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content.strip() + "\n", encoding="utf-8")

env = os.environ.copy()
env["PYTHONPATH"] = str(root / "src")
tests = subprocess.run(
    [sys.executable, "-m", "unittest", "discover", "-s", str(root / "tests"), "-v"],
    capture_output=True, text=True, env=env
)
demo = subprocess.run(
    [sys.executable, str(root / "examples" / "run_simulation.py")],
    capture_output=True, text=True, env=env
)
verification = {
    "tests_returncode": tests.returncode,
    "tests_output": (tests.stdout + "\n" + tests.stderr).strip(),
    "demo_returncode": demo.returncode,
    "demo_last_line": demo.stdout.strip().splitlines()[-1] if demo.stdout.strip() else "",
    "demo_error": demo.stderr.strip()
}
(root / "BUILD_VERIFICATION.json").write_text(
    json.dumps(verification, ensure_ascii=False, indent=2), encoding="utf-8"
)

zip_path = base / "URE_Universal_Reality_Ecosystem_v0.2.0.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
    for path in root.rglob("*"):
        if path.is_file():
            archive.write(path, path.relative_to(base))

print(f"Папка проекта: {root}")
print(f"ZIP-архив: {zip_path}")
print(f"Количество файлов: {sum(1 for p in root.rglob('*') if p.is_file())}")
print(f"Тесты завершились с кодом: {tests.returncode}")
print(verification["tests_output"])
print(f"Демонстрация завершилась с кодом: {demo.returncode}")
print(verification["demo_last_line"] or verification["demo_error"])
