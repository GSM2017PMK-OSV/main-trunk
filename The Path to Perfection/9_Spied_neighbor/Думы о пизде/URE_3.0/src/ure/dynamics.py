from typing import Any, Protocol


class DynamicModule(Protocol):
    def step(self, state: Any, forcing: Any, dt: float = 1.0) -> Any:
        \"\"\"Advance a domain model by dt; units are domain-specific.\"\"\"
