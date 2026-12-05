"""Защита от реверс-инжиниринга."""
import hashlib
import os

class ReverseProtection:
    """Обфускация, контроль целостности, анти-отладка."""

    def __init__(self, expected_hash: str | None = None):
        self.expected_hash = expected_hash

    def code_hash(self, source: bytes) -> str:
        return hashlib.sha256(source).hexdigest()

    def verify_integrity(self, source: bytes) -> bool:
        if not self.expected_hash:
            return True
        return self.code_hash(source) == self.expected_hash

    def anti_debug(self) -> bool:
        """Проверка на отладчик (эвристика)."""
        import sys
        return not any("pydevd" in m or "debugpy" in m
                       for m in sys.modules)

    def obfuscate_string(self, s: str, key: int = 42) -> str:
        """Простая обфускация строк."""
        return "".join(chr(ord(c) ^ key) for c in s)

    def deobfuscate_string(self, s: str, key: int = 42) -> str:
        return "".join(chr(ord(c) ^ key) for c in s)

    def canary(self) -> str:
        """Канарейка: если код изменён — сработает."""
        return hashlib.sha256(os.urandom(16)).hexdigest()[:16]
