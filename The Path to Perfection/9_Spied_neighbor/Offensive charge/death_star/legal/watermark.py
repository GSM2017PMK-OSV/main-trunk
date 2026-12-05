"""Водяные знаки: скрытая метка авторства в коде/данных."""
import hashlib

class Watermarker:
    def __init__(self, owner: str, model_id: str):
        self.owner = owner
        self.model_id = model_id

    def text_mark(self, text: str) -> str:
        """Невидимый маркер (zero-width chars)."""
        tag = hashlib.sha256(f"{self.owner}{self.model_id}".encode()).hexdigest()[:8]
        zw = "".join("\u200b" if b == "0" else "\u200c"
                     for b in bin(int(tag, 16))[2:].zfill(32))
        return text + zw

    def verify_text(self, text: str) -> bool:
        return "\u200b" in text or "\u200c" in text

    def binary_mark(self, data: bytes) -> bytes:
        """Метка в бинарных данных (append)."""
        tag = f"\n#OWNER:{self.owner}#MODEL:{self.model_id}\n".encode()
        return data + tag

    def verify_binary(self, data: bytes) -> bool:
        return f"#OWNER:{self.owner}".encode() in data
