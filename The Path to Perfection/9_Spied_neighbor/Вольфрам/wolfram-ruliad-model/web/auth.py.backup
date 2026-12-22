"""
Аутентификация: JWT + сессии в памяти.

Для продакшена — заменить на OAuth2 / БД.
"""

from __future__ import annotations
import hashlib
import hmac
import json
import base64
import time
import os
from dataclasses import dataclass, field
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm

SECRET = os.environ.get("RULIAD_SECRET", "dev-secret-change-me")
ALGORITHM = "HS256"
TOKEN_TTL = 3600


@dataclass
class User:
    username: str
    password_hash: str
    role: str = "user"
    created_at: float = field(default_factory=time.time)


# In-memory база (для демо)
USERS: dict[str, User] = {}


def hash_password(password: str, salt: str = "") -> str:
    return hashlib.sha256((salt + password).encode()).hexdigest()


def register_user(username: str, password: str, role: str = "user") -> User:
    if username in USERS:
        raise HTTPException(status_code=400, detail="User exists")
    user = User(username=username, password_hash=hash_password(password), role=role)
    USERS[username] = user
    return user


def verify_password(username: str, password: str) -> bool:
    user = USERS.get(username)
    if not user:
        return False
    return hmac.compare_digest(user.password_hash, hash_password(password))


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + pad)


def create_token(username: str, role: str = "user") -> str:
    header = {"alg": ALGORITHM, "typ": "JWT"}
    payload = {
        "sub": username,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + TOKEN_TTL,
    }
    h = _b64(json.dumps(header).encode())
    p = _b64(json.dumps(payload).encode())
    signature = hmac.new(SECRET.encode(), f"{h}.{p}".encode(), hashlib.sha256).digest()
    s = _b64(signature)
    return f"{h}.{p}.{s}"


def decode_token(token: str) -> dict:
    try:
        h, p, s = token.split(".")
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid token")
    expected = _b64(hmac.new(SECRET.encode(), f"{h}.{p}".encode(),
                              hashlib.sha256).digest())
    if not hmac.compare_digest(s, expected):
        raise HTTPException(status_code=401, detail="Invalid signature")
    payload = json.loads(_unb64(p))
    if payload.get("exp", 0) < time.time():
        raise HTTPException(status_code=401, detail="Token expired")
    return payload


oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/token", auto_error=False)


def get_current_user(token: Optional[str] = Depends(oauth2_scheme)) -> Optional[User]:
    if not token:
        return None
    try:
        payload = decode_token(token)
        return USERS.get(payload["sub"])
    except HTTPException:
        return None


def require_user(user: Optional[User] = Depends(get_current_user)) -> User:
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED,
                            detail="Authentication required")
    return user


def require_admin(user: User = Depends(require_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin required")
    return user
