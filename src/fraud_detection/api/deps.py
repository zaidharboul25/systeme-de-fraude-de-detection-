"""Dépendances : session, authentification, rôles et limitation de débit."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from fraud_detection.config import get_settings
from fraud_detection.db.models import User
from fraud_detection.db.session import session_dependency
from fraud_detection.services import auth
from fraud_detection.services.errors import Forbidden, TooManyRequests, Unauthorized


class RateLimiter:
    """Fenêtre glissante en mémoire, valable pour un seul processus API."""

    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str, limit: int, window: float = 60) -> None:
        moment = time.monotonic()
        with self._lock:
            if len(self._hits) > 10_000:
                self._hits = defaultdict(deque, {k: q for k, q in self._hits.items() if q and q[-1] > moment - window})
            hits = self._hits[key]
            while hits and hits[0] <= moment - window:
                hits.popleft()
            if len(hits) >= limit:
                raise TooManyRequests("Trop de requêtes. Réessayez dans une minute.")
            hits.append(moment)

    def reset(self) -> None:
        self._hits.clear()


limiter = RateLimiter()
Db = Annotated[Session, Depends(session_dependency)]
_bearer = HTTPBearer(auto_error=False)


def current_user(db: Db, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> User:
    if credentials is None:
        raise Unauthorized("Authentification requise.")
    user = auth.user_from_token(db, credentials.credentials)
    limiter.check(f"u{user.id}", get_settings().rate_limit_per_minute)
    return user


def require(*roles: str):
    def check(user: Annotated[User, Depends(current_user)]) -> User:
        if user.role not in roles:
            raise Forbidden("Votre rôle ne permet pas cette action.")
        return user

    return check


AnyUser = Annotated[User, Depends(current_user)]
Operator = Annotated[User, Depends(require("analyste", "administrateur"))]
Admin = Annotated[User, Depends(require("administrateur"))]
