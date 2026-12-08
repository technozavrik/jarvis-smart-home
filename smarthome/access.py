"""Допуск: после распознанного лица или голоса открывается временное окно для чувствительных команд."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

from .config import EVENT_LOG, SETTINGS


@dataclass
class AccessSession:
    who: str | None = None
    via: str | None = None          # "face" | "voice"
    expires_at: float = 0.0

    def grant(self, who: str, via: str, ttl: int | None = None) -> None:
        self.who, self.via = who, via
        self.expires_at = time.time() + (ttl if ttl is not None else SETTINGS.access_ttl_seconds)

    def revoke(self) -> None:
        self.who = self.via = None
        self.expires_at = 0.0

    @property
    def active(self) -> bool:
        return self.who is not None and time.time() < self.expires_at

    def seconds_left(self) -> int:
        return max(0, int(self.expires_at - time.time())) if self.active else 0


def log_event(kind: str, **data) -> None:
    """Журнал событий (для отчёта и вкладки «Журнал»)."""
    EVENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, **data}
    with open(EVENT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_events(limit: int = 100) -> list[dict]:
    if not EVENT_LOG.exists():
        return []
    lines = EVENT_LOG.read_text(encoding="utf-8").splitlines()[-limit:]
    out = []
    for ln in reversed(lines):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out
