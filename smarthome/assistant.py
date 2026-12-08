"""Этап 4. Оркестратор: связывает текст, лицо и голос с устройствами и допуском."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .access import AccessSession, log_event
from .config import SETTINGS
from .devices import SmartHome
from .text_module import Command, TextModule

CLARIFY = "Не поняла команду. Попробуйте, например: «включи свет в спальне» или «поставь кондиционер на 22»."


def _is_prompt_echo(text: str) -> bool:
    """Распознанный текст — это пересказ подсказки Whisper (≥3 её фрагментов подряд через запятую)."""
    parts = [p.strip(" .").lower() for p in SETTINGS.whisper_prompt.split(",")]
    t = text.lower()
    return sum(1 for p in parts if p and p in t) >= 4


@dataclass
class Reply:
    message: str
    ok: bool
    command: Command | None = None
    transcript: str | None = None
    speaker: str | None = None
    speaker_score: float | None = None


class Assistant:
    def __init__(self, home: SmartHome, text: TextModule, access: AccessSession,
                 face=None, speech=None, speaker=None):
        self.home, self.text, self.access = home, text, access
        self.face, self.speech, self.speaker = face, speech, speaker

    # ---------- текст ----------
    def handle_text(self, text: str, source: str = "text") -> Reply:
        cmd = self.text.parse(text)
        if cmd.intent == "other" or cmd.confidence < SETTINGS.min_intent_confidence:
            log_event("command_unclear", source=source, text=text, conf=round(cmd.confidence, 2))
            return Reply(CLARIFY, False, cmd)
        if cmd.intent == "status" and cmd.device is None:
            return Reply(self.home.status_all(), True, cmd)
        if cmd.device is None:
            return Reply("Каким устройством управлять?", False, cmd)
        res = self.home.execute(cmd.intent, cmd.device, cmd.room, cmd.value, authorized=self.access.active)
        log_event("command", source=source, text=text, intent=cmd.intent, device=cmd.device, room=cmd.room,
                  value=cmd.value, ok=res.ok, denied_auth=res.needs_auth, who=self.access.who)
        return Reply(res.message, res.ok, cmd)

    # ---------- голос ----------
    def handle_audio(self, audio: np.ndarray) -> Reply:
        if self.speech is None:
            return Reply("Распознавание речи не загружено (см. README: faster-whisper).", False)
        transcript = self.speech.transcribe(audio)
        if _is_prompt_echo(transcript):
            # на тишине/шуме Whisper иногда выдаёт подсказку-словарь вместо речи — это не команда
            log_event("command_unclear", source="voice", text=transcript, conf=0.0)
            return Reply("Не расслышала — повторите ближе к микрофону.", False)
        if not transcript:
            return Reply("Ничего не услышала — попробуйте ещё раз ближе к микрофону.", False)
        speaker, score = (None, None)
        if self.speaker is not None and self.speaker.names():
            speaker, score = self.speaker.verify(audio)
            if speaker:
                if SETTINGS.voice_grants_access:
                    self.access.grant(speaker, "voice")
                log_event("voice_verified", who=speaker, score=round(score, 3))
            else:
                log_event("voice_rejected", score=round(score, 3))
        reply = self.handle_text(transcript, source="voice")
        reply.transcript, reply.speaker, reply.speaker_score = transcript, speaker, score
        return reply

    # ---------- лицо ----------
    def handle_face(self, bgr: np.ndarray):
        """Вход по лицу: свой → допуск + дверь открывается; чужой/нет лица → дверь остаётся запертой."""
        if self.face is None:
            return None, "Модуль лиц не загружен."
        res = self.face.identify(bgr)
        if res.n_faces == 0:
            return res, "Лицо в кадре не найдено."
        if res.name is None:
            log_event("face_rejected", score=round(res.score, 3))
            return res, f"Доступ запрещён: лицо не опознано (близость {res.score:.2f})."
        self.access.grant(res.name, "face")
        self.home.execute("open", "lock", authorized=True)
        log_event("face_granted", who=res.name, score=round(res.score, 3))
        return res, f"Добро пожаловать, {res.name}! Дверь открыта."
