"""Общие настройки проекта «Умный дом». Все пороги и пути — в одном месте."""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FACES_DIR = DATA_DIR / "faces"          # эмбеддинги зарегистрированных лиц (.npy)
VOICES_DIR = DATA_DIR / "voices"        # эмбеддинги зарегистрированных голосов (.npy)
STATE_FILE = DATA_DIR / "home_state.json"
EVENT_LOG = DATA_DIR / "events.jsonl"

WAKE_WORD = "джарвис"                   # необязательное «имя» ассистента в начале команды


@dataclass
class Settings:
    # --- текст ---
    min_intent_confidence: float = 0.45  # ниже — ассистент переспрашивает
    # --- лицо (косинусная близость SFace; 0.363 — порог из документации OpenCV) ---
    face_threshold: float = 0.363
    # --- голос ---
    whisper_model: str = "base"         # tiny / base / small / medium
    whisper_prompt: str = ("Джарвис, включи свет, выключи свет, открой шторы, закрой шторы, кондиционер, пылесос, "
                           "очиститель воздуха, входная дверь, замок, спальня, гостиная, кухня, поставь двадцать два градуса.")
    whisper_language: str = "ru"
    speaker_backend: str = "mfcc"        # "mfcc" (лёгкий) или "ecapa" (speechbrain, точнее)
    voice_grants_access: bool = False    # голос не открывает дверь: проверка по MFCC слабая, допуск даёт только лицо
    speaker_threshold: float = 0.50      # подбирается на своих записях: python scripts/evaluate_voice.py
    # --- доступ ---
    access_ttl_seconds: int = 300        # сколько действует допуск после распознавания лица/голоса


SETTINGS = Settings()
