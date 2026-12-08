"""Этап 1. Текстовый модуль: намерение (классификатор) + сущности (правила)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .config import DATA_DIR, MODELS_DIR, SETTINGS, WAKE_WORD
from .text_data import build_dataset

MODEL_PATH = MODELS_DIR / "intent_model.joblib"

# ---------- сущности ----------
DEVICE_STEMS = {
    "purifier": r"очистит",
    "light": r"свет\b|света|ламп|освещ|торшер|люстр",
    "ac": r"кондиц|кондей|кондер|климат|охлад",
    "vacuum": r"пылесос|робот",
    "curtains": r"штор|жалюзи|занавес",
    "lock": r"двер|замок|замк",
}
ROOM_STEMS = {"bedroom": r"спальн", "living": r"гостин|\bзал", "kitchen": r"кухн"}

_UNITS = {"ноль": 0, "один": 1, "одну": 1, "два": 2, "две": 2, "три": 3, "четыре": 4, "пять": 5,
          "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11,
          "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
          "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
          "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50, "шестьдесят": 60,
          "семьдесят": 70, "восемьдесят": 80, "девяносто": 90, "сто": 100,
          "первый": 1, "первую": 1, "первая": 1, "второй": 2, "вторую": 2, "вторая": 2,
          "третий": 3, "третью": 3, "третья": 3, "четвертый": 4, "пятый": 5}


@dataclass
class Command:
    raw: str
    intent: str
    confidence: float
    device: str | None = None
    room: str | None = None
    value: int | None = None


def normalize(text: str) -> str:
    t = text.lower().replace("ё", "е").strip()
    t = re.sub(WAKE_WORD + r"[\s,.!:-]*", "", t, count=1)   # «Джарвис, включи свет»
    return re.sub(r"\s+", " ", t)


def extract_device(text: str) -> str | None:
    best, best_pos = None, 10**9
    for kind, pat in DEVICE_STEMS.items():
        m = re.search(pat, text)
        if m and m.start() < best_pos:
            best, best_pos = kind, m.start()
    if best is None:                       # «сделай 25 градусов» — устройство понятно по единице
        if re.search(r"градус|температур", text):
            return "ac"
        if re.search(r"яркост", text):
            return "light"
    return best


def extract_room(text: str) -> str | None:
    for room, pat in ROOM_STEMS.items():
        if re.search(pat, text):
            return room
    return None


def extract_number(text: str) -> int | None:
    m = re.search(r"\d+", text)
    if m:
        return int(m.group())
    total, found = 0, False
    for tok in re.findall(r"[а-я]+", text):
        if tok in _UNITS:
            total += _UNITS[tok]
            found = True
    return total if found else None


# ---------- модель намерений ----------
def load_training_data() -> pd.DataFrame:
    df = build_dataset()
    user_file = DATA_DIR / "user_commands.csv"
    if user_file.exists():
        extra = pd.read_csv(user_file)
        df = pd.concat([df, extra[["text", "intent"]]], ignore_index=True)
    df["text"] = df["text"].map(normalize)
    return df


def make_model():
    # символьные n-граммы устойчивы к падежам, опечаткам и словам вроде «врубай»
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        LogisticRegression(max_iter=2000, C=10),
    )


def train(save: bool = True):
    df = load_training_data()
    model = make_model().fit(df["text"], df["intent"])
    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
    return model


class TextModule:
    def __init__(self, model=None):
        if model is None:
            model = joblib.load(MODEL_PATH) if Path(MODEL_PATH).exists() else train()
        self.model = model

    def parse(self, text: str) -> Command:
        t = normalize(text)
        if not t:
            return Command(text, "other", 0.0)
        proba = self.model.predict_proba([t])[0]
        i = proba.argmax()
        intent, conf = self.model.classes_[i], float(proba[i])
        device = extract_device(t)
        # устройства нет в тексте — это не команда для дома, даже если классификатор уверен
        room = extract_room(t)
        if device is None and room is not None and intent in ("on", "off"):
            device = "light"
        if intent != "other" and device is None and intent != "status":
            intent = "other"
        return Command(text, intent, conf, device, room, extract_number(t))
