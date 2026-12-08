"""Этап 3. Голос: распознавание речи (Whisper) и проверка говорящего.

Речь → текст: faster-whisper (модель скачивается один раз при первом запуске).
Кто говорит: два варианта на выбор (в отчёте можно сравнить)
  * "mfcc"  — лёгкий базовый: средние/стд. MFCC-коэффициенты записи (лекция 13), без нейросети;
  * "ecapa" — предобученная нейросеть SpeechBrain ECAPA-TDNN (точнее; нужен pip install speechbrain torch).
Сравнение — косинусная близость к сохранённым эмбеддингам, порог задаётся в config.py.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from .config import SETTINGS, VOICES_DIR

SR = 16000


def load_audio(data: bytes | str | Path, sr: int = SR) -> np.ndarray:
    """WAV/MP3/… (байты или путь) → моно float32 с частотой 16 кГц."""
    import librosa
    src = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else str(data)
    y, _ = librosa.load(src, sr=sr, mono=True)
    return y.astype(np.float32)


# ---------------- распознавание речи ----------------
class SpeechRecognizer:
    def __init__(self, model_size: str | None = None, language: str | None = None):
        from faster_whisper import WhisperModel
        self.language = language or SETTINGS.whisper_language
        self.model = WhisperModel(model_size or SETTINGS.whisper_model, device="cpu", compute_type="int8")

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(audio, language=self.language, vad_filter=True,
                                            beam_size=5, condition_on_previous_text=False,
                                            initial_prompt=SETTINGS.whisper_prompt)
        return " ".join(s.text.strip() for s in segments).strip()


# ---------------- говорящий ----------------
def trim_silence(y: np.ndarray, top_db: int = 30) -> np.ndarray:
    import librosa
    yt, _ = librosa.effects.trim(y, top_db=top_db)
    return yt if len(yt) > SR // 4 else y


def mfcc_embedding(y: np.ndarray) -> np.ndarray:
    import librosa
    y = trim_silence(y)
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20, n_fft=512, hop_length=160)
    # c0 (громкость) отбрасываем — голос не должен зависеть от того, как близко микрофон
    feats = np.concatenate([m[1:].mean(axis=1), m[1:].std(axis=1)])
    return feats.astype(np.float32)


class EcapaEmbedder:
    def __init__(self):
        from speechbrain.inference.speaker import EncoderClassifier   # speechbrain >= 1.0
        import torch
        self.torch = torch
        self.model = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(Path(VOICES_DIR).parent.parent / "models" / "ecapa"))

    def __call__(self, y: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            e = self.model.encode_batch(self.torch.from_numpy(trim_silence(y)).unsqueeze(0))
        return e.squeeze().cpu().numpy().astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class SpeakerVerifier:
    """Хранит эмбеддинги в data/voices/<имя>.<backend>.npy (разные backend не смешиваются)."""

    def __init__(self, backend: str | None = None, threshold: float | None = None, folder: Path = VOICES_DIR):
        self.backend = backend or SETTINGS.speaker_backend
        self.threshold = SETTINGS.speaker_threshold if threshold is None else threshold
        self.folder = Path(folder)
        self._embed = EcapaEmbedder() if self.backend == "ecapa" else mfcc_embedding

    def embed(self, y: np.ndarray) -> np.ndarray:
        return self._embed(y)

    def _path(self, name: str) -> Path:
        return self.folder / f"{name}.{self.backend}.npy"

    def names(self) -> list[str]:
        if not self.folder.exists():
            return []
        suf = f".{self.backend}.npy"
        return sorted(p.name[: -len(suf)] for p in self.folder.glob(f"*{suf}"))

    def enroll(self, name: str, y: np.ndarray) -> int:
        self.folder.mkdir(parents=True, exist_ok=True)
        e = self.embed(y).reshape(1, -1)
        p = self._path(name)
        embs = np.vstack([np.load(p), e]) if p.exists() else e
        np.save(p, embs)
        return len(embs)

    def remove(self, name: str) -> None:
        self._path(name).unlink(missing_ok=True)

    def similarity(self, e: np.ndarray, refs: np.ndarray) -> float:
        """Похожесть записи на эмбеддинги человека, от 0 до 1.

        ecapa: косинус к центроиду (стандарт для speaker verification).
        mfcc:  у «сырых» MFCC косинус между любыми людьми ≈ 1, поэтому считаем расстояние
               по каждому признаку в единицах его разброса у владельца (диагональное
               расстояние Махаланобиса) и переводим в похожесть exp(-d/2).
        """
        mu = refs.mean(axis=0)
        if self.backend == "ecapa":
            return max(0.0, cosine(e, mu))
        var = refs.var(axis=0) if len(refs) > 1 else np.zeros_like(mu)
        sigma = np.sqrt(var + (0.1 * np.abs(mu) + 0.5) ** 2)    # пол разброса — защита от деления на ~0
        d = float(np.mean(((e - mu) / sigma) ** 2))
        return float(np.exp(-d / 2))

    def score(self, y: np.ndarray) -> tuple[str | None, float]:
        names = self.names()
        if not names:
            return None, 0.0
        e = self.embed(y)
        best_name, best = None, -1.0
        for n in names:
            sc = self.similarity(e, np.load(self._path(n)))
            if sc > best:
                best_name, best = n, sc
        return best_name, best

    def verify(self, y: np.ndarray) -> tuple[str | None, float]:
        name, s = self.score(y)
        return (name, s) if name is not None and s >= self.threshold else (None, s)
