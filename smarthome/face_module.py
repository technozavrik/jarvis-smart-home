"""Этап 2. Распознавание лиц: детектор YuNet + эмбеддинги SFace (оба — в самом OpenCV, без dlib/torch).

Схема (лекция 11): кадр → детекция лица → выравнивание → вектор-эмбеддинг →
косинусная близость к эмбеддингам зарегистрированных людей → порог → «свой / чужой».
Модели скачиваются один раз в папку models/ (≈ 40 МБ).
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import FACES_DIR, MODELS_DIR, SETTINGS

DETECTOR_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
                "face_detection_yunet/face_detection_yunet_2023mar.onnx")
RECOGNIZER_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
                  "face_recognition_sface/face_recognition_sface_2021dec.onnx")


def ensure_models() -> tuple[Path, Path]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for url in (DETECTOR_URL, RECOGNIZER_URL):
        p = MODELS_DIR / url.rsplit("/", 1)[1]
        if not p.exists():
            print(f"Скачиваю {p.name} ...")
            tmp = p.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)     # сначала во временный файл — чтобы не остался обрубок
            tmp.replace(p)
        paths.append(p)
    return paths[0], paths[1]


@dataclass
class FaceResult:
    name: str | None        # None — лицо найдено, но не опознано; "" — лица в кадре нет
    score: float            # косинусная близость к лучшему совпадению
    box: tuple | None = None
    n_faces: int = 0


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


class FaceDB:
    """Папка data/faces/<имя>.npy; в каждом файле — матрица эмбеддингов (несколько фото одного человека)."""

    def __init__(self, folder: Path = FACES_DIR):
        self.folder = Path(folder)

    def add(self, name: str, emb: np.ndarray) -> int:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{name}.npy"
        embs = np.vstack([np.load(path), emb.reshape(1, -1)]) if path.exists() else emb.reshape(1, -1)
        np.save(path, embs)
        return len(embs)

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.folder.glob("*.npy")) if self.folder.exists() else []

    def remove(self, name: str) -> None:
        (self.folder / f"{name}.npy").unlink(missing_ok=True)

    def best_match(self, emb: np.ndarray) -> tuple[str | None, float]:
        best_name, best = None, -1.0
        for name in self.names():
            for e in np.load(self.folder / f"{name}.npy"):
                s = cosine(emb, e)
                if s > best:
                    best_name, best = name, s
        return best_name, best


class FaceModule:
    def __init__(self, db: FaceDB | None = None, threshold: float | None = None):
        import cv2
        self.cv2 = cv2
        det_path, rec_path = ensure_models()
        self.detector = cv2.FaceDetectorYN.create(str(det_path), "", (320, 320), score_threshold=0.8)
        self.recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")
        self.db = db or FaceDB()
        self.threshold = SETTINGS.face_threshold if threshold is None else threshold

    # --- низкоуровневое ---
    def detect(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(bgr)
        return faces if faces is not None else np.empty((0, 15))

    def embed(self, bgr: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(bgr, face_row)
        return self.recognizer.feature(aligned).ravel()

    def _largest(self, faces: np.ndarray) -> np.ndarray:
        return faces[np.argmax(faces[:, 2] * faces[:, 3])]

    # --- API для приложения ---
    def enroll(self, name: str, bgr: np.ndarray) -> tuple[bool, str]:
        faces = self.detect(bgr)
        if len(faces) == 0:
            return False, "Лицо в кадре не найдено."
        if len(faces) > 1:
            return False, "В кадре несколько лиц — нужен один человек."
        n = self.db.add(name, self.embed(bgr, faces[0]))
        return True, f"Сохранено фото №{n} для «{name}»."

    def identify(self, bgr: np.ndarray) -> FaceResult:
        faces = self.detect(bgr)
        if len(faces) == 0:
            return FaceResult("", 0.0, None, 0)
        f = self._largest(faces)
        box = tuple(int(v) for v in f[:4])
        name, score = self.db.best_match(self.embed(bgr, f))
        if name is not None and score >= self.threshold:
            return FaceResult(name, score, box, len(faces))
        return FaceResult(None, max(score, 0.0), box, len(faces))

    def draw(self, bgr: np.ndarray, res: FaceResult) -> np.ndarray:
        out = bgr.copy()
        if res.box:
            x, y, w, h = res.box
            ok = res.name is not None
            color = (0, 180, 0) if ok else (0, 0, 220)
            self.cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
            label = f"{'ok' if ok else 'unknown'} {res.score:.2f}"
            self.cv2.putText(out, label, (x, max(y - 8, 12)), self.cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        return out
