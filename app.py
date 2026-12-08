"""Веб-интерфейс «Умный дом».  Запуск:  streamlit run app.py"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import streamlit as st

from smarthome.access import AccessSession, read_events
from smarthome.assistant import Assistant
from smarthome.config import DATA_DIR, SETTINGS
from smarthome.devices import SmartHome, describe
from smarthome.text_module import TextModule

st.set_page_config(page_title="Умный дом — Джарвис", page_icon="🏠", layout="wide")

TEST_DIR = DATA_DIR
ICON = {"light": "💡", "ac": "❄️", "vacuum": "🤖", "purifier": "🌀", "curtains": "🌅", "lock": "🚪"}


# ---------- загрузка модулей (один раз) ----------
@st.cache_resource(show_spinner="Загружаю текстовую модель…")
def get_text():
    return TextModule()


@st.cache_resource(show_spinner="Загружаю модели лица (при первом запуске скачиваются ~40 МБ)…")
def get_face():
    try:
        from smarthome.face_module import FaceModule
        return FaceModule(), None
    except Exception as e:                      # noqa: BLE001
        return None, str(e)


@st.cache_resource(show_spinner="Загружаю распознавание речи (при первом запуске скачивается модель Whisper)…")
def get_speech():
    try:
        from smarthome.voice_module import SpeechRecognizer
        return SpeechRecognizer(), None
    except Exception as e:                      # noqa: BLE001
        return None, str(e)


@st.cache_resource
def get_speaker():
    from smarthome.voice_module import SpeakerVerifier
    return SpeakerVerifier()


if "home" not in st.session_state:
    st.session_state.home = SmartHome()
    st.session_state.access = AccessSession()
    st.session_state.chat = []

home: SmartHome = st.session_state.home
access: AccessSession = st.session_state.access
face, face_err = get_face()
speech, speech_err = get_speech()
speaker = get_speaker()
assistant = Assistant(home, get_text(), access, face=face, speech=speech, speaker=speaker)

tab_panel, tab_text, tab_voice, tab_face, tab_enroll, tab_log = st.tabs(
    ["🏠 Панель", "⌨️ Текст", "🎤 Голос", "🙂 Вход по лицу", "➕ Регистрация", "📜 Журнал"])

# ---------- текст ----------
with tab_text:
    st.write("Напишите команду своими словами. Можно начать с «Джарвис, …».")
    for who, msg in st.session_state.chat:
        st.chat_message(who).write(msg)
    prompt = st.chat_input("Например: включи свет в спальне")
    if prompt:
        r = assistant.handle_text(prompt)
        st.session_state.chat += [("user", prompt), ("assistant", r.message)]
        st.rerun()

# ---------- голос ----------
with tab_voice:
    st.write("Нажмите на микрофон, скажите команду, остановите запись.")
    audio = st.audio_input("Голосовая команда")
    if audio is not None and st.button("Выполнить голосовую команду", type="primary"):
        from smarthome.voice_module import load_audio
        st.session_state.voice_reply = assistant.handle_audio(load_audio(audio.getvalue()))
    r = st.session_state.get("voice_reply")
    if r is not None:
        if r.transcript:
            st.write(f"🗣 Распознано: **{r.transcript}**")
        if r.speaker_score is not None:
            st.write(f"Голос: {'узнан — ' + r.speaker if r.speaker else 'не узнан'} (близость {r.speaker_score:.2f})")
        (st.success if r.ok else st.warning)(r.message)

# ---------- лицо ----------
def decode(img_file):
    import cv2
    return cv2.imdecode(np.frombuffer(img_file.getvalue(), np.uint8), cv2.IMREAD_COLOR)


with tab_face:
    st.write("Встаньте перед камерой ноутбука и сделайте снимок — как будто подошли к двери.")
    shot = st.camera_input("Камера у двери")
    if shot is not None:
        shot_id = hash(shot.getvalue())
        if st.session_state.get("last_shot_id") != shot_id:      # новый снимок — обрабатываем один раз
            st.session_state.last_shot_id = shot_id
            bgr = decode(shot)
            res, msg = assistant.handle_face(bgr)
            st.session_state.face_view = (bgr, res, msg)
    fv = st.session_state.get("face_view")
    if shot is not None and fv is not None:
        bgr, res, msg = fv
        if res is not None and res.box:
            import cv2
            st.image(cv2.cvtColor(face.draw(bgr, res), cv2.COLOR_BGR2RGB), width=480)
        (st.success if res is not None and res.name else st.error)(msg)

# ---------- регистрация ----------
with tab_enroll:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Лицо")
        name = st.text_input("Имя", value="Томи", key="face_name")
        st.caption("Для регистрации — 4–6 снимков: прямо, чуть в стороны, при разном свете. "
                   "Для оценки точности — ещё 10+ тестовых снимков «это я» и несколько «чужое лицо».")
        purpose = st.radio("Что делаем со снимком", ["Регистрация", "Тест: это я", "Тест: чужое лицо"],
                           key="face_purpose", horizontal=True)
        shot2 = st.camera_input("Снимок", key="enroll_cam")
        if shot2 is not None and face is not None and st.button("Сохранить снимок"):
            if purpose == "Регистрация":
                ok, msg = face.enroll(name.strip(), decode(shot2))
                (st.success if ok else st.error)(msg)
            else:
                folder = TEST_DIR / "face_eval" / ("owner" if purpose == "Тест: это я" else "others")
                folder.mkdir(parents=True, exist_ok=True)
                f = folder / f"{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                f.write_bytes(shot2.getvalue())
                st.success(f"Тестовый снимок сохранён: {f.relative_to(TEST_DIR.parent)}")
        if face is not None:
            st.write("В базе:", ", ".join(face.db.names()) or "никого")
            if face.db.names() and st.button("Удалить всех из базы лиц"):
                for n in face.db.names():
                    face.db.remove(n)
                st.rerun()
    with c2:
        st.subheader("Голос")
        vname = st.text_input("Имя", value="Томи", key="voice_name")
        st.caption("Запишите 4–6 коротких фраз (3–5 секунд), например «Джарвис, открой дверь», разным тоном.")
        vpurpose = st.radio("Что делаем с записью", ["Регистрация", "Тест: это я", "Тест: чужой голос"],
                            key="voice_purpose", horizontal=True)
        a2 = st.audio_input("Запись", key="enroll_mic")
        if a2 is not None and st.button("Сохранить запись"):
            if vpurpose == "Регистрация":
                from smarthome.voice_module import load_audio
                n = speaker.enroll(vname.strip(), load_audio(a2.getvalue()))
                st.success(f"Сохранена запись №{n} для «{vname}».")
            else:
                folder = TEST_DIR / "voice_eval" / ("owner" if vpurpose == "Тест: это я" else "others")
                folder.mkdir(parents=True, exist_ok=True)
                f = folder / f"{time.strftime('%Y%m%d_%H%M%S')}.wav"
                f.write_bytes(a2.getvalue())
                st.success(f"Тестовая запись сохранена: {f.relative_to(TEST_DIR.parent)}")
        st.write("В базе:", ", ".join(speaker.names()) or "никого")
        if speaker.names() and st.button("Удалить всех из базы голосов"):
            for n in speaker.names():
                speaker.remove(n)
            st.rerun()

# ---------- журнал ----------
with tab_log:
    ev = read_events(200)
    if ev:
        st.dataframe(pd.DataFrame(ev), width="stretch", hide_index=True)
    else:
        st.write("Пока пусто.")

# ===== рисуем в самом конце, чтобы всегда показывать актуальное состояние =====
with tab_panel:
    cols = st.columns(4)
    for i, d in enumerate(home.devices.values()):
        with cols[i % 4].container(border=True):
            st.markdown(f"### {ICON[d.kind]} {d.name}")
            st.write(describe(d))


with st.sidebar:
    st.title("🏠 Джарвис")
    if access.active:
        st.success(f"Допуск: **{access.who}** ({'лицо' if access.via == 'face' else 'голос'}), "
                   f"ещё {access.seconds_left()} с")
        if st.button("Снять допуск"):
            access.revoke(); st.rerun()
    else:
        st.info("Допуска нет: открыть дверь можно только после распознавания лица или голоса.")
    st.caption(f"Whisper: {SETTINGS.whisper_model} · голос: {SETTINGS.speaker_backend}")
    if face_err:
        st.warning(f"Лица недоступны: {face_err}")
    if speech_err:
        st.warning(f"Речь недоступна: {speech_err}")
    if st.button("Сбросить устройства"):
        home.reset(); st.rerun()

