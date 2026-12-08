"""Виртуальные устройства умного дома и исполнение команд над ними."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .config import STATE_FILE

# Допустимые диапазоны значений для команды «поставь N»
VALUE_RULES = {
    "ac": ("temperature", 16, 30, "°C"),
    "light": ("brightness", 0, 100, "%"),
    "purifier": ("level", 1, 3, ""),
    "curtains": ("open_percent", 0, 100, "%"),
}

# Какие действия требуют допуска (распознанное лицо или голос)
SENSITIVE = {("lock", "open")}


@dataclass
class Device:
    id: str
    name: str
    kind: str          # light | ac | vacuum | purifier | curtains | lock
    room: str | None
    state: dict = field(default_factory=dict)


@dataclass
class ActionResult:
    ok: bool
    message: str
    needs_auth: bool = False


def default_devices() -> list[Device]:
    return [
        Device("light_living", "Свет в гостиной", "light", "living", {"on": False, "brightness": 100}),
        Device("light_bedroom", "Свет в спальне", "light", "bedroom", {"on": False, "brightness": 100}),
        Device("light_kitchen", "Свет на кухне", "light", "kitchen", {"on": False, "brightness": 100}),
        Device("ac", "Кондиционер", "ac", "living", {"on": False, "temperature": 24}),
        Device("vacuum", "Робот-пылесос", "vacuum", None, {"on": False, "status": "на базе"}),
        Device("purifier", "Очиститель воздуха", "purifier", None, {"on": False, "level": 1}),
        Device("curtains", "Шторы", "curtains", "living", {"open_percent": 0}),
        Device("lock", "Входная дверь", "lock", None, {"locked": True}),
    ]


ROOM_RU = {"living": "в гостиной", "bedroom": "в спальне", "kitchen": "на кухне"}


class SmartHome:
    def __init__(self, state_file: Path | None = STATE_FILE):
        self.state_file = state_file
        self.devices: dict[str, Device] = {d.id: d for d in default_devices()}
        self.load()

    # ---------- сохранение ----------
    def save(self) -> None:
        if self.state_file is None:
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        data = {d.id: d.state for d in self.devices.values()}
        self.state_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self) -> None:
        if self.state_file is None or not Path(self.state_file).exists():
            return
        try:
            data = json.loads(Path(self.state_file).read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        for dev_id, state in data.items():
            if dev_id in self.devices:
                self.devices[dev_id].state.update(state)

    def reset(self) -> None:
        self.devices = {d.id: d for d in default_devices()}
        self.save()

    # ---------- выбор устройств ----------
    def select(self, kind: str, room: str | None) -> list[Device]:
        found = [d for d in self.devices.values() if d.kind == kind]
        if room and kind == "light":
            found = [d for d in found if d.room == room]
        return found

    # ---------- исполнение ----------
    def execute(self, intent: str, kind: str, room: str | None = None,
                value: int | None = None, authorized: bool = False) -> ActionResult:
        targets = self.select(kind, room)
        if not targets:
            return ActionResult(False, "Не нашёл такое устройство.")
        if (kind, intent) in SENSITIVE and not authorized:
            return ActionResult(False, "Для этого действия нужен допуск: покажите лицо камере "
                                       "или скажите команду голосом.", needs_auth=True)
        handler = getattr(self, f"_do_{intent}", None)
        if handler is None:
            return ActionResult(False, "Не знаю, как выполнить это действие.")
        msgs = []
        for d in targets:
            res = handler(d, value)
            if not res.ok:
                return res
            msgs.append(res.message)
        self.save()
        return ActionResult(True, " ".join(msgs))

    # --- обработчики ---
    def _do_on(self, d: Device, value):
        if d.kind == "vacuum":
            d.state.update(on=True, status="убирает")
            return ActionResult(True, "Пылесос начал уборку.")
        if d.kind == "lock":
            return self._do_close(d, value)
        if d.kind == "curtains":
            return self._do_open(d, value)
        d.state["on"] = True
        return ActionResult(True, f"{d.name}: включено.")

    def _do_off(self, d: Device, value):
        if d.kind == "vacuum":
            d.state.update(on=False, status="на базе")
            return ActionResult(True, "Пылесос вернулся на базу.")
        if d.kind == "lock":
            return self._do_close(d, value)
        if d.kind == "curtains":
            return self._do_close(d, value)
        d.state["on"] = False
        return ActionResult(True, f"{d.name}: выключено.")

    def _do_set(self, d: Device, value):
        rule = VALUE_RULES.get(d.kind)
        if rule is None:
            return ActionResult(False, f"{d.name}: для этого устройства нельзя задать значение.")
        key, lo, hi, unit = rule
        if value is None:
            return ActionResult(False, "Не расслышал число. Какое значение поставить?")
        if not lo <= value <= hi:
            return ActionResult(False, f"{d.name}: допустимо от {lo} до {hi}{unit}.")
        d.state[key] = value
        if d.kind in ("ac", "light", "purifier"):
            d.state["on"] = True
        return ActionResult(True, f"{d.name}: {value}{unit}.")

    def _do_open(self, d: Device, value):
        if d.kind == "lock":
            d.state["locked"] = False
            return ActionResult(True, "Дверь открыта.")
        if d.kind == "curtains":
            d.state["open_percent"] = 100
            return ActionResult(True, "Шторы открыты.")
        return ActionResult(False, f"{d.name}: нельзя «открыть».")

    def _do_close(self, d: Device, value):
        if d.kind == "lock":
            d.state["locked"] = True
            return ActionResult(True, "Дверь заперта.")
        if d.kind == "curtains":
            d.state["open_percent"] = 0
            return ActionResult(True, "Шторы закрыты.")
        return ActionResult(False, f"{d.name}: нельзя «закрыть».")

    def _do_status(self, d: Device, value):
        return ActionResult(True, f"{d.name}: {describe(d)}")

    def status_all(self) -> str:
        return "\n".join(f"{d.name}: {describe(d)}" for d in self.devices.values())


def describe(d: Device) -> str:
    s = d.state
    if d.kind == "light":
        return f"включён, яркость {s['brightness']}%" if s["on"] else "выключен"
    if d.kind == "ac":
        return f"включён, {s['temperature']}°C" if s["on"] else f"выключен (уставка {s['temperature']}°C)"
    if d.kind == "vacuum":
        return s["status"]
    if d.kind == "purifier":
        return f"включён, режим {s['level']}" if s["on"] else "выключен"
    if d.kind == "curtains":
        return f"открыты на {s['open_percent']}%"
    if d.kind == "lock":
        return "заперта" if s["locked"] else "открыта"
    return str(s)
