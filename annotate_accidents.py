"""Resumable manual road, exclusion and event editors for an evaluation manifest.

    python annotate_accidents.py --manifest /absolute/manifest.json --mode roads
    python annotate_accidents.py --manifest /absolute/manifest.json --mode events --review

No label is created until a person confirms saving. --list needs no GUI imports.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

from accident_annotations import (atomic_write_json, event_bbox_at, load_json, validate_events,
                                  validate_geometry)

MODES = {"roads": "road_annotation", "exclusions": "exclusion_annotation", "events": "event_annotation"}


def load_manifest(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("--manifest должен быть абсолютным путём")
    data = load_json(path)
    videos = data.get("videos") if isinstance(data, dict) else data
    if not isinstance(videos, list) or not videos:
        raise ValueError("манифест должен содержать непустой список videos")
    ids, destinations = set(), set()
    for row in videos:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("каждому видео нужен строковый id")
        if row["id"] in ids:
            raise ValueError(f"повторяется id: {row['id']}")
        ids.add(row["id"])
        if not isinstance(row.get("filename"), str) or not row["filename"]:
            raise ValueError(f"{row['id']}: требуется filename")
        for field in ("source", *MODES.values()):
            if not isinstance(row.get(field), str) or not Path(row[field]).is_absolute():
                raise ValueError(f"{row['id']}.{field}: требуется абсолютный путь")
        source = Path(row["source"]).resolve()
        for field in MODES.values():
            dest = Path(row[field]).resolve()
            if dest == source or dest in destinations:
                raise ValueError(f"повторяется или совпадает с видео путь разметки: {dest}")
            destinations.add(dest)
        for field in ("width", "height", "frames"):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{row['id']}.{field}: требуется положительное целое")
        for field in ("fps", "duration_s"):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{row['id']}.{field}: требуется положительное конечное число")
    return videos


def annotation_status(row, mode):
    path = Path(row[MODES[mode]])
    if not path.exists():
        return False, "ожидает разметки (файла нет)"
    try:
        data = load_json(path)
        if mode == "events":
            validate_events(data, duration_s=row["duration_s"])
        else:
            validate_geometry(data, kind=mode)
        _matches_video(data, row)
    except (ValueError, OSError) as exc:
        return False, f"нужна проверка: {exc}"
    count = len(data[{"roads": "parts", "exclusions": "regions", "events": "events"}[mode]])
    return True, f"проверено, объектов: {count}"


def _matches_video(data, row):
    if data["frame_size"] != [row["width"], row["height"]]:
        raise ValueError("frame_size разметки отличается от манифеста")
    if Path(data["video"]).name != row["filename"]:
        raise ValueError("video разметки отличается от filename в манифесте")


def _base(row):
    return {"video": row["filename"], "frame_size": [row["width"], row["height"]], "reviewed": True}


class SaveConfirmation:
    """A second S confirms precisely the content shown after the first S."""
    def __init__(self):
        self.pending = None

    def confirm(self, data):
        signature = json.dumps(data, sort_keys=True, allow_nan=False)
        if signature != self.pending:
            self.pending = signature
            raise ValueError("ПРОВЕРЕНО ВРУЧНУ? Нажмите S ещё раз: сохранить и перейти дальше")
        self.pending = None


def edit_polygons(rows, mode, width):
    # Importing Qt/OpenCV GUI code is deliberately delayed until after --list.
    import cv2
    from annotate_road import Editor, HELP, Source, Text
    from road_parts import RoadParts

    editor = Editor(Text(), width=width)
    try:
        for number, row in enumerate(rows, 1):
            destination = Path(row[MODES[mode]])
            source = Source(row["source"], width=width)
            try:
                if [source.W, source.H] != [row["width"], row["height"]]:
                    raise ValueError(f"Размер видео изменился: {row['source']}")
                key = "parts" if mode == "roads" else "regions"
                polygons = []
                if destination.exists():
                    data = validate_geometry(load_json(destination), kind=mode, require_reviewed=False)
                    _matches_video(data, row)
                    polygons = copy.deepcopy(data[key])
                road = RoadParts(polygons, row["filename"], [source.W, source.H])
                confirmation = SaveConfirmation()

                def save(current):
                    incomplete = [p for p in current.parts if 0 < len(p["points"]) < 3]
                    if incomplete:
                        raise ValueError("Есть незаконченный полигон: добавьте вершины или удалите его X")
                    document = _base(row)
                    if mode == "exclusions":
                        document["schema_version"] = 1
                    document[key] = copy.deepcopy([p for p in current.parts if len(p["points"]) >= 3])
                    validate_geometry(document, kind=mode)
                    confirmation.confirm(document)
                    atomic_write_json(destination, document)
                    return f"Сохранено и подтверждено: {destination}"

                what = "ДОРОГА: обведите разрешённую область, можно один полигон" if mode == "roads" else "ИСКЛЮЧЕНИЯ: обведите неподвижные помехи; пустой список допустим"
                help_lines = list(HELP)
                help_lines[2] = "S, затем S: подтвердить проверку, сохранить, далее   Q: выйти   B/T: фон   A/D: кадр -2/+2 с"
                if mode == "exclusions":
                    help_lines.append("Нет исключений: R очистить всё, затем S и S — явно сохранить проверенный пустой список")
                print(f"[{number}/{len(rows)}] {what}: {row['filename']}", flush=True)
                result = editor.edit(road, source, save,
                                     header=[f"[{number}/{len(rows)}] {row['filename']}", what],
                                     help_lines=help_lines, show="frame", camera=True,
                                     min_parts=1 if mode == "roads" else 0,
                                     validate_parts=mode == "roads")
                if result != "saved":
                    print("Остановлено. Повторный запуск продолжит с неподтверждённого видео.")
                    return
            finally:
                source.cap.release()
    finally:
        cv2.destroyAllWindows()
    print("Вся очередь подтверждена и сохранена.")


class EventEditor:
    """Frame-accurate intervals and normalized event rectangles/keyframes."""
    WIN = "Accident events - manual review"

    def __init__(self, text, width=1200):
        import cv2
        import numpy as np
        from annotate_road import norm_key

        self.cv, self.np, self.text, self.width = cv2, np, text, width
        self.read_key = lambda delay: norm_key(cv2.waitKeyEx(delay))
        self.events = []
        self.active = -1
        self.drag = None
        self.cap = None
        cv2.namedWindow(self.WIN, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        cv2.setMouseCallback(self.WIN, self.mouse)

    def _touch(self):
        self.dirty = True
        self.confirmation.pending = None
        self.quit_armed = False

    def _point(self, x, y):
        return [min(1., max(0., x / self.width)), min(1., max(0., y / self.dh))]

    def mouse(self, event, x, y, flags=0, param=None):
        if self.cap is None:
            return
        cv = self.cv
        if event == cv.EVENT_LBUTTONDOWN and self.dh + 4 <= y <= self.dh + 28:
            fraction = min(1., max(0., (x - 12) / max(1, self.width - 24)))
            self.index = round(fraction * (self.row["frames"] - 1))
            self.playing = False
            return
        if event == cv.EVENT_LBUTTONDOWN and 0 <= y < self.dh:
            if self.active < 0:
                self.status = "Сначала N: добавить событие, затем протяните рамку мышью"
                return
            current = self.events[self.active]
            if not current['start_s'] <= self.index / self.row['fps'] <= current['end_s']:
                self.status = "Для bbox выберите кадр внутри интервала события (I/O меняют границы)"
                return
            self.playing = False
            self.drag = self._point(x, y)
        elif event in (cv.EVENT_MOUSEMOVE, cv.EVENT_LBUTTONUP) and self.drag is not None:
            end = self._point(x, y)
            a = self.drag
            event_doc = self.events[self.active]
            box = [min(a[0], end[0]), min(a[1], end[1]),
                   max(a[0], end[0]), max(a[1], end[1])]
            event_doc["bbox_xyxy_norm"] = box
            current_s = self.index / self.row["fps"]
            event_doc["bbox_reference_time_s"] = current_s
            if "bbox_keyframes" in event_doc:
                # Correct the visible frame without leaving an old keyframe
                # overriding the user's new rectangle.
                keys = [k for k in event_doc["bbox_keyframes"]
                        if abs(k["time_s"] - current_s) > 1e-8]
                keys.append({"time_s": current_s, "bbox_xyxy_norm": list(box)})
                event_doc["bbox_keyframes"] = sorted(keys, key=lambda k: k["time_s"])
            self._touch()
            if event == cv.EVENT_LBUTTONUP:
                self.drag = None

    def _document(self):
        document = _base(self.row)
        document.update(schema_version=1, events=copy.deepcopy(self.events),
                        reviewer_type="human", human_reviewed=True,
                        annotation_method="Interactive source-video review and explicit double-S confirmation")
        return document

    def _command(self, key):
        """Apply one key; returns saved/quit only after explicit confirmation."""
        if key not in ("q", "esc"):
            self.quit_armed = False
        if key in ("q", "esc"):
            if self.dirty and not self.quit_armed:
                self.quit_armed = True
                self.status = "Есть несохранённое: S сохранить; ещё раз Q/Esc выйти без сохранения"
            else:
                return "quit"
        elif key == "space":
            self.playing = not self.playing
            self.last_tick = time.monotonic()
        elif key in ("left", ",", "right", ".", "a", "d", "pgup", "pgdn", "[", "]"):
            seconds = {"a": -1, "d": 1, "pgup": -10, "pgdn": 10, "[": -10, "]": 10}
            step = round(seconds[key] * self.row["fps"]) if key in seconds else (-1 if key in ("left", ",") else 1)
            self.index = min(self.row["frames"] - 1, max(0, self.index + step))
            self.playing = False
        elif key == "n":
            used = {event["id"] for event in self.events}
            number = 1
            while f"event{number}" in used:
                number += 1
            start = min(self.index / self.row["fps"], self.row["duration_s"] - 1 / self.row["fps"])
            self.events.append({"id": f"event{number}", "start_s": max(0., start),
                                "end_s": min(self.row["duration_s"], start + 1.),
                                "bbox_xyxy_norm": None})
            self.active = len(self.events) - 1
            self.no_events = False
            self.playing = False
            self._touch()
            self.status = "Новое событие: I начало, O конец (включает текущий кадр), протяните bbox мышью"
        elif key == "tab" and self.events:
            self.active = (self.active + 1) % len(self.events)
            self.index = min(self.row["frames"] - 1, round(self.events[self.active]["start_s"] * self.row["fps"]))
            self.playing = False
        elif key == "x" and self.active >= 0:
            self.events.pop(self.active)
            self.active = min(self.active, len(self.events) - 1)
            self.no_events = False
            self._touch()
        elif key in ("i", "o") and self.active >= 0:
            event = self.events[self.active]
            if key == "i":
                event["start_s"] = min(self.row["duration_s"], self.index / self.row["fps"])
                event["onset_known"] = True
                event["start_uncertainty_s"] = [event["start_s"], event["start_s"]]
            else:
                event["end_s"] = min(self.row["duration_s"], (self.index + 1) / self.row["fps"])
            if event.get('bbox_keyframes') and event['start_s'] < event['end_s']:
                # Keep localization editable after correcting an interval:
                # interpolate its new boundaries and remove out-of-event keys.
                start, end = event['start_s'], event['end_s']
                first, last = event_bbox_at(event, start), event_bbox_at(event, end)
                middle = [k for k in event['bbox_keyframes'] if start < k['time_s'] < end]
                event['bbox_keyframes'] = ([{'time_s': start, 'bbox_xyxy_norm': first}] + middle +
                                          [{'time_s': end, 'bbox_xyxy_norm': last}])
            self.playing = False
            self._touch()
        elif key == "0":
            if self.events:
                self.status = "Сначала удалите события X, затем 0: явно отметить «событий нет»"
            else:
                self.no_events = True
                self._touch()
                self.status = "Явно отмечено: событий нет. S, затем S — подтвердить и сохранить"
        elif key == "s":
            self.playing = False
            try:
                if not self.events and not self.no_events:
                    raise ValueError("Пустой список ещё не проверен: 0 явно отметить «событий нет»")
                document = self._document()
                validate_events(document, duration_s=self.row["duration_s"])
                self.confirmation.confirm(document)
                atomic_write_json(self.destination, document)
            except (ValueError, OSError) as exc:
                self.status = str(exc)
            else:
                self.dirty = False
                print(f"Сохранено и подтверждено: {self.destination}", flush=True)
                return "saved"
        return None

    def _paint(self, frame, number, total):
        cv, np = self.cv, self.np
        canvas = np.full((self.dh + 194, self.width, 3), 245, np.uint8)
        canvas[:self.dh] = cv.resize(frame, (self.width, self.dh))
        current_s = self.index / self.row["fps"]
        for i, event in enumerate(self.events):
            selected = i == self.active
            if not selected and not event["start_s"] <= current_s <= event["end_s"]:
                continue
            box = event_bbox_at(event, current_s) if event.get("bbox_xyxy_norm") else None
            if not box:
                continue
            x1, y1, x2, y2 = [int(v * scale) for v, scale in zip(box, [self.width, self.dh] * 2)]
            color = (0, 215, 255) if selected else (80, 240, 80)
            cv.rectangle(canvas, (x1, y1), (x2, y2), color, 3 if selected else 1)
            self.text.draw(canvas, event["id"] + (" (выбрано)" if selected else ""),
                           max(0, x1), max(0, y1 - 20), size=16, color=color)
        left, right, y = 12, self.width - 12, self.dh + 16
        cv.line(canvas, (left, y), (right, y), (150, 150, 150), 4)
        for event in self.events:
            a = left + round((right - left) * event["start_s"] / self.row["duration_s"])
            b = left + round((right - left) * event["end_s"] / self.row["duration_s"])
            cv.line(canvas, (a, y), (b, y), (60, 150, 60), 8)
        cursor = left + round((right - left) * self.index / max(1, self.row["frames"] - 1))
        cv.circle(canvas, (cursor, y), 7, (20, 20, 220), -1)
        selected = self.events[self.active] if self.active >= 0 else None
        detail = (f"{selected['id']}: {selected['start_s']:.3f} — {selected['end_s']:.3f} с; "
                  f"bbox {'задан' if selected.get('bbox_xyxy_norm') else 'НЕ ЗАДАН'}") if selected else ("ЯВНО ПРОВЕРЕНО: событий нет" if self.no_events else "Ещё не размечено: N добавить событие; 0 явно отметить отсутствие")
        lines = [f"[{number}/{total}] {self.row['filename']}   {'ВОСПРОИЗВЕДЕНИЕ' if self.playing else 'ПАУЗА'}   кадр {self.index + 1}/{self.row['frames']}   {current_s:.3f}/{self.row['duration_s']:.3f} с",
                 f"Событий: {len(self.events)}   {detail}",
                 "Пробел: пуск/пауза   ←/→ или ,/.: ±кадр   A/D: ±1 с   [/]: ±10 с   Клик по шкале: переход",
                 "N: добавить   Tab: следующее событие   X: удалить   I: начало   O: конец (включая текущий кадр)",
                 "ЛКМ протянуть: bbox выбранного события   0: явно нет событий   S, затем S: проверить/сохранить/далее   Q: выйти",
                 self.status or ("Есть несохранённая разметка" if self.dirty else "Просмотрите видео целиком перед сохранением")]
        for i, line in enumerate(lines):
            self.text.draw(canvas, line, 8, self.dh + 34 + i * 25, size=14,
                           color=(0, 0, 180) if i == 5 else (30, 30, 30))
        cv.imshow(self.WIN, canvas)

    def edit(self, row, number=1, total=1):
        cv = self.cv
        self.row, self.destination = row, Path(row["event_annotation"])
        self.events = []
        self.no_events = False
        if self.destination.exists():
            saved = validate_events(load_json(self.destination), duration_s=row["duration_s"], require_reviewed=False)
            _matches_video(saved, row)
            self.events = copy.deepcopy(saved["events"])
            self.no_events = saved.get("reviewed") is True and not self.events
        self.active = 0 if self.events else -1
        self.dh = round(row["height"] * self.width / row["width"])
        self.drag = None
        self.dirty = self.playing = self.quit_armed = False
        self.confirmation = SaveConfirmation()
        self.status = ""
        self.index = 0
        self.last_tick = time.monotonic()
        self.cap = cv.VideoCapture(row["source"])
        try:
            if not self.cap.isOpened():
                raise ValueError(f"Не открывается видео: {row['source']}")
            if [int(self.cap.get(cv.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv.CAP_PROP_FRAME_HEIGHT))] != [row["width"], row["height"]]:
                raise ValueError("Размер видео отличается от манифеста")
            last_index, frame = -1, None
            while True:
                if self.index != last_index:
                    if self.index != last_index + 1:
                        self.cap.set(cv.CAP_PROP_POS_FRAMES, self.index)
                    ok, current = self.cap.read()
                    if not ok:
                        raise ValueError(f"Не читается кадр {self.index + 1}: {row['source']}")
                    last_index, frame = self.index, current
                self._paint(frame, number, total)
                key = self.read_key(15)
                if key is not None:
                    self.status = ""
                    result = self._command(key)
                    if result:
                        return result
                if cv.getWindowProperty(self.WIN, cv.WND_PROP_VISIBLE) < 1:
                    return "quit"
                now = time.monotonic()
                if self.playing:
                    step = int((now - self.last_tick) * row["fps"])
                    if step:
                        self.index = min(row["frames"] - 1, self.index + step)
                        self.last_tick += step / row["fps"]
                        if self.index == row["frames"] - 1:
                            self.playing = False
                else:
                    self.last_tick = now
        finally:
            self.cap.release()
            self.cap = None


def edit_events(rows, width):
    import cv2
    from flow_canvas import Text

    editor = EventEditor(Text(), width)
    try:
        for number, row in enumerate(rows, 1):
            print(f"[{number}/{len(rows)}] СОБЫТИЯ: {row['filename']}", flush=True)
            if editor.edit(row, number, len(rows)) != "saved":
                print("Остановлено. Повторный запуск продолжит с неподтверждённого видео.")
                return
    finally:
        cv2.destroyAllWindows()
    print("Вся очередь подтверждена и сохранена.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Абсолютный путь к манифесту")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--list", action="store_true", help="Показать очередь без открытия окна")
    parser.add_argument("--review", action="store_true", help="Открыть все видео, включая уже сохранённые")
    parser.add_argument("--width", type=int, default=1200)
    args = parser.parse_args(argv)
    if args.width < 480:
        parser.error("--width должен быть не меньше 480")
    try:
        videos = load_manifest(args.manifest)
        rows = []
        for row in videos:
            complete, status = annotation_status(row, args.mode)
            include = args.review or not complete
            if args.list:
                marker = ">" if include else "-"
                print(f"{marker} {row['id']} | {status} | {row[MODES[args.mode]]}")
            if include:
                rows.append(row)
        print(f"К открытию: {len(rows)} из {len(videos)} ({args.mode}).", flush=True)
        if args.list or not rows:
            return 0
        for row in rows:
            if not Path(row["source"]).is_file():
                raise ValueError(f"Видео не найдено: {row['source']}")
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise ValueError("Для редактора нужен графический сеанс DISPLAY/WAYLAND_DISPLAY; --list работает без него")
        if args.mode == "events":
            edit_events(rows, args.width)
        else:
            edit_polygons(rows, args.mode, args.width)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
