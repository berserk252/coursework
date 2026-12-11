"""
Векторное поле внутри частей дороги и маски неподвижного переднего плана.
По умолчанию используются оптический поток и фон без нейросетей. Отдельный
--velocity_source yolo_tracks использует CPU-треки и локальную оценку скорости.

    ┌──────────────────────────┬──────────────────────────┐
    │ видео + стрелки поля     │ скорость по частям V(t)  │
    │ + части дороги (пунктир) │ скорость в дырке/вокруг  │
    │ + дырки (полигоны)       │ div и |rot| в частях     │
    ├──────────────────────────┼──────────────────────────┤
    │ дивергенция              │ ротор                    │
    │ (область анализа и дырки │ (то же)                  │
    │  обведены)               │                          │
    └──────────────────────────┴──────────────────────────┘

По умолчанию зоны определяются по первым 10 с движения каждой сцены.
Прежние ручные JSON используются только при --road_mode manual.

Поле -- очищенный оптический поток (flow_filters.FlowCleaner), обнулённый вне
частей дороги; дивергенция и ротор -- divergence_curl.DivCurl; дырки --
flow_holes.HoleDetector.

Выход -- каждый вид в своей папке, имя файла = имя видео:
    combined/      все 4 части вместе
    video_arrows/  видео + стрелки + части дороги + дырки
    divergence/    дивергенция в частях дороги
    curl/          ротор в частях дороги
    graphs/        графики
    stats/         CSV по кадрам
    field_stats/   CSV: средние div и ротор в дырке, вне дырки и по частям дороги
    holes/         CSV дырок: кадр, номер, часть, сколько нет движения, полигон
    snapshots/     кадр combined в момент первого "ДТП?" (или первой дырки)

Пример:
    python flow_polygons.py --video ../traffic_flow_dataset/5_avariya/view4.mp4 --out_dir out
"""

import argparse
import csv
from dataclasses import replace
import glob
import json
import math
import os
import time

import cv2
import numpy as np

from divergence_curl import DivCurl, default_cell
from flow_canvas import Text, field_canvas, fmt, line_plot, num, video_panel
from flow_filters import FlowCleaner, SceneGuard
from flow_profiles import add_profile_arguments, apply_profile
from hole_sensitivity import add_hole_arguments, hole_parameters, sensitivity_parameters
from bg_model import BackgroundModel
from spatial_support import SpatialSupport
from flow_trace import TraceWriter
from flow_holes import HoleDetector, pool_mean
from foreground_objects import ForegroundObjects, FlowRegionConfirmation, stable_output_regions
from foreground_objects import mask_of, contours, FO_DIAGNOSTIC_FIELDS
from auto_road import scene_plans
from flow_stats import SpeedMeter
from road_parts import RoadParts, part_color

OUTPUTS = ("combined", "video_arrows", "divergence", "curl", "graphs")
BG_COLOR = (150, 150, 150)       # дырка, совпавшая с фоном (пустой асфальт) -- серый
HOLE_COLOR = (0, 140, 255)       # дырка -- оранжевый
INC_COLOR = (0, 0, 230)          # "ДТП?" -- красный
STATIONARY_COLOR = HOLE_COLOR   # неподвижный передний план, без утверждения о ДТП
NAN = float("nan")


def incident_boxes_xyxy_norm(holes, resized_size):
    """Active masks in processing pixels -> the uncropped source image domain.

    Resizing can round each axis differently and processing trims an odd final
    row/column. Divide by the actual resize dimensions, before that trim.
    """
    width, height = resized_size
    boxes = []
    for hole in holes:
        if not hole.incident or hole.bg_match:
            continue
        mask = getattr(hole, 'mask', None)
        if mask is not None:
            ys, xs = np.nonzero(mask)
            if not len(xs):
                continue
            bounds = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        else:
            polygons = [np.asarray(poly).reshape(-1, 2) for poly in hole.polygons if len(poly)]
            if not polygons:
                continue
            points = np.concatenate(polygons)
            bounds = [points[:, 0].min(), points[:, 1].min(),
                      points[:, 0].max() + 1, points[:, 1].max() + 1]
        box = np.clip(np.asarray(bounds, dtype=float) / [width, height, width, height], 0., 1.).tolist()
        if box[0] < box[2] and box[1] < box[3]:
            boxes.append(box)
    return boxes


def validate_background_camera_mode(args):
    mode = getattr(args, 'bg_camera_mode', 'fixed')
    if mode not in ('fixed', 'registered', 'refined', 'reference'):
        raise ValueError('Unknown --bg_camera_mode: ' + str(mode))
    if mode in ('registered', 'refined', 'reference'):
        if getattr(args, 'velocity_source', 'farneback') != 'farneback':
            raise ValueError('--bg_camera_mode ' + mode + ' requires --velocity_source farneback')
        if not bool(args.egomotion):
            raise ValueError('--bg_camera_mode ' + mode + ' requires --egomotion 1')
    if mode in ('refined', 'reference') and not bool(getattr(args, 'bg', 1)):
        raise ValueError('--bg_camera_mode ' + mode + ' requires --bg 1')
    return mode


def make_background(args, fps, road, labels=None):
    mode = validate_background_camera_mode(args)
    if not args.bg:
        return None
    background_class = BackgroundModel
    if mode == 'registered':
        from registered_background import RegisteredBackground
        background_class = RegisteredBackground
    if mode == 'reference':
        if labels is None:
            raise ValueError('--bg_camera_mode reference requires the current road labels')
        from reference_background import ReferenceRegisteredBackground
        return ReferenceRegisteredBackground(fps, road, labels=labels,
                                             delay_s=getattr(args, 'bg_delay_s', 12.))
    if mode == 'refined':
        if labels is None:
            raise ValueError('--bg_camera_mode refined requires the current road labels')
        from refined_background import RefinedBackground
        return RefinedBackground(fps, road, parts=labels,
                                 delay_s=getattr(args, 'bg_delay_s', 12.))
    return background_class(fps, road, delay_s=getattr(args, 'bg_delay_s', 12.))


def close_background(background):
    close = getattr(background, 'close', None)
    if close is not None:
        close()


def validate_stop_confirmation(args):
    mode = getattr(args, 'stop_confirmation', 'legacy')
    if mode not in ('legacy', 'fresh'):
        raise ValueError('Unknown --stop_confirmation: ' + str(mode))
    if mode == 'fresh':
        if getattr(args, 'velocity_source', 'farneback') != 'farneback':
            raise ValueError('--stop_confirmation fresh requires --velocity_source farneback')
        if not bool(getattr(args, 'bg', 1)):
            raise ValueError('--stop_confirmation fresh requires --bg 1')
    return mode


def make_confirmation(args, occupancy):
    if validate_stop_confirmation(args) == 'fresh':
        from stationary_confirmation import CurrentStationaryConfirmationV2
        return CurrentStationaryConfirmationV2(args.incident_s, fps=occupancy.fps,
                                               candidate_s=occupancy.confirm_s)
    return FlowRegionConfirmation(args.incident_s)


def observe_confirmation(confirmation, occupancy, *, known, labels, t,
                         previous_t, frame_index, valid, cut):
    if not hasattr(confirmation, 'observe_stop_evidence'):
        return
    dt = 1 / occupancy.fps if previous_t is None else min(max(t-previous_t, 0.), 3/occupancy.fps)
    observed_known = (labels >= 0) if known is None else np.asarray(known, bool) & (labels >= 0)
    confirmation.observe_stop_evidence(quiet=occupancy.gap == 0, known=observed_known,
        moving=occupancy.motion_hold > 0, t=t, dt=dt, frame_index=frame_index, valid=valid, cut=cut)


def prediction_row(video_id, frame, fps, holes, resized_size):
    return dict(video_id=video_id, frame=int(frame), time_s=frame / fps,
                incident=bool(any(h.incident and not h.bg_match for h in holes)),
                boxes_xyxy_norm=incident_boxes_xyxy_norm(holes, resized_size))


def restrict_sparse_derivatives(dc, support):
    """Do not report a derivative that depends on missing velocity cells.

    DivCurl uses a sigma=1 float Gaussian (nine-cell footprint) and a one-cell
    central difference. Their complete eleven-cell neighborhood must be known.
    Sparse detections often cannot identify a road-wide div/curl value.
    """
    if dc.div is None:
        return None
    known = pool_mean(np.asarray(support, np.float32), dc.cell) >= .5
    known = cv2.erode(known.astype(np.uint8), np.ones((11, 11), np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    dc.derivative_support = known
    dc.active &= known
    dc.cover = np.where(known, dc.cover, 0.)
    if dc.active.any():
        div, rot = dc.div[dc.active], np.abs(dc.rot[dc.active])
        values = (div.mean(), div.min(), div.max(), rot.mean(), rot.max())
        dc.stats = {name: float(value) for name, value in zip(dc.STAT_KEYS, values)}
    else:
        dc.stats = dict.fromkeys(dc.STAT_KEYS, NAN)
        dc.scale_div = dc.scale_rot = dc.scale_arrow = 0.
    dc.stats['active_cells'] = int(dc.active.sum())
    return np.where(known, dc.div, np.nan) if known.any() else None


def field_diagnostic_values(dc):
    """Numerical estimates and raw observations are explicitly separate."""
    estimate = getattr(dc, 'last_estimate', None)
    if estimate is None:
        return ['occupancy_weighted_motion_q', 'legacy_grid_gradient', '', '', '', '']
    diagnostics = estimate.diagnostics
    return [dc.field_quantity, dc.field_estimator, int(dc.active.sum()),
            diagnostics['manual_part_grid_cells'], estimate.age_s,
            diagnostics.get('usable_distinct_tracks', 0)]


def draw_track_velocity_arrows(image, velocity_frame):
    """Show observed object vectors even when a spatial derivative is unknown."""
    velocities = velocity_frame.clean.velocity_px_s
    height, width = image.shape[:2]
    for vehicle in velocity_frame.vehicles:
        mask = getattr(vehicle, 'mask', None)
        if mask is None:
            mask = np.zeros((height, width), bool)
            x1, y1, x2, y2 = np.asarray(vehicle.box, dtype=int)
            x1, x2 = np.clip([x1, x2], 0, width)
            y1, y2 = np.clip([y1, y2], 0, height)
            mask[y1:y2, x1:x2] = True
        selected = np.asarray(mask, bool) & velocity_frame.support
        if not selected.any():
            continue
        values = velocities[selected]
        values = values[np.isfinite(values).all(axis=1)]
        if not len(values):
            continue
        vector = np.median(values, axis=0) * .35
        length = float(np.linalg.norm(vector))
        if length > .1 * width:
            vector *= .1 * width / length
        ys, xs = np.nonzero(selected)
        start = np.round([xs.mean(), ys.mean()]).astype(int)
        if length < 1.:
            cv2.circle(image, tuple(start), 2, (255, 200, 0), -1)
        else:
            end = np.round(start + vector).astype(int)
            cv2.arrowedLine(image, tuple(start), tuple(end), (0, 0, 0), 3, cv2.LINE_AA, tipLength=.3)
            cv2.arrowedLine(image, tuple(start), tuple(end), (0, 255, 0), 1, cv2.LINE_AA, tipLength=.3)


def supported_regions(holes, support):
    output = []
    for hole in holes:
        mask = mask_of(hole, support.shape) & support
        polygons = contours(mask)
        if mask.any() and polygons:
            output.append(replace(hole, mask=mask, polygons=polygons, area_px=int(mask.sum())))
    return output


class PartSpeed:
    """Скорость потока по каждой части дороги: медиана |v| по движущимся точкам
    части, px/с исходного видео, затем медиана за последнюю секунду."""

    def __init__(self, fps, scale, labels, n_parts, window_s=1.0, min_px=30):
        self.fps, self.scale = float(fps), float(scale)
        self.masks = [labels == p for p in range(n_parts)]
        self.window = max(1, round(fps * window_s))
        self.min_px = min_px
        self.win = [[] for _ in range(n_parts)]
        self.hist = [[] for _ in range(n_parts)]
        self.v = [NAN] * n_parts

    def update(self, c, valid=True, part_speeds_px_s=None):
        for p, m in enumerate(self.masks):
            if valid:
                if part_speeds_px_s is None:
                    mv = c.moving & m
                    vf = float(np.median(c.mag_clean[mv])) * self.fps / self.scale if mv.sum() >= self.min_px else NAN
                else:
                    # Track statistics include measured stationary zero; missing
                    # objects remain unknown instead of an invented zero.
                    vf = float(part_speeds_px_s.get(p, NAN))
                self.win[p] = (self.win[p] + [vf])[-self.window:]
                vals = [x for x in self.win[p] if math.isfinite(x)]
                self.v[p] = (float(np.median(vals)) if vals else 0.0) if part_speeds_px_s is None else (
                    float(np.median(vals)) if math.isfinite(vf) and vals else NAN)
            else:
                self.v[p] = NAN
            self.hist[p].append(self.v[p])


def part_field_stats(dc: DivCurl, cell_part, n_parts):
    """Средняя дивергенция и средний |ротор| по активным клеткам каждой части, 1/с."""
    out = []
    for p in range(n_parts):
        if dc.active is None:
            out.append((NAN, NAN))
            continue
        sel = dc.active & (cell_part == p)
        out.append((float(dc.div[sel].mean()), float(np.abs(dc.rot[sel]).mean())) if sel.any() else (NAN, NAN))
    return out


def mean_stats(div, rot, sel):
    """Средние div, ротор, |ротор| по клеткам sel и их число (NAN, если клеток нет)."""
    if not sel.any():
        return [NAN, NAN, NAN, 0]
    r = rot[sel]
    return [float(div[sel].mean()), float(r.mean()), float(np.abs(r).mean()), int(sel.sum())]


def region_field_stats(dc: DivCurl, dc_part, n_parts, hole_g):
    """div и ротор отдельно: в дырке, по остальному потоку дороги, и то же по каждой части.
    Вне дырок -- активные клетки поля (там недавно было движение); в дырке движения нет по
    определению, поэтому берутся все её клетки; hole_g -- маска дырок на сетке поля."""
    if dc.active is None:
        return [NAN, NAN, NAN, 0] * (2 + 2 * n_parts)
    if getattr(dc, 'derivative_support', None) is not None:
        dc_part = np.where(dc.derivative_support, dc_part, -1)
    act = dc.active & (dc_part >= 0)
    out = mean_stats(dc.div, dc.rot, (dc_part >= 0) & hole_g) + mean_stats(dc.div, dc.rot, act & ~hole_g)
    for p in range(n_parts):
        out += (mean_stats(dc.div, dc.rot, act & (dc_part == p) & ~hole_g)
                + mean_stats(dc.div, dc.rot, (dc_part == p) & hole_g))
    return out


def main_hole(holes):
    """Дырка, о которой пишем на графике: самая давняя (дольше всех нет движения)."""
    return max(holes, key=lambda h: h.idle_s) if holes else None


def hole_label(h):
    if h.kind == "stationary":
        return f"стоящий объект {h.idle_s:.0f} с", f"stationary {h.idle_s:.0f}s"
    if h.bg_match:
        return "как фон: пустой асфальт, тревоги нет", "matches background"
    if h.bg_valid is False:
        return "фон ещё не накоплен: кандидат", "background not ready: candidate"
    if h.incident:
        return f"ДТП? нет движения {h.idle_s:.0f} с", f"ACCIDENT? {h.idle_s:.0f}s"
    v = f"{h.v_in:.1f}" if math.isfinite(h.v_in) else "-"
    return f"дырка: нет движения {h.idle_s:.0f} с, v = {v} px/с", f"hole {h.idle_s:.0f}s v={v}"


def draw_holes(img, holes, txt, k=1.0, labels=True, fill=True):
    """Слабая однократная заливка и тонкие внешние контуры точных масок.

    Пересечения не затемняются повторно; фоновые просветы не закрашиваются.
    Объединение здесь влияет только на рисунок, исходные маски и статистику
    не меняет. k -- масштаб полигонов без пиксельной маски (холсты div/rot).
    """
    groups = {}
    for h in holes:
        color = STATIONARY_COLOR if h.kind == "stationary" else BG_COLOR if h.bg_match else INC_COLOR if h.incident else HOLE_COLOR
        priority = 0 if h.bg_match else 2 if h.incident else 1
        mask = np.zeros(img.shape[:2], np.uint8)
        if h.mask is not None:
            mask = cv2.resize(h.mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        elif h.polygons:
            cv2.fillPoly(mask, [np.round(p * k).astype(np.int32) for p in h.polygons], 1)
        key = (priority, color)
        if key not in groups:
            groups[key] = mask > 0
        else:
            groups[key] |= mask > 0

    # При пересечении красная тревога имеет приоритет над кандидатом и фоном.
    # Для каждого пикселя выбирается один цвет, после чего альфа применяется раз.
    chosen = np.zeros(img.shape[:2], np.int8)
    colors = {}
    for index, (key, mask) in enumerate(sorted(groups.items()), 1):
        chosen[mask] = index
        colors[index] = key[1]
    if fill and colors:
        over = img.copy()
        for index, color in colors.items():
            over[chosen == index] = color
        cv2.addWeighted(over, 0.12, img, 0.88, 0, dst=img)
    for index, color in colors.items():
        contours, _ = cv2.findContours((chosen == index).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [cv2.approxPolyDP(c, max(.6, 1.5 * img.shape[1] / 640), True) for c in contours]
        cv2.drawContours(img, contours, -1, color, 1, cv2.LINE_AA)

    if not labels:
        return
    for h in holes:
        color = STATIONARY_COLOR if h.kind == "stationary" else BG_COLOR if h.bg_match else INC_COLOR if h.incident else HOLE_COLOR
        polys = [np.round(p * k).astype(np.int32) for p in h.polygons]
        if polys:
            x, y, w, hh = cv2.boundingRect(np.vstack(polys))
            text, alt = hole_label(h)
            size = 14 if h.incident else 12
            tw = txt.draw(np.zeros((1, 1, 3), np.uint8), text, 0, 0, size=size)
            tx = int(min(max(2, x), img.shape[1] - tw - 4))
            ty = y - size - 8 if y - size - 8 > 2 else y + hh + 4
            cv2.rectangle(img, (tx - 3, ty - 2), (tx + tw + 3, ty + size + 5), (255, 255, 255), -1)
            txt.draw(img, text, tx, ty, size=size, color=color, alt=alt)


def legend_box(img, lines, txt, x=6, y=None, size=11):
    """Небольшая легенда на белой подложке в левом нижнем углу."""
    y = img.shape[0] - 6 - (size + 6) * len(lines) if y is None else y
    for text, color in lines:
        w = txt.draw(np.zeros((1, 1, 3), np.uint8), text, 0, 0, size=size)
        cv2.rectangle(img, (x - 3, y - 2), (x + w + 3, y + size + 4), (255, 255, 255), -1)
        txt.draw(img, text, x, y, size=size, color=color)
        y += size + 6


def make_overlay(rp: RoadParts, outside: np.ndarray, holes, W, txt):
    """Для холстов div/rot: вне частей дороги -- бледно (анализа там нет),
    части -- пунктиром, дырки -- контуром."""
    def ov(plot):
        ph, pw = plot.shape[:2]
        o = cv2.resize(outside.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST) > 0
        plot[o] = (0.45 * plot[o] + 0.55 * 238).astype(np.uint8)
        rp.draw(plot, txt, thickness=1, labels=True, size=11)
        draw_holes(plot, holes, txt, k=pw / W, labels=False, fill=False)
        legend_box(plot, [("пунктир — область анализа (части дороги)", (60, 60, 60))]
                   + ([("контур — дырка в поле", HOLE_COLOR)] if holes else []), txt)
    return ov


FS_REST = (90, 90, 90)           # остальной поток -- серый


def field_series(fh, n_parts, k):
    """Ряды для графика: k = 0 div, 1 rot. В дырке, по остальному потоку и по частям дороги."""
    ser = [([v[0 * 4 + k] for v in fh], INC_COLOR, "дырка"),
           ([v[1 * 4 + k] for v in fh], FS_REST, "остальное")]
    ser += [([v[(2 + 2 * p) * 4 + k] for v in fh], part_color(p), f"часть {p + 1}") for p in range(n_parts)]
    return ser


def graphs_canvas(P_W, P_H, sm: SpeedMeter, ps: PartSpeed, fh, n_parts, holes, txt, field_quantity=None):
    img = np.full((P_H, P_W, 3), 255, np.uint8)
    left, right = 52, P_W - 12
    free = P_H - 128
    h1, h2 = int(free * 0.36), int(free * 0.28)
    r1 = (left, 26, right, 26 + h1)
    ys = r1[3] + 14
    r2 = (left, ys + 34, right, ys + 34 + h2)
    r3 = (left, r2[3] + 26, right, P_H - 26)
    series = [(ps.hist[p], part_color(p), f"V{p + 1}") for p in range(len(ps.hist))]
    line_plot(img, r1, sm.t, series, "Скорость по частям дороги V, px/с", "Speed by road part, px/s",
              txt, xlabels=False)
    # строка состояния: дырки
    x = left
    inc = any(h.incident for h in holes)
    if holes:
        mh = main_hole(holes)
        color = INC_COLOR if inc else HOLE_COLOR
        x += txt.draw(img, f"дырок в поле: {len(holes)}", x, ys - 7, size=12, color=color, alt="holes:") + 14
        txt.draw(img, f"нет движения {mh.idle_s:.0f} с", x, ys - 7, size=12, color=color, alt=f"{mh.idle_s:.0f}s")
    else:
        txt.draw(img, "дырок в поле нет", x, ys - 7, size=12, color=(90, 90, 90), alt="no holes")
    if inc:
        txt.draw(img, "ДТП?", right, ys - 9, size=15, color=INC_COLOR, alt="ACCIDENT?", anchor="rt")
    # r2 и r3: средние div и ротор -- в дырке, по остальному потоку и по каждой части дороги
    div_title = ("div(v), оценка YOLO: дырка, поток, части, 1/с" if field_quantity == 'conditional_velocity_v'
                 else "Дивергенция: в дырке, в остальном потоке, по частям, 1/с")
    rot_title = ("rot(v), оценка YOLO: дырка, поток, части, 1/с" if field_quantity == 'conditional_velocity_v'
                 else "Ротор: в дырке, в остальном потоке, по частям, 1/с")
    line_plot(img, r2, sm.t, field_series(fh, n_parts, 0),
              div_title, "div: hole, rest of flow, parts, 1/s",
              txt, xlabels=False, y_sym=True)
    line_plot(img, r3, sm.t, field_series(fh, n_parts, 1),
              rot_title, "rot: hole, rest of flow, parts, 1/s",
              txt, y_sym=True)
    return img


def process(video, out_root, rel, args, txt):
    apply_profile(args)
    bg_camera_mode = validate_background_camera_mode(args)
    stop_confirmation = validate_stop_confirmation(args)
    stem = os.path.splitext(os.path.basename(video))[0]
    explicit_road = getattr(args, 'road_annotation', None)
    ppath = explicit_road or RoadParts.path_for(video, args.parts_dir)
    automatic = args.road_mode == "auto"
    if explicit_road and automatic:
        raise ValueError('--road_annotation requires --road_mode manual')
    plans = scene_plans(video, args.road_seconds, args.max_width, args.seconds) if automatic else []
    if not automatic and not os.path.exists(ppath):
        if explicit_road or getattr(args, 'predictions_jsonl', None):
            raise FileNotFoundError(ppath)
        print(f"пропуск (нет разметки {ppath}): {video}")
        return
    road_document = None
    if explicit_road:
        from accident_annotations import load_json, validate_geometry
        road_document = validate_geometry(load_json(ppath), kind='roads')
        rp = RoadParts(road_document['parts'], road_document['video'], road_document['frame_size'])
    else:
        rp = plans[0][1] if automatic else RoadParts.load(ppath)
    if not automatic and len(rp) < 1:
        print(f"пропуск (в разметке нет частей): {video}")
        return
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        if getattr(args, 'predictions_jsonl', None):
            raise ValueError('Source video has no decodable frame: ' + str(video))
        print(f"пропуск (не читается): {video}")
        return
    source_size = (frame.shape[1], frame.shape[0])
    if road_document is not None and list(source_size) != road_document['frame_size']:
        cap.release()
        raise ValueError('Road annotation frame_size differs from source video')
    scale = min(1.0, args.max_width / frame.shape[1]) if args.max_width > 0 else 1.0

    def prep(f):
        return cv2.resize(f, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1.0 else f

    # Keep the full-resolution input only for optional YOLO inference.
    first_original = frame if getattr(args, 'velocity_source', 'farneback') == 'yolo_tracks' else None
    frame = prep(frame)
    resized_size = (frame.shape[1], frame.shape[0])
    H, W = frame.shape[:2]
    H -= H % 2
    W -= W % 2
    frame = frame[:H, :W]
    prev_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    settings_dir = os.path.join(out_root, 'run_settings', rel)
    os.makedirs(settings_dir, exist_ok=True)
    settings_path = os.path.join(settings_dir, stem + '.json')
    run_metadata = dict(video=os.path.abspath(video), profile=args.profile,
                       road_seconds=args.road_seconds, bg_delay_s=args.bg_delay_s,
                       incident_s=args.incident_s, road_mode=args.road_mode,
                       bg_camera_mode=bg_camera_mode,
                       stop_confirmation=stop_confirmation,
                       stop_clock_semantics=('fresh consecutive known quiet nonmoving source observations; independent of component lifetime; final visible masks revalidated'
                           if stop_confirmation == 'fresh' else 'legacy component lifetime and ForegroundObjects pixel age with gap grace'),
                       bg_camera_invalid_policy=('reset_reference_and_stationary_evidence'
                           if bg_camera_mode in ('registered', 'refined', 'reference') else 'unchanged'),
                       road_annotation=os.path.abspath(ppath) if not automatic else None,
                       velocity_source=getattr(args, 'velocity_source', 'farneback'),
                       yolo_field_mode=(getattr(args, 'yolo_field_mode', 'local_affine')
                           if getattr(args, 'velocity_source', 'farneback') == 'yolo_tracks' else None),
                       source_size=list(source_size), resized_size=list(resized_size), fps=fps,
                       **sensitivity_parameters(args))
    if bg_camera_mode == 'reference':
        from reference_background import ReferenceRegisteredBackground
        run_metadata['bg_camera_reference'] = ReferenceRegisteredBackground.reference_camera_metadata()
    if bg_camera_mode == 'refined':
        from refined_background import refinement_policy_metadata
        run_metadata['bg_camera_refinement'] = refinement_policy_metadata()
    with open(settings_path, 'w') as stream:
        json.dump(run_metadata, stream, ensure_ascii=False, indent=2)

    labels = rp.label_map(W, H)
    road = labels >= 0
    road_f = road.astype(np.float32)
    n_parts = max(1, max(len(p[1]) for p in plans)) if automatic else len(rp)
    scene_id = 0
    if automatic:
        calibration_dir = os.path.join(out_root, "auto_road", rel, stem)
        os.makedirs(calibration_dir, exist_ok=True)
        for i, (start, parts, metadata) in enumerate(plans):
            parts.save(os.path.join(calibration_dir, f"scene_{i:03d}.json"))
        with open(os.path.join(calibration_dir, "calibration.json"), "w") as stream:
            json.dump([dict(metadata, scene_id=i, start_frame=start, parts=len(parts))
                       for i, (start, parts, metadata) in enumerate(plans)], stream, ensure_ascii=False, indent=2)
        preview = frame.copy()
        rp.draw(preview, txt, fill_alpha=.15)
        cv2.imwrite(os.path.join(calibration_dir, "preview.png"), preview)

    velocity_source = getattr(args, 'velocity_source', 'farneback')
    yolo_field_mode = getattr(args, 'yolo_field_mode', 'local_affine')
    yolo_source = None
    velocity_track_fields = None
    if velocity_source == 'yolo_tracks':
        # The default optical-flow branch never imports a neural dependency.
        from yolo_velocity_source import YoloVelocitySource, VELOCITY_TRACK_FIELDS
        yolo_scale = (resized_size[0] / source_size[0], resized_size[1] / source_size[1])
        yolo_source = YoloVelocitySource(fps, yolo_scale, custom_model=args.yolo_model,
            seg_model=args.yolo_seg_model or None, hz=args.yolo_hz, imgsz=args.yolo_imgsz)
        velocity_track_fields = VELOCITY_TRACK_FIELDS
        velocity_settings_dir = os.path.join(out_root, 'velocity_settings', rel)
        os.makedirs(velocity_settings_dir, exist_ok=True)
        metadata = yolo_source.metadata() if hasattr(yolo_source, 'metadata') else {}
        metadata.update(stop_clock_policy='missing support pauses idle; supported zero is a measured stop',
                        yolo_field_mode=yolo_field_mode)
    cleaner = FlowCleaner(egomotion=bool(args.egomotion), road_mask=False) if yolo_source is None else None

    def make_divcurl(current_labels):
        cell = default_cell(W, args.cell)
        if yolo_source is None or yolo_field_mode == 'legacy_sparse':
            return DivCurl(cell=cell, memory=args.memory, fps=fps)
        from tracked_velocity_field import TrackedVelocityField
        from tracked_field_bridge import ReconstructedDivCurl
        estimator = TrackedVelocityField(current_labels, cell=cell,
            source_scale_xy=yolo_scale, max_age_s=min(.4, 1.6 / args.yolo_hz))
        return ReconstructedDivCurl(estimator, cell=cell, memory=args.memory, fps=fps)

    dc = make_divcurl(labels)
    if yolo_source is not None:
        if hasattr(dc, 'update_observations'):
            metadata['field_reconstruction'] = dc.metadata()
            metadata['spatial_derivative_policy'] = 'analytic source-coordinate Jacobian of a geometry-bounded conditional velocity estimate'
        else:
            metadata['spatial_derivative_policy'] = 'legacy complete eleven-cell known neighborhood; otherwise unavailable'
        with open(os.path.join(velocity_settings_dir, stem + '.json'), 'w', encoding='utf-8') as stream:
            json.dump(metadata, stream, ensure_ascii=False, indent=2, allow_nan=False)
    frac = np.stack([pool_mean((labels == p).astype(np.float32), dc.cell) for p in range(n_parts)])
    dc_part = np.where(frac.max(axis=0) >= 0.5, frac.argmax(axis=0), -1)
    if hasattr(dc, 'estimator'):
        dc_part = dc.estimator.grid_part.copy()
    sm = SpeedMeter(fps, scale=scale, strict_road=True)
    ps = PartSpeed(fps, scale, labels, n_parts)
    guard = SceneGuard(fps)
    _, first_valid = guard.update(prev_gray)
    hd = HoleDetector(fps, labels, scale, incident_s=args.incident_s, fill_px=0,
                      soft_grow=False, grow_px=24, **hole_parameters(args))
    bgm = make_background(args, fps, road, labels)
    occupancy = ForegroundObjects((H, W), fps, refine_young_grace=(yolo_source is None))
    spatial = SpatialSupport((H, W))
    confirmation=make_confirmation(args, occupancy)
    trace = TraceWriter(os.path.join(out_root, 'trace_cache', rel, stem), video, fps, (H, W),
                        n_parts, plans or [(0, rp, {})], scale) if getattr(args, 'trace_cache', False) else None
    k_frz = np.ones((hd.cell + 1, hd.cell + 1), np.uint8)
    hdiv, hrot, h_in, h_ring = [], [], [], []
    fh = []                                      # по кадрам: средние div/rot по областям (field_stats)
    n_cuts = 0
    invalid_bg_reanchor_frames = []
    t_first_inc = t_first_hole = NAN
    snap_done = None

    writers = {}
    for name in OUTPUTS:
        if name not in args.outputs_set:
            continue
        d = os.path.join(out_root, name, rel)
        os.makedirs(d, exist_ok=True)
        size = (2 * W, 2 * H) if name == "combined" else (W, H)
        w = cv2.VideoWriter(os.path.join(d, f"{stem}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not w.isOpened():
            raise ValueError(f"Failed writer: {d}/{stem}.mp4")
        writers[name] = w
    d = os.path.join(out_root, "stats", rel)
    os.makedirs(d, exist_ok=True)
    f_csv = open(os.path.join(d, f"{stem}.csv"), "w", newline="")
    table = csv.writer(f_csv)
    table.writerow(["frame", "time_s", "valid", "cut", "speed_px_s"]
                   + [f"speed_part{p + 1}_px_s" for p in range(n_parts)]
                   + ["moving_area", "div_mean_per_s", "rot_mean_abs_per_s"]
                   + sum([[f"div_part{p + 1}_per_s", f"rot_abs_part{p + 1}_per_s"] for p in range(n_parts)], [])
                       + ["holes", "hole_area_frac", "hole_idle_max_s", "hole_v_in_px_s", "hole_v_ring_px_s", "incident",
                          "scene_id", "road_area_px", "road_mode",'bg_recovered_scene_px',
                          'velocity_source', 'velocity_observed', 'velocity_support_fraction',
                          'object_speed_mean_px_s', 'object_speed_median_px_s',
                          'field_quantity', 'field_estimator', 'field_estimated_cells',
                          'field_eligible_cells', 'field_age_s', 'field_track_count'])
    d = os.path.join(out_root, "holes", rel)
    os.makedirs(d, exist_ok=True)
    f_holes = open(os.path.join(d, f"{stem}.csv"), "w", newline="")
    th = csv.writer(f_holes)
    th.writerow(["frame", "time_s", "hole_id", "part", "idle_s", "age_s", "area_px", "v_in_px_s",
                 "v_ring_px_s", "ring_ratio", "incident", "bg_diff", "bg_match", "bg_valid", "bg_coverage", "polygon_xy_source_px",
                 "kind", "bg_removed_frac", "polygon_rings_source_px", "scene_id", "bg_inferred_frac",
                 'observed_s','confirmation_s'])

    d = os.path.join(out_root, "field_stats", rel)
    os.makedirs(d, exist_ok=True)
    f_fs = open(os.path.join(d, f"{stem}.csv"), "w", newline="")
    tf = csv.writer(f_fs)
    scopes = ["hole", "rest"] + sum([[f"part{p + 1}", f"part{p + 1}_hole"] for p in range(n_parts)], [])
    tf.writerow(["frame", "time_s", "valid", "holes"]
                + sum([[f"{sc}_div_per_s", f"{sc}_rot_per_s", f"{sc}_rot_abs_per_s", f"{sc}_cells"] for sc in scopes], [])
                + ['field_quantity', 'field_estimator', 'field_estimated_cells',
                   'field_eligible_cells', 'field_age_s', 'field_track_count'])
    fs_sum = {}                                  # сводка по кадрам, где есть дырка
    n_bg_cut = 0
    gate_stream = gate_table = None
    stage_stream = stage_table = None
    stage_fields = ('frame', 'time_s', 'valid', 'cut', 'processed', 'bg_enabled',
        'raw_hd_holes', 'fo_called', *FO_DIAGNOSTIC_FIELDS,
        'frc_output_regions', 'frc_red_regions', 'stable_output_regions', 'stable_output_red_regions',
        'spatial_final_regions', 'spatial_final_red_regions', 'published_regions', 'published_red_regions')
    gate_names = ('passes1_cells', 'passes2_cells', 'passes3_cells', 'moving_cells',
                  'lane_cells', 'candidate_cells', 'seed_cells', 'core_cells',
                  'holes_out', 'max_passes')
    if getattr(args, 'gate_diagnostics', False):
        gate_dir = os.path.join(out_root, 'gate_stats', rel)
        os.makedirs(gate_dir, exist_ok=True)
        gate_stream = open(os.path.join(gate_dir, stem + '.csv'), 'w', newline='')
        gate_table = csv.writer(gate_stream)
        gate_table.writerow(('frame', 'time_s', 'valid', 'repeated_frame', *gate_names))
        stage_dir = os.path.join(out_root, 'foreground_gate_stats', rel)
        os.makedirs(stage_dir, exist_ok=True)
        stage_stream = open(os.path.join(stage_dir, stem + '.csv'), 'w', newline='')
        stage_table = csv.DictWriter(stage_stream, fieldnames=stage_fields)
        stage_table.writeheader()
        initial_stage = dict.fromkeys(stage_fields, 0)
        initial_stage.update(frame=0, time_s=0., valid=int(first_valid), bg_enabled=int(bgm is not None))
        stage_table.writerow(initial_stage)

    limit = int(args.seconds * fps) if args.seconds > 0 else 0
    snapshot_frames = {round(float(x) * fps) for x in args.snapshot_times.split(",") if x.strip()}
    idx = 0
    road_px = max(int(road.sum()), 1)
    prediction_stream = None
    if getattr(args, 'predictions_jsonl', None):
        prediction_path = os.path.abspath(args.predictions_jsonl)
        os.makedirs(os.path.dirname(prediction_path), exist_ok=True)
        prediction_stream = open(prediction_path, 'w', encoding='utf-8')
    video_id = getattr(args, 'video_id', None) or stem

    def write_prediction(index, active_holes):
        if prediction_stream is not None:
            prediction_stream.write(json.dumps(prediction_row(video_id, index, fps, active_holes,
                resized_size), ensure_ascii=False, allow_nan=False) + '\n')

    velocity_track_stream = velocity_track_table = None
    if yolo_source is not None and getattr(args, 'yolo_tracks_csv', None):
        track_path = os.path.abspath(args.yolo_tracks_csv)
        os.makedirs(os.path.dirname(track_path), exist_ok=True)
        velocity_track_stream = open(track_path, 'w', newline='', encoding='utf-8')
        velocity_track_table = csv.DictWriter(velocity_track_stream, velocity_track_fields)
        velocity_track_table.writeheader()
    if yolo_source is not None:
        first_velocity = yolo_source.update(frame, 0., labels=labels, road_mask=road,
            inference_frame=first_original, valid=first_valid, frame_index=0)
        if velocity_track_table is not None:
            velocity_track_table.writerows(first_velocity.track_rows)
        if hasattr(dc, 'update_observations'):
            from tracked_field_bridge import observed_track_points
            first_points = observed_track_points(first_velocity.track_rows, yolo_scale, 0.) if first_velocity.observed else None
            dc.update_observations(0., first_points, valid=first_valid)
    write_prediction(0, [])
    if writers and getattr(args, 'include_frame_zero', 0):
        initial_video = (frame.copy() if hasattr(dc, 'update_observations') else video_panel(frame, dc, txt))
        rp.draw(initial_video, txt, thickness=1, size=11)
        initial_parts = dict(video_arrows=initial_video,
            graphs=graphs_canvas(W, H, sm, ps, fh, n_parts, [], txt, getattr(dc, 'field_quantity', None)),
            divergence=field_canvas(W, H, frame, dc, 'div', txt, edges=bool(args.edges),
                overlay=make_overlay(rp, ~road, [], W, txt)),
            curl=field_canvas(W, H, frame, dc, 'rot', txt, edges=bool(args.edges),
                overlay=make_overlay(rp, ~road, [], W, txt)))
        initial_parts['combined'] = np.vstack([np.hstack([initial_parts['video_arrows'], initial_parts['graphs']]),
            np.hstack([initial_parts['divergence'], initial_parts['curl']])])
        for name, writer in writers.items():
            writer.write(initial_parts[name])
    progress_at = time.monotonic()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        idx += 1
        if limit and idx > limit:
            break
        original_frame = frame
        frame = prep(frame)[:H, :W]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        t = idx / fps
        cut, valid = guard.update(gray)
        if cut:
            if yolo_source is None:
                cleaner = FlowCleaner(egomotion=bool(args.egomotion), road_mask=False)
            dc.reset()
            sm.reset()
            n_cuts += 1
            if automatic:
                scene_id = max(i for i, plan in enumerate(plans) if plan[0] <= idx)
                rp = plans[scene_id][1]
                labels = rp.label_map(W, H)
                road, road_f = labels >= 0, (labels >= 0).astype(np.float32)
                road_px = max(int(road.sum()), 1)
                frac = np.stack([pool_mean((labels == p).astype(np.float32), dc.cell) for p in range(n_parts)])
                dc_part = np.where(frac.max(axis=0) >= .5, frac.argmax(axis=0), -1)
                if hasattr(dc, 'update_observations'):
                    dc = make_divcurl(labels)
                    dc_part = dc.estimator.grid_part.copy()
                hd = HoleDetector(fps, labels, scale, incident_s=args.incident_s, fill_px=0,
                                  soft_grow=False, grow_px=24, **hole_parameters(args))
                close_background(bgm)
                bgm = make_background(args, fps, road, labels)
                occupancy.reset()
                ps.masks = [labels == p for p in range(n_parts)]
                ps.win = [[] for _ in range(n_parts)]
            else:
                scene_id += 1
        valid = valid and not cut
        velocity_frame = None
        if yolo_source is None:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            c = cleaner.update(flow, gray, prev_gray)
            if bgm is not None and bg_camera_mode in ('registered', 'refined', 'reference'):
                if valid:
                    # Advance before the first background read, including the
                    # keeper callback. M maps previous to current pixels.
                    camera = cleaner.camera
                    if bg_camera_mode == 'reference':
                        bgm.advance_camera(camera.matrix if camera is not None else None, gray, prev_gray)
                    else:
                        bgm.advance_camera(camera.matrix if camera is not None else None)
                elif not cut:
                    # prev_gray still advances over invalid frames. Holding A
                    # would lose that interval's camera motion. Start an empty
                    # reference at this image; old stationary/grid evidence
                    # must not acquire ages or masks in the new coordinates.
                    bgm.reset()
                    hd.reset()
                    dc.reset()
                    occupancy.reset()
                    confirmation.reset()
                    spatial.reset()
                    invalid_bg_reanchor_frames.append(idx)
        else:
            velocity_frame = yolo_source.update(frame, t, labels=labels, road_mask=road,
                inference_frame=original_frame, cut=cut, valid=valid, frame_index=idx)
            c = velocity_frame.clean
            if velocity_track_table is not None:
                velocity_track_table.writerows(velocity_frame.track_rows)
        c.road_w = road_f                       # анализ только внутри частей дороги
        divergence_evidence = None
        if hasattr(dc, 'update_observations'):
            points = (observed_track_points(velocity_frame.track_rows, yolo_scale, t)
                      if velocity_frame.observed else None)
            dc.update_observations(t, points, valid=valid)
            divergence_evidence = dc.div if dc.active.any() else None
        elif valid:
            dc.update(c)
            divergence_evidence = (restrict_sparse_derivatives(dc, velocity_frame.support)
                if velocity_frame is not None else dc.div)
        sm.update(c, t, valid=valid, object_speeds_px_s=(
            velocity_frame.object_speeds_px_s if velocity_frame is not None else None))
        ps.update(c, valid=valid, part_speeds_px_s=(
            velocity_frame.part_speeds_px_s if velocity_frame is not None else None))
        keep = None
        if bgm is not None and valid:
            def keep():
                return bgm.empty_cells(gray, hd.cell, hd.gh, hd.gw, args.bg_diff_frac, still_ref=~(c.moving > 0))
        repeated_frame = (getattr(args, 'repeat_handling', 'fresh') == 'fresh'
                          and np.array_equal(gray, prev_gray))
        if velocity_frame is not None:
            repeated_frame = repeated_frame or not velocity_frame.observed
        st = hd.update(c, t, valid=valid, cut=cut, div=divergence_evidence,
                       keep=keep, repeated_frame=repeated_frame)
        if gate_table is not None:
            counts = getattr(hd, 'gate_stats', {})
            gate_table.writerow((idx, f'{t:.3f}', int(valid), int(repeated_frame),
                                 *(counts.get(name, 0) for name in gate_names)))
        holes = list(st.holes)
        stage_counts = dict.fromkeys(stage_fields, 0) if stage_table is not None else None
        if stage_counts is not None:
            stage_counts.update(frame=idx, time_s=t, valid=int(valid), cut=int(cut),
                                processed=1, bg_enabled=int(bgm is not None), raw_hd_holes=len(holes))
        base_holes = holes
        if bgm is not None:
            if cut:
                bgm.reset()
                confirmation.reset()
                spatial.reset()
            frozen = np.isfinite(hd.hole_since)
            frozen = cv2.dilate(cv2.resize(frozen.astype(np.uint8), (hd.gw * hd.cell, hd.gh * hd.cell),
                                           interpolation=cv2.INTER_NEAREST), k_frz) > 0
            fz = np.zeros((H, W), bool)
            fz[: frozen.shape[0], : frozen.shape[1]] = frozen[:H, :W]
            if valid:
                bgm.update(gray, c.moving > 0, fz,frame=frame)
                occupancy.forget_background(bgm.newly_recovered)
                confirmation.forget_background(bgm.newly_recovered)
            foreground, known = bgm.foreground(gray, still_ref=~fz & ~(c.moving > 0))
            if velocity_frame is not None:
                # Image foreground outside a usable track velocity has no
                # observed stop evidence. Keep it unknown to confirmation.
                known = known & velocity_frame.support
                foreground = foreground & velocity_frame.support
                occupancy.forget_background(~velocity_frame.support)
                confirmation.forget_background(~velocity_frame.support)
            previous_occupancy_t = occupancy.last_t
            objects = occupancy.update(gray, bgm.bg, foreground, c.moving, labels, t,
                                       hd.cell, hd.gh, hd.gw, cut=cut, valid=valid, frame=frame, known=known)
            if stage_counts is not None:
                stage_counts.update(occupancy.diagnostic_counts)
                stage_counts['fo_called'] = 1
            observe_confirmation(confirmation, occupancy, known=known, labels=labels, t=t,
                previous_t=previous_occupancy_t, frame_index=idx, valid=valid, cut=cut)
            holes = confirmation.update(holes,objects,labels,hd.cell,t,foreground,known) if valid else []
            if stage_counts is not None:
                stage_counts.update(frc_output_regions=len(holes),
                                    frc_red_regions=sum(bool(h.incident) for h in holes))
            base_holes = stable_output_regions(holes, occupancy.confirm_s)
            if stage_counts is not None:
                stage_counts.update(stable_output_regions=len(base_holes),
                                    stable_output_red_regions=sum(bool(h.incident) for h in base_holes))
            holes = spatial.update(base_holes, gray, bgm.bg, t, frame=frame, known=known,
                                   foreground=foreground, pixel_age=occupancy.age, scene_id=scene_id) if valid else []
            if stage_counts is not None:
                stage_counts.update(spatial_final_regions=len(holes),
                                    spatial_final_red_regions=sum(bool(h.incident) for h in holes))
            if stop_confirmation == 'fresh':
                holes = confirmation.finalize_visible_regions(holes, known)
            for hole in holes:
                hole.v_in = float(c.mag_clean[hole.mask].mean()) * fps / scale
        if velocity_frame is not None:
            holes = supported_regions(holes, velocity_frame.support)
        real = [h for h in holes if not h.bg_match]          # кандидаты, не опровергнутые фоном
        holes_all, holes = holes, real
        mh = main_hole(holes)
        hdiv.append(dc.stats["div_mean"] if valid else NAN)
        hrot.append(dc.stats["rot_mean_abs"] if valid else NAN)
        h_in.append(mh.v_in if mh is not None else NAN)
        h_ring.append(mh.v_ring if mh is not None else NAN)
        if holes and math.isnan(t_first_hole):
            t_first_hole = t
        incident = any(h.incident for h in holes)
        if stage_counts is not None:
            stage_counts.update(published_regions=len(holes),
                                published_red_regions=sum(bool(h.incident) for h in holes))
            stage_table.writerow(stage_counts)
        write_prediction(idx, holes)
        if incident and math.isnan(t_first_inc):
            t_first_inc = t

        pstats = part_field_stats(dc, dc_part, n_parts)
        hole_g = np.zeros(dc.div.shape if dc.div is not None else (1, 1), bool)
        if holes and dc.div is not None:
            hm = np.zeros((H, W), np.uint8)
            for h in holes:
                if h.mask is not None:
                    hm[h.mask] = 1
                else:
                    cv2.fillPoly(hm, h.polygons, 1)
            hole_g = cv2.resize(hm.astype(np.float32), (hole_g.shape[1], hole_g.shape[0]),
                                interpolation=cv2.INTER_AREA) >= 0.15   # клетка поля (24 px) больше маленькой дырки
        fs = region_field_stats(dc, dc_part, n_parts, hole_g) if valid else [NAN, NAN, NAN, 0] * (2 + 2 * n_parts)
        fh.append(fs)
        tf.writerow([idx, f"{t:.3f}", int(valid), len(holes)]
                    + [f"{v:.6f}" if isinstance(v, float) else v for v in fs]
                    + field_diagnostic_values(dc))
        if holes and valid:
            for j, v in enumerate(fs):
                if isinstance(v, float) and math.isfinite(v):
                    a = fs_sum.setdefault(j, [0.0, 0])
                    a[0] += v
                    a[1] += 1
        table.writerow([idx, f"{t:.3f}", int(valid), int(cut), f"{sm.v:.3f}"]
                       + [f"{v:.3f}" for v in ps.v]
                       + [f"{sm.area:.5f}", f"{dc.stats['div_mean']:.6f}", f"{dc.stats['rot_mean_abs']:.6f}"]
                       + sum([[f"{a:.6f}", f"{b:.6f}"] for a, b in pstats], [])
                       + [len(holes), f"{sum(h.area_px for h in holes) / road_px:.5f}",
                          f"{max((h.idle_s for h in holes), default=0.0):.1f}",
                          f"{mh.v_in:.3f}" if mh is not None else "", f"{mh.v_ring:.3f}" if mh is not None else "",
                          int(incident), scene_id, int(road.sum()), args.road_mode,
                          int(bgm.recovered.sum()) if bgm is not None else 0,
                          velocity_source, int(velocity_frame.observed) if velocity_frame is not None else int(valid),
                          float(velocity_frame.support[road].mean()) if velocity_frame is not None and road.any() else (1. if road.any() else 0.),
                          velocity_frame.mean_speed_px_s if velocity_frame is not None else '',
                          velocity_frame.median_speed_px_s if velocity_frame is not None else '']
                       + field_diagnostic_values(dc))
        for h in holes_all:
            pts = ";".join(" ".join(f"{v / scale:.0f}" for v in xy) for poly in h.polygons for xy in poly)
            th.writerow([idx, f"{t:.3f}", h.id, h.part + 1, f"{h.idle_s:.1f}", f"{h.age_s:.1f}", h.area_px,
                         f"{h.v_in:.3f}", f"{h.v_ring:.3f}", f"{h.ring_ratio:.2f}", int(h.incident),
                         f"{h.bg_diff:.3f}", int(h.bg_match),
                         "" if h.bg_valid is None else int(h.bg_valid), f"{h.bg_coverage:.3f}", pts,
                         h.kind, f"{h.bg_removed_frac:.4f}",
                         json.dumps([np.round(p / scale).astype(int).tolist() for p in h.polygons], separators=(",", ":")), scene_id,
                         f"{h.bg_inferred_frac:.4f}",f'{h.observed_s:.3f}',f'{h.confirmation_s:.3f}'])

        if trace is not None:
            trace.add(idx, t, dc, base_holes, holes_all, c.mag_clean, known, foreground, occupancy.age,
                      bgm.bg, scene_id, sm, ps, fh,
                      dict(valid=valid, cut=cut, speed=sm.v, part_speeds=list(ps.v), moving_area=sm.area,
                           part_field=pstats, road_area_px=int(road.sum()), road_mode=args.road_mode,
                           bg_recovered_scene_px=int(bgm.recovered.sum())), gray=gray)
        prev_gray = gray
        if time.monotonic() - progress_at >= 30:
            for stream in (f_csv, f_holes, f_fs, gate_stream, stage_stream, prediction_stream, velocity_track_stream):
                if stream is None:
                    continue
                stream.flush()
            print(f"PROGRESS {stem}: frame={idx} time_s={t:.3f}", flush=True)
            progress_at = time.monotonic()
        event_snap = (snap_done is None and holes) or (snap_done == "hole" and incident)
        want_snap = event_snap or idx in snapshot_frames
        if want_snap and bgm is not None and getattr(args,'debug_masks',False):
            debug_dir=os.path.join(out_root,'diagnostics',rel,stem)
            os.makedirs(debug_dir,exist_ok=True)
            path=os.path.join(debug_dir,f'{idx:06d}')
            cv2.imwrite(path+'_background.jpg',np.clip(bgm.bg,0,255).astype(np.uint8))
            cv2.imwrite(path+'_known.png',known.astype(np.uint8)*255)
            np.savez_compressed(path+'.npz',frame=idx,time_s=t,gray=gray,background=bgm.bg,
                variance=bgm.var,count=bgm.cnt,foreground=foreground,known=known,pixel_age=occupancy.age,
                recovered=bgm.recovered,
                moving=c.moving,labels=labels,
                flow_cores=np.stack([h.core if h.core is not None else h.cells for h in st.holes]) if st.holes else np.empty((0,hd.gh,hd.gw),bool),
                hole_masks=np.stack([h.mask for h in holes_all]) if holes_all else np.empty((0,H,W),bool),
                hole_incident=np.array([h.incident for h in holes_all]),
                hole_ids=np.array([h.id for h in holes_all]),hole_idle=np.array([h.idle_s for h in holes_all]),
                hole_observed_s=np.array([h.observed_s for h in holes_all]),
                hole_anchors=np.stack([h.incident_anchor if h.incident_anchor is not None else np.zeros((H,W),bool) for h in holes_all]) if holes_all else np.empty((0,H,W),bool),
                hole_bg_diff=np.array([h.bg_diff for h in holes_all]),
                hole_bg_coverage=np.array([h.bg_coverage for h in holes_all]),
                **(dict(fresh_stop_age=confirmation.stop_age,
                        fresh_stop_quiet=confirmation.previous_quiet,
                        fresh_stop_frame=confirmation.last_frame,
                        fresh_stop_valid=confirmation.observation_valid)
                   if stop_confirmation == 'fresh' else {}))
        if not writers and not want_snap:
            continue
        # Spatially interpolated arrows belong to the explicitly labelled field
        # panels below; the source-image panel shows only actual track vectors.
        va = frame.copy() if hasattr(dc, 'update_observations') else video_panel(frame, dc, txt)
        if velocity_frame is not None:
            draw_track_velocity_arrows(va, velocity_frame)
        rp.draw(va, txt, thickness=1, size=11)
        draw_holes(va, holes_all, txt, labels=False)     # только полигоны, без надписей
        outside = ~road
        parts = {
            "video_arrows": va,
            "graphs": graphs_canvas(W, H, sm, ps, fh, n_parts, holes, txt, getattr(dc, 'field_quantity', None)),
            "divergence": field_canvas(W, H, frame, dc, "div", txt, edges=bool(args.edges),
                                       overlay=make_overlay(rp, outside, holes, W, txt)),
            "curl": field_canvas(W, H, frame, dc, "rot", txt, edges=bool(args.edges),
                                 overlay=make_overlay(rp, outside, holes, W, txt)),
        }
        out = np.vstack([np.hstack([parts["video_arrows"], parts["graphs"]]),
                         np.hstack([parts["divergence"], parts["curl"]])])
        cv2.line(out, (W, 0), (W, 2 * H), (180, 180, 180), 1)
        cv2.line(out, (0, H), (2 * W, H), (180, 180, 180), 1)
        parts["combined"] = out
        for name, w in writers.items():
            w.write(parts[name])
        if want_snap:
            d = os.path.join(out_root, "snapshots", rel)
            os.makedirs(d, exist_ok=True)
            if idx in snapshot_frames:
                cv2.imwrite(os.path.join(d, f"{stem}_кадр_{idx}_{t:.1f}с.png"), out)
            if event_snap:
                kind = "ДТП" if incident else "дырка"
                cv2.imwrite(os.path.join(d, f"{stem}_{kind}_{t:.0f}с.png"), out)
                snap_done = "inc" if incident else "hole"

    cap.release()
    close_background(bgm)
    if trace is not None:
        trace.close()
    for w in writers.values():
        w.release()
    f_csv.close()
    f_holes.close()
    f_fs.close()
    if gate_stream is not None:
        gate_stream.close()
    if stage_stream is not None:
        stage_stream.close()
    if prediction_stream is not None:
        prediction_stream.close()
    if velocity_track_stream is not None:
        velocity_track_stream.close()
    if bg_camera_mode in ('registered', 'refined', 'reference'):
        run_metadata.update(bg_camera_invalid_reanchors=len(invalid_bg_reanchor_frames),
                            bg_camera_invalid_reanchor_frames=invalid_bg_reanchor_frames)
        if bg_camera_mode == 'refined':
            run_metadata['bg_camera_refinement'] = bgm.metadata()
        with open(settings_path, 'w') as stream:
            json.dump(run_metadata, stream, ensure_ascii=False, indent=2)
    if fs_sum:
        names = ["div", "rot", "|rot|"]
        def avg(sc, k):
            a = fs_sum.get(sc * 4 + k)
            return f"{a[0] / a[1]:.4f}" if a else "-"
        print("  среднее за кадры с дыркой (div / rot / |rot|, 1/с):")
        for sc, nm in enumerate(scopes):
            print(f"    {nm}: " + " / ".join(avg(sc, k) for k in range(3)))
    msg = f"готово: {os.path.join(rel, stem)}  ({idx} кадров, склеек: {n_cuts}"
    if not math.isnan(t_first_hole):
        msg += f", первая дырка на {t_first_hole:.1f} с"
    if not math.isnan(t_first_inc):
        msg += f", ДТП? впервые на {t_first_inc:.1f} с"
    print(msg + ")")


def main():
    ap = argparse.ArgumentParser(description="Фон и полигоны: Farneback по умолчанию либо отдельный CPU-источник YOLO-векторов.")
    add_profile_arguments(ap)
    add_hole_arguments(ap)
    ap.add_argument('--gate_diagnostics', type=int, choices=(0, 1), default=0,
                    help='CSV счётчиков условий детектора: история проездов, кандидаты, ядра')
    ap.add_argument("--video", required=True, help="Файл или папка (все .mp4 в ней и подпапках)")
    ap.add_argument("--parts_dir", default=os.path.join("..", "разметка_дорог"), help="Папка с разметкой частей дороги")
    ap.add_argument("--road_mode", choices=("auto", "manual"), default="auto", help="auto: зоны из движения; manual: прежние JSON для сравнения")
    ap.add_argument('--road_annotation', help='Reviewed manual road JSON for one source video')
    ap.add_argument('--predictions_jsonl', help='Exact per-source-frame prediction JSONL for one source video')
    ap.add_argument('--video_id', help='Manifest video ID for prediction rows; default: source stem')
    ap.add_argument('--include_frame_zero', type=int, choices=(0, 1), default=0,
                    help='Include the initial source frame in visualization videos; no algorithm step is added')
    ap.add_argument('--velocity_source', choices=('farneback', 'yolo_tracks'), default='farneback')
    model_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--yolo_model', default=os.path.join(model_root, 'Training Results', 'weights', 'best.pt'))
    ap.add_argument('--yolo_seg_model', default=os.path.join(model_root, 'models', 'yolo11s-seg.pt'))
    ap.add_argument('--yolo_hz', type=float, default=4.)
    ap.add_argument('--yolo_imgsz', type=int, default=640)
    ap.add_argument('--yolo_tracks_csv', help='Optional fresh-observation YOLO velocity rows')
    ap.add_argument('--yolo_field_mode', choices=('local_affine', 'legacy_sparse'), default='local_affine',
                    help='YOLO derivatives: geometry-bounded conditional velocity fit or reproducible legacy sparse mask path')
    ap.add_argument("--out_dir", default="polygons_out")
    ap.add_argument("--max_width", type=int, default=640, help="Ширина обработки и одной части видео, px")
    ap.add_argument("--cell", type=int, default=24, help="Клетка поля div/rot при ширине 640 px")
    ap.add_argument("--memory", type=float, default=0.9, help="Сглаживание поля во времени, 0..1")
    ap.add_argument("--egomotion", type=int, default=1)
    ap.add_argument("--edges", type=int, default=1, help="1 = серые контуры кадра на холстах")
    ap.add_argument("--bg", type=int, default=1, help="1 = дырку, совпавшую с долгим фоном дороги, не считать (тревоги нет)")
    ap.add_argument('--bg_camera_mode', choices=('fixed', 'registered', 'refined', 'reference'), default='fixed',
                    help='Background: fixed, registered, refined, or source-reference KLT (Farneback/egomotion/bg1)')
    ap.add_argument('--stop_confirmation', choices=('legacy', 'fresh'), default='legacy',
                    help='legacy: current default; fresh: experimental consecutive stop evidence, Farneback only')
    ap.add_argument("--bg_diff_frac", type=float, default=0.25,
                    help="Дырка совпадает с фоном, если отличных от него точек меньше этой доли")
    ap.add_argument("--seconds", type=float, default=0, help="Обработать только первые N секунд")
    ap.add_argument("--snapshot_times", default="", help="Моменты снимков через запятую, с; работают и при --outputs none")
    ap.add_argument('--debug_masks',type=int,default=0,help='Сохранить фон и численные маски в моменты снимков')
    ap.add_argument('--trace_cache', type=int, default=0, help='Сохранить точные промежуточные данные для повторной проверки полигонов')
    ap.add_argument("--outputs", default="all",
                    help="Какие видео писать через запятую: " + ",".join(OUTPUTS) + "; all -- все, none -- только CSV")
    ap.add_argument("--rel", default=".", help="Для одного файла: подпапка внутри каждой папки результата")
    args = ap.parse_args()
    if args.road_annotation and args.road_mode != 'manual':
        ap.error('--road_annotation requires --road_mode manual')
    if os.path.isdir(args.video) and any((args.road_annotation, args.predictions_jsonl, args.video_id, args.yolo_tracks_csv)):
        ap.error('Explicit road/prediction/track paths and video_id require a single source video')
    if args.yolo_hz <= 0 or not math.isfinite(args.yolo_hz) or args.yolo_imgsz < 32:
        ap.error('YOLO frequency and image size must be positive')
    try:
        apply_profile(args)
        validate_background_camera_mode(args)
        validate_stop_confirmation(args)
    except ValueError as error:
        ap.error(str(error))
    if args.trace_cache and not args.bg:
        ap.error('--trace_cache требует --bg 1')
    if args.outputs == "all":
        args.outputs_set = set(OUTPUTS)
    elif args.outputs == "none":
        args.outputs_set = set()
    else:
        args.outputs_set = {x.strip() for x in args.outputs.split(",") if x.strip()}
        bad = args.outputs_set - set(OUTPUTS)
        if bad:
            ap.error(f"--outputs: неизвестные имена {sorted(bad)}")
    if os.environ.get("CV_THREADS"):
        cv2.setNumThreads(int(os.environ["CV_THREADS"]))

    txt = Text()
    if os.path.isdir(args.video):
        videos = sorted(glob.glob(os.path.join(args.video, "**", "*.mp4"), recursive=True))
        for v in videos:
            if args.road_mode == "auto" or os.path.exists(RoadParts.path_for(v, args.parts_dir)):
                process(v, args.out_dir, os.path.relpath(os.path.dirname(v), args.video), args, txt)
    else:
        process(args.video, args.out_dir, args.rel, args, txt)


if __name__ == "__main__":
    main()
