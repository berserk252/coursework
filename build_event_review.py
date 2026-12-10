"""Build a local, source-only event annotation viewer and a CSV inventory.

Usage: python build_event_review.py --manifest /path/to/dataset.json
The HTML embeds annotations and uses relative URLs for the original videos.
Missing or unreviewed annotations remain pending/ambiguous, never negatives.
Only Python's standard library is needed; no detector output is opened.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from urllib.parse import quote


def read_json(path):
    def reject_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      parse_constant=reject_constant)


def local_path(value, parent):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (parent / path).resolve()


def finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def valid_box(value):
    return (isinstance(value, list) and len(value) == 4 and all(map(finite, value))
            and 0 <= value[0] < value[2] <= 1 and 0 <= value[1] < value[3] <= 1)


def display_events(annotation, duration, issues):
    """Keep malformed geometry out of SVG while exposing the load issue."""
    if annotation and "events" not in annotation:
        issues.append("Поле events отсутствует")
    events = annotation.get("events", [])
    if not isinstance(events, list):
        issues.append("Поле events не является списком")
        return []
    result = []
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            issues.append(f"Событие {index + 1}: требуется JSON-объект")
            continue
        start, end = event.get("start_s"), event.get("end_s")
        if (not finite(start) or not finite(end) or not 0 <= start < end
                or (duration and end > duration + 1e-6)
                or not valid_box(event.get("bbox_xyxy_norm"))):
            issues.append(f"Событие {index + 1}: неверные время или рамка")
            continue
        item = dict(event)
        keys = item.get("bbox_keyframes")
        if keys is not None:
            valid = isinstance(keys, list) and bool(keys)
            previous = -math.inf
            for key in keys if isinstance(keys, list) else []:
                time = key.get("time_s") if isinstance(key, dict) else None
                if (not finite(time) or not start <= time <= end or time <= previous
                        or not valid_box(key.get("bbox_xyxy_norm"))):
                    valid = False
                    break
                previous = time
            if not valid:
                issues.append(f"Событие {index + 1}: неверные bbox_keyframes; показана статическая рамка")
                item.pop("bbox_keyframes", None)
        item["id"] = str(item.get("id", f"event{index + 1}"))
        result.append(item)
    return result


def collect(manifest, output_dir):
    manifest = Path(manifest).resolve()
    document = read_json(manifest)
    videos = document.get("videos") if isinstance(document, dict) else None
    if not isinstance(videos, list):
        raise ValueError("Манифест должен содержать список videos")
    rows = []
    for index, video in enumerate(videos):
        if not isinstance(video, dict):
            raise ValueError(f"videos[{index}]: требуется JSON-объект")
        issues = []
        raw_source = video.get("source")
        source = local_path(raw_source, manifest.parent) if isinstance(raw_source, str) and raw_source else None
        if source is None or not source.is_file():
            issues.append("Исходное видео отсутствует или путь source не задан")
        annotation_path = video.get("event_annotation")
        annotation_path = (local_path(annotation_path, manifest.parent)
                           if isinstance(annotation_path, str) and annotation_path else None)
        annotation = {}
        exists = annotation_path is not None and annotation_path.is_file()
        if exists:
            try:
                annotation = read_json(annotation_path)
                if not isinstance(annotation, dict):
                    raise ValueError("Требуется JSON-объект")
            except (ValueError, OSError) as exc:
                issues.append(f"Не удалось прочитать разметку: {exc}")
                annotation = {}
        reviewed = annotation.get("reviewed") is True
        human = annotation.get("human_reviewed") is True
        reviewer = annotation.get("reviewer_type", "")
        duration = video.get("duration_s")
        if not finite(duration) or duration <= 0:
            frames, fps = video.get("frames"), video.get("fps")
            duration = frames / fps if finite(frames) and finite(fps) and fps > 0 else 0
        events = display_events(annotation, duration, issues)
        if not exists:
            status = "missing"
        elif not reviewed or issues and not annotation:
            status = "ambiguous"
        elif human:
            status = "human_reviewed"
        elif reviewer == "assistant" or annotation.get("human_reviewed") is False:
            status = "ai_reviewed"
        else:
            status = "reviewed_unknown"
        # A malformed document cannot become a reviewed negative through filtering.
        event_issues = any(message.startswith(("Событие ", "Поле events")) for message in issues)
        label = ("unconfirmed" if not reviewed or event_issues else
                 "positive" if events else "negative")
        if event_issues:
            status = "ambiguous"
        size = annotation.get("frame_size", [video.get("width", 0), video.get("height", 0)])
        rows.append(dict(
            id=str(video.get("id", index + 1)), filename=str(video.get("filename", "")),
            source=str(source) if source else "", source_url=(quote(os.path.relpath(source, output_dir).replace(os.sep, "/"), safe="/.") if source else ""),
            annotation_path=str(annotation_path) if annotation_path else "",
            annotation_exists=exists, reviewed=reviewed, human_reviewed=human,
            human_reviewed_explicit="human_reviewed" in annotation,
            reviewer_type=str(reviewer), status=status, label=label,
            duration_s=duration, fps=video.get("fps", 0), frame_size=size,
            events=events, notes_ru=annotation.get("notes_ru", ""),
            uncertainty_ru=annotation.get("uncertainty_ru", ""),
            annotation_method=annotation.get("annotation_method", ""),
            limitations_ru=annotation.get("review_scope", {}).get("limitations_ru", "")
            if isinstance(annotation.get("review_scope"), dict) else "",
            issues=issues))
    return rows


def safe_script_json(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False)
            .replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def csv_safe(value):
    text = str(value) if value is not None else ""
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def write_csv(path, videos):
    columns = ["video_id", "filename", "status", "label", "reviewed", "human_reviewed",
               "human_reviewed_explicit", "reviewer_type", "event_count", "event_id",
               "start_s", "end_s", "onset_known", "start_uncertainty_lo_s",
               "start_uncertainty_hi_s", "bbox_reference_time_s", "bbox_xyxy_norm",
               "bbox_keyframes", "confidence", "description_ru", "notes_ru",
               "uncertainty_ru", "limitations_ru", "issues", "source", "event_annotation"]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for video in videos:
            for event in video["events"] or [{}]:
                uncertainty = event.get("start_uncertainty_s")
                uncertainty = uncertainty if isinstance(uncertainty, list) and len(uncertainty) == 2 else ["", ""]
                row = dict(video_id=video["id"], filename=video["filename"],
                           status=video["status"], label=video["label"],
                           reviewed=str(video["reviewed"]).lower(),
                           human_reviewed=str(video["human_reviewed"]).lower(),
                           human_reviewed_explicit=str(video["human_reviewed_explicit"]).lower(),
                           reviewer_type=video["reviewer_type"], event_count=len(video["events"]),
                           event_id=event.get("id", ""), start_uncertainty_lo_s=uncertainty[0],
                           start_uncertainty_hi_s=uncertainty[1], notes_ru=video["notes_ru"],
                           uncertainty_ru=video["uncertainty_ru"], limitations_ru=video["limitations_ru"],
                           issues="; ".join(video["issues"]), source=video["source"],
                           event_annotation=video["annotation_path"])
                for key in ["start_s", "end_s", "onset_known", "bbox_reference_time_s", "confidence", "description_ru"]:
                    row[key] = event.get(key, "")
                for key in ["bbox_xyxy_norm", "bbox_keyframes"]:
                    row[key] = json.dumps(event[key], ensure_ascii=False, allow_nan=False) if key in event else ""
                writer.writerow({key: csv_safe(value) for key, value in row.items()})


HTML = r'''<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Проверка событий ДТП — исходные видео</title>
<style>
:root{color-scheme:dark;font:16px/1.5 system-ui,sans-serif;background:#10151b;color:#edf3f7}body{max-width:1450px;margin:auto;padding:20px}h1{font-size:1.5rem;margin:0 0 8px}p{margin:8px 0}select,button{font:inherit;background:#202d3a;color:inherit;border:1px solid #5b7184;border-radius:6px;padding:7px}select{max-width:100%}button:disabled{opacity:.4}label{display:inline-flex;align-items:center;gap:8px}.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:14px 0}.player{position:relative;background:#000}video{display:block;width:100%;height:auto;max-height:78vh;object-fit:contain}svg{position:absolute;pointer-events:none}.panel{padding:12px;background:#19232e;border-radius:8px;margin-top:12px}.badge{display:inline-block;font-weight:650;padding:3px 9px;border-radius:5px;background:#344454}.ai_reviewed{background:#164c69}.human_reviewed{background:#23593a}.ambiguous{background:#775115}.missing,.reviewed_unknown{background:#4c4c55}.muted{color:#b6c4cf}.text{white-space:pre-wrap;overflow-wrap:anywhere}#details:empty,#issues:empty{display:none}#clock{font-variant-numeric:tabular-nums}a{color:#9ad8ff}.hint{font-size:.9rem}#events{min-width:150px}#selection{font-size:.95rem}
</style>
<h1>Проверка событий ДТП по исходным видео</h1>
<p class="muted">Визуальная ИИ-разметка не является человеческой экспертной разметкой. Неподтверждённые записи не считаются отрицательными примерами. Здесь нет выходов детекторов.</p>
<p id="summary" class="hint"></p>
<div class="toolbar"><label>Видео <select id="videos" aria-label="Видео"></select></label><span id="selection"></span></div>
<div class="player" id="player"><video id="video" controls preload="metadata" playsinline></video><svg id="overlay" aria-hidden="true"></svg></div>
<div class="toolbar"><span id="status" class="badge"></span><span id="clock">0.000 с</span><label><input id="boxes" type="checkbox" checked>Рамки событий</label><label>Событие <select id="events" aria-label="Событие"></select></label><button id="start">К началу ДТП</button><button id="reference">К референсу рамки</button><button id="end">К концу ДТП</button></div>
<p id="mediaError" class="text"></p>
<div class="panel"><div id="provenance" class="text hint"></div><div id="details" class="text"></div></div>
<div class="panel"><strong>Примечания и неопределённость</strong><div id="notes" class="text"></div><div id="issues" class="text"></div></div>
<p class="hint muted">Рамка показана только внутри интервала события; между bbox_keyframes координаты интерполируются линейно, за их пределами используется ближайший ключевой кадр. Рамка без ключевых кадров фиксирована по референсу. Для открытия видео сохраняйте HTML рядом с исходным набором и его относительными путями; некоторые браузеры требуют локальную раздачу файлов.</p>
<script type="application/json" id="data">__DATA__</script>
<script>
'use strict';
const DATA=JSON.parse(document.getElementById('data').textContent);
const $=id=>document.getElementById(id), video=$('video'), overlay=$('overlay');
const NS='http://www.w3.org/2000/svg';let current=null;
const statuses={ai_reviewed:'Проверено ИИ',human_reviewed:'Проверено человеком',ambiguous:'Неоднозначно / не подтверждено',missing:'Нет разметки',reviewed_unknown:'Проверено — автор не указан'};
const labels={positive:'ДТП отмечено',negative:'ДТП не обнаружено',unconfirmed:'метка не подтверждена'};
const number=value=>typeof value==='number'&&Number.isFinite(value);
const fmt=value=>number(value)?value.toFixed(3):'не задано';
const string=value=>typeof value==='string'?value:JSON.stringify(value);
function selectedEvent(){return current?.events[Number($('events').value)]??null;}
function boxAt(event,time){const keys=event.bbox_keyframes;if(!keys?.length)return event.bbox_xyxy_norm;if(time<=keys[0].time_s)return keys[0].bbox_xyxy_norm;for(let i=1;i<keys.length;i++){const l=keys[i-1],r=keys[i];if(time<=r.time_s){const f=(time-l.time_s)/(r.time_s-l.time_s);return l.bbox_xyxy_norm.map((v,j)=>v+f*(r.bbox_xyxy_norm[j]-v));}}return keys[keys.length-1].bbox_xyxy_norm;}
function positionOverlay(){const pw=$('player').clientWidth,ph=$('player').clientHeight;const ratio=(video.videoWidth||current?.frame_size?.[0]||16)/(video.videoHeight||current?.frame_size?.[1]||9);const width=Math.min(pw,ph*ratio),height=width/ratio;Object.assign(overlay.style,{width:width+'px',height:height+'px',left:(pw-width)/2+'px',top:(ph-height)/2+'px'});}
function draw(){overlay.replaceChildren();$('clock').textContent=fmt(video.currentTime)+' / '+fmt(number(video.duration)?video.duration:current?.duration_s)+' с';if(!current||!$('boxes').checked)return;const t=video.currentTime;for(const [i,e]of current.events.entries()){if(t<e.start_s||t>e.end_s)continue;const b=boxAt(e,t),active=i===Number($('events').value),color=current.reviewed?'#59f1a5':'#ffcf66';const rect=document.createElementNS(NS,'rect');rect.setAttribute('x',b[0]*1000);rect.setAttribute('y',b[1]*1000);rect.setAttribute('width',(b[2]-b[0])*1000);rect.setAttribute('height',(b[3]-b[1])*1000);rect.setAttribute('fill','none');rect.setAttribute('stroke',color);rect.setAttribute('stroke-width',active?'4':'2');rect.setAttribute('vector-effect','non-scaling-stroke');if(!current.reviewed)rect.setAttribute('stroke-dasharray','10 6');overlay.append(rect);const text=document.createElementNS(NS,'text');text.setAttribute('x',Math.min(b[0]*1000+4,900));text.setAttribute('y',Math.max(b[1]*1000-7,22));text.setAttribute('fill',color);text.setAttribute('font-size','22');text.setAttribute('stroke','#000');text.setAttribute('stroke-width','4');text.setAttribute('paint-order','stroke');text.textContent=e.id;overlay.append(text);}}
function eventDetails(){const e=selectedEvent();for(const id of ['start','reference','end'])$(id).disabled=!e; if(!e){$('details').textContent=current?.label==='negative'?'Список событий пуст после подтверждённого просмотра.':'Подтверждённых событий нет; отсутствие разметки не является отрицательным примером.';draw();return;}const uncertainty=Array.isArray(e.start_uncertainty_s)?e.start_uncertainty_s.map(fmt).join(' — ')+' с':'не указан';$('details').textContent='\n'+e.id+': '+fmt(e.start_s)+' — '+fmt(e.end_s)+' с\nНачало известно: '+(e.onset_known===false?'нет':e.onset_known===true?'да':'не указано')+'; интервал неопределённости начала: '+uncertainty+'\nРеференс рамки: '+fmt(e.bbox_reference_time_s)+' с; уверенность: '+(e.confidence??'не указана')+'\n'+(e.description_ru??'');$('reference').disabled=!number(e.bbox_reference_time_s);draw();}
function load(index){current=DATA.videos[index];video.pause();video.removeAttribute('src');video.load();$('mediaError').textContent='';if(current.source_url){video.src=current.source_url;video.load();}$('selection').textContent=(index+1)+' / '+DATA.videos.length+' · '+current.filename;$('status').className='badge '+current.status;$('status').textContent=statuses[current.status]+' · '+labels[current.label];$('provenance').textContent='reviewed: '+current.reviewed+'; human_reviewed: '+current.human_reviewed+(current.human_reviewed_explicit?' (явно указано)':' (не подтверждено человеком)')+'; reviewer_type: '+(current.reviewer_type||'не указан')+'\nМетод: '+(current.annotation_method||'не указан')+'\nФайл разметки: '+(current.annotation_path||'не задан');$('notes').textContent=[current.notes_ru,current.uncertainty_ru,current.limitations_ru].filter(Boolean).map(string).join('\n\n')||'Примечаний нет.';$('issues').textContent=current.issues.length?'\nПроблемы загрузки: '+current.issues.join('; '):'';$('events').replaceChildren();if(!current.events.length){const o=document.createElement('option');o.textContent='Нет событий';o.value='';$('events').append(o);$('events').disabled=true;}else{$('events').disabled=false;current.events.forEach((e,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=e.id+' · '+fmt(e.start_s)+' с';$('events').append(o);});}eventDetails();positionOverlay();}
function jump(key){const e=selectedEvent();if(!e)return;const value=e[key];if(!number(value))return;video.pause();const maximum=number(video.duration)?Math.max(0,video.duration-1/(number(current.fps)&&current.fps>0?current.fps:30)):current.duration_s;video.currentTime=Math.max(0,Math.min(value,maximum));draw();}
DATA.videos.forEach((v,i)=>{const option=document.createElement('option');option.value=String(i);option.textContent=(i+1)+'. '+v.id+' · '+statuses[v.status]+' · '+labels[v.label];$('videos').append(option);});
const counts=DATA.videos.reduce((a,v)=>{a[v.status]=(a[v.status]||0)+1;a[v.label]=(a[v.label]||0)+1;return a;},{});$('summary').textContent='Видео: '+DATA.videos.length+' · Проверено ИИ: '+(counts.ai_reviewed||0)+' · Проверено человеком: '+(counts.human_reviewed||0)+' · Неоднозначно: '+(counts.ambiguous||0)+' · Без разметки: '+(counts.missing||0)+' · Подтверждённые положительные: '+(counts.positive||0)+' · Подтверждённые отрицательные: '+(counts.negative||0);
$('videos').addEventListener('change',()=>load(Number($('videos').value)));$('events').addEventListener('change',eventDetails);$('boxes').addEventListener('change',draw);$('start').addEventListener('click',()=>jump('start_s'));$('reference').addEventListener('click',()=>jump('bbox_reference_time_s'));$('end').addEventListener('click',()=>jump('end_s'));
for(const name of ['timeupdate','seeking','seeked','pause','play','loadedmetadata','resize'])video.addEventListener(name,()=>{positionOverlay();draw();});video.addEventListener('error',()=>{$('mediaError').textContent='Не удалось воспроизвести исходное видео: '+(current?.source??'')+'. Проверьте расположение файла и поддержку кодека браузером.';});window.addEventListener('resize',()=>{positionOverlay();draw();});
function tick(){if(!video.paused)draw();requestAnimationFrame(tick);}requestAnimationFrame(tick);overlay.setAttribute('viewBox','0 0 1000 1000');overlay.setAttribute('preserveAspectRatio','none');if(DATA.videos.length)load(0);else{$('summary').textContent='В манифесте нет видео.';for(const id of ['videos','events','start','reference','end'])$(id).disabled=true;}
</script></html>
'''


def build(manifest, output_dir=None):
    manifest = Path(manifest).resolve()
    output_dir = Path(output_dir).resolve() if output_dir else manifest.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    videos = collect(manifest, output_dir)
    html_path = output_dir / "просмотр_событий.html"
    csv_path = output_dir / "сводка_событий.csv"
    payload = dict(schema_version=1, source_only=True, manifest=str(manifest), videos=videos)
    html_path.write_text(HTML.replace("__DATA__", safe_script_json(payload)), encoding="utf-8")
    write_csv(csv_path, videos)
    return dict(html=str(html_path), csv=str(csv_path), videos=len(videos),
                events=sum(len(video["events"]) for video in videos))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path,
                        help="Output directory (default: manifest directory)")
    args = parser.parse_args()
    print(json.dumps(build(args.manifest, args.output_dir), ensure_ascii=False))


if __name__ == "__main__":
    main()
