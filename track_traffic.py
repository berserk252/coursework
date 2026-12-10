"""YOLO+ByteTrack: движение, остановки и кандидаты; столкновение не доказывается."""
import argparse
import csv
import hashlib
import json
import math
import platform
import sys
from datetime import datetime,timezone
from pathlib import Path

import cv2
import numpy as np

from auto_road import infer_road,dimensions,scene_plans
from flow_canvas import Text
from flow_filters import SceneGuard
from tracking_evidence import TrackBackground
from vehicle_tracker import VehicleTracker,TRACK_FIELDS,track_row


FRAME_FIELDS=['frame','time_s','scene_id','scene_elapsed_s','cut','valid','inference_observed',
              'vehicles','stationary_vehicles','prior_motion_vehicles','prolonged_stop_candidate',
              'prolonged_stop_tracks','incident_candidate','incident_tracks','background_unconfirmed_tracks',
              'background_samples','background_bootstrapped','road_known_fraction','queue_zones',
              'image_background_known_fraction']


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def parser():
    ap=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent.parent
    ap.add_argument('--video',required=True);ap.add_argument('--out_dir',required=True)
    ap.add_argument('--start',type=float,default=0);ap.add_argument('--seconds',type=float,default=0,
                    help='0: обработать до конца файла')
    ap.add_argument('--model',default=str(root/'Training Results/weights/best.pt'))
    ap.add_argument('--seg_model',default=str(root/'models/yolo11s-seg.pt'))
    ap.add_argument('--hz',type=float,default=4);ap.add_argument('--imgsz',type=int,default=1280)
    ap.add_argument('--road_seconds',type=float,default=10.,help='окно офлайн-калибровки дороги каждой сцены')
    ap.add_argument('--bg_delay_s',type=float,default=12.,help='задержка причинного фона этой ветки')
    ap.add_argument('--bg_min_s',type=float,default=2.,help='минимум незанятых наблюдений точки фона')
    ap.add_argument('--stationary_s',type=float,default=2.,help='длительность для состояния stationary')
    ap.add_argument('--incident_s',type=float,default=6.,help='длительность остановки для кандидата')
    ap.add_argument('--bg_foreground_fraction',type=float,default=.25)
    ap.add_argument('--snapshot_times',default='2,5,10,15,19',help='секунды исходного видео, через запятую')
    ap.add_argument('--name','--source_prefix',default='',help='префикс имён результатов; например stem исходного видео')
    ap.add_argument('--no_video',action='store_true',help='писать CSV/JSON/снимки без mp4')
    return ap


def main(argv=None):
    ap=parser();args=ap.parse_args(argv)
    numeric=(args.hz,args.road_seconds,args.bg_delay_s,args.bg_min_s,args.stationary_s,
             args.incident_s,args.start,args.seconds,args.bg_foreground_fraction)
    if (not all(math.isfinite(value) for value in numeric)
            or args.hz<=0 or args.road_seconds<=0 or args.bg_delay_s<0 or args.bg_min_s<=0
            or args.stationary_s<0 or args.incident_s<0 or args.start<0 or args.seconds<0
            or not 0<=args.bg_foreground_fraction<=1):
        ap.error('некорректная частота, длительность или доля фона')
    try:
        snapshot_times=[float(x.strip()) for x in args.snapshot_times.split(',') if x.strip()]
        if any(not math.isfinite(t) or t<0 for t in snapshot_times):raise ValueError
    except ValueError:ap.error('--snapshot_times: нужны неотрицательные секунды через запятую')
    cv2.setNumThreads(1)
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    prefix=Path(args.name).name+'_' if args.name else ''
    artifact=lambda name:out/(prefix+name)
    cap=cv2.VideoCapture(args.video)
    if not cap.isOpened():raise RuntimeError(f'Не открылось видео: {args.video}')
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    if fps<=0:cap.release();raise ValueError('Некорректная частота кадров видео')
    total_frames=round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    size=dimensions(cap.get(3),cap.get(4),640)
    start=round(args.start*fps);cap.set(cv2.CAP_PROP_POS_FRAMES,start)
    # Это отдельная офлайн-калибровка геометрии; её кадры не обучают фон,
    # скорость, длительность остановки или историю движения треков.
    plans=scene_plans(args.video,seconds=args.road_seconds,max_width=640,limit_s=args.start) if args.start>0 else None
    if plans:
        _,parts,calibration=max((p for p in plans if p[0]<=start),key=lambda p:p[0])
    else:parts,calibration=infer_road(args.video,seconds=args.road_seconds,max_width=640)
    parts.save(str(artifact('auto_road.json')))
    artifact('calibration.json').write_text(json.dumps(calibration,ensure_ascii=False,indent=2)+'\n')
    tracker=VehicleTracker(args.model or None,args.seg_model or None,hz=args.hz,imgsz=args.imgsz,
                           config_dir=out/'yolo_config',stationary_s=args.stationary_s,incident_s=args.incident_s)
    artifact('models.json').write_text(json.dumps(tracker.metadata(),ensure_ascii=False,indent=2)+'\n')
    labels=parts.label_map(*size)
    # Детекции YOLO задают объекты. Узкая автозона движения не должна
    # запрещать фон под обнаруженной машиной за её границей.
    make_background=lambda:TrackBackground(min(args.hz,fps),np.ones_like(labels,dtype=bool),args.bg_delay_s,args.bg_min_s,
                                           args.bg_foreground_fraction)
    background=make_background();text=Text();guard=SceneGuard(fps)
    writer=None
    if not args.no_video:
        writer=cv2.VideoWriter(str(artifact('tracking.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),fps,size)
        if not writer.isOpened():cap.release();raise RuntimeError('Не открылся VideoWriter')
    provenance={'created_utc':datetime.now(timezone.utc).isoformat(),'arguments':vars(args),
                'command':[str(x) for x in (sys.argv if argv is None else ['track_traffic.py',*argv])],
                'source':{'path':str(Path(args.video).resolve()),'sha256':sha256(args.video),
                          'fps':fps,'total_frames':total_frames,'processing_size':list(size)},
                'python':platform.python_version(),'opencv':cv2.__version__,
                'code_sha256':{name:sha256(Path(__file__).with_name(name)) for name in
                               ('track_traffic.py','vehicle_tracker.py','tracking_evidence.py','bg_model.py')},
                'background':'causal; fresh YOLO observations only; excludes all vehicle boxes; no automatic replacement',
                'background_domain':'full_frame',
                'road_calibration':'offline lookahead; independent from causal background and track histories',
                'candidate_semantics':'prior movement, continuous prolonged stop and known differing background; not proof of collision'}
    artifact('provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
    index=0;seen=set();stopped=set();raw_seen=set();candidates=set();unconfirmed=set()
    max_queue=0;scene=0;scene_start=start/fps;scene_stats=[];candidate_frames=0;raw_frames=0;cut_count=0
    first_candidate=None;first_raw=None;valid_frames=0;inference_frames=0;ready_frames=0
    snapshots={round(x*fps) for x in snapshot_times}

    def new_scene_stats(t,cal):
        return {'scene_id':scene,'processing_start_s':t,'frames':0,'valid_frames':0,'inference_frames':0,
                'first_background_bootstrap_s':None,'max_road_known_fraction':0.,'max_image_background_known_fraction':0.,
                'first_prolonged_stop_s':None,'first_incident_candidate_s':None,'calibration':cal}

    current_scene=new_scene_stats(scene_start,calibration)
    try:
        with artifact('tracks.csv').open('w',newline='') as stream,artifact('incidents.csv').open('w',newline='') as evidence_stream:
            table=csv.writer(stream);table.writerow(TRACK_FIELDS)
            frames=csv.writer(evidence_stream);frames.writerow(FRAME_FIELDS)
            while not args.seconds or index/fps<args.seconds:
                ok,original=cap.read()
                if not ok:break
                frame=cv2.resize(original,size,interpolation=cv2.INTER_AREA);t=(start+index)/fps
                gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY);cut,valid=guard.update(gray)
                if cut:
                    scene_stats.append(current_scene);scene+=1;cut_count+=1;scene_start=t
                    tracker.reset()  # Склейка может одновременно быть негодным кадром.
                    parts,calibration=infer_road(args.video,t0=t,seconds=args.road_seconds,max_width=640)
                    labels=parts.label_map(*size);background=make_background()
                    parts.save(str(artifact(f'auto_road_scene_{scene}.json')))
                    current_scene=new_scene_stats(t,calibration)
                vehicles,observed=tracker.update(frame,t,labels,inference_frame=original) if valid else ([],False)
                if observed:background.observe(gray,vehicles)
                if valid:background.evidence(gray,vehicles)
                raw=[v for v in vehicles if v.motion.prolonged_stop_candidate]
                confirmed=[v for v in vehicles if v.evidence.get('incident_candidate')]
                unknown=[v for v in raw if not v.evidence.get('background_ready')]
                known_fraction=background.coverage(labels>=0)
                image_known_fraction=background.coverage(background.road)
                if observed:
                    for vehicle in vehicles:
                        table.writerow(track_row(vehicle,start+index,t,scene,scale=size[0]/original.shape[1]))
                        seen.add((scene,vehicle.id))
                        if vehicle.motion.state=='stationary':stopped.add((scene,vehicle.id))
                for group,ids in ((raw,raw_seen),(confirmed,candidates),(unknown,unconfirmed)):
                    ids.update((scene,v.id) for v in group)
                if raw:
                    raw_frames+=1
                    if first_raw is None:first_raw=t
                    if current_scene['first_prolonged_stop_s'] is None:current_scene['first_prolonged_stop_s']=t
                if confirmed:
                    candidate_frames+=1
                    if first_candidate is None:first_candidate=t
                    if current_scene['first_incident_candidate_s'] is None:current_scene['first_incident_candidate_s']=t
                queued=sum(sum(v.part==p and v.motion.state=='stationary' for v in vehicles)>=3 for p in range(len(parts)))
                max_queue=max(max_queue,queued)
                frames.writerow([start+index,f'{t:.3f}',scene,f'{t-scene_start:.3f}',int(cut),int(valid),int(observed),
                                 len(vehicles),sum(v.motion.state=='stationary' for v in vehicles),
                                 sum(v.motion.prior_motion for v in vehicles),int(bool(raw)),len(raw),
                                 int(bool(confirmed)),len(confirmed),len(unknown),background.samples,
                                 int(background._bootstrapped),f'{known_fraction:.6f}',queued,
                                 f'{image_known_fraction:.6f}'])
                current_scene['frames']+=1;current_scene['valid_frames']+=int(valid)
                current_scene['inference_frames']+=int(observed)
                current_scene['max_road_known_fraction']=max(current_scene['max_road_known_fraction'],known_fraction)
                current_scene['max_image_background_known_fraction']=max(current_scene['max_image_background_known_fraction'],image_known_fraction)
                if background._bootstrapped and current_scene['first_background_bootstrap_s'] is None:
                    current_scene['first_background_bootstrap_s']=t
                valid_frames+=int(valid);inference_frames+=int(observed);ready_frames+=int(background._bootstrapped)
                if writer is not None or start+index in snapshots:
                    tracker.draw(frame,vehicles,text,t);parts.draw(frame,text,size=10)
                    label=(f'Транспорт: {len(vehicles)}; стоят: {sum(v.motion.state=="stationary" for v in vehicles)}; '
                           f'кандидаты: {len(confirmed)}; фон: {image_known_fraction:.0%}')
                    text.draw(frame,label,4,4,size=12,color=(255,255,255))
                    if writer is not None:writer.write(frame)
                    if start+index in snapshots:cv2.imwrite(str(artifact(f'frame_{t:.2f}s.png')),frame)
                index+=1
                if index%max(1,round(5*fps))==0:
                    print(json.dumps({'progress':True,'frame':start+index,'time_s':round((start+index)/fps,3),
                                      'scene_id':scene,'incident_candidate_frames':candidate_frames}),flush=True)
    finally:
        cap.release()
        if writer is not None:writer.release()
    scene_stats.append(current_scene)
    result={'frames':index,'fps':fps,'start_s':args.start,'processed_end_s':(start+index)/fps,
            'source_total_frames':total_frames,'full_source_run':start==0 and index>=total_frames,
            'valid_frames':valid_frames,'inference_frames':inference_frames,'scene_count':scene+1,'cuts':cut_count,
            'unique_track_ids':len(seen),'stationary_ids':len(stopped),'max_queue_zones':max_queue,
            'prolonged_stop_candidate_ids':len(raw_seen),'prolonged_stop_candidate_frames':raw_frames,
            'first_prolonged_stop_s':first_raw,'incident_candidate_ids':len(candidates),
            'incident_candidate_frames':candidate_frames,'first_incident_candidate_s':first_candidate,
            'background_unconfirmed_candidate_ids':len(unconfirmed),'background_bootstrapped_frames':ready_frames,
            'background_domain':'full_frame',
            'candidate_track_ids':[{'scene_id':s,'track_id':i} for s,i in sorted(candidates)],
            'thresholds':{'road_seconds':args.road_seconds,'bg_delay_s':args.bg_delay_s,'bg_min_s':args.bg_min_s,
                          'stationary_s':args.stationary_s,'incident_s':args.incident_s,
                          'bg_foreground_fraction':args.bg_foreground_fraction},
            'parameters':{key:getattr(args,key) for key in ('road_seconds','bg_delay_s','bg_min_s',
                                                          'stationary_s','incident_s','hz','imgsz')},
            'scenes':scene_stats,'manual_annotations_used':False,'manual_event_time_used_for_detection':False,
            'snapshot_times_s':snapshot_times,'speed_units':'source image px/s',
            'candidate_semantics':'prolonged stop after observed movement, supported by known differing background; not proof of collision',
            'limitations':['ID breaks/occlusion can lose prior movement; stops already present at entry remain unconfirmed',
                           'unknown background cannot confirm a candidate; detector misses can contaminate background',
                           'background and image speed assume a stable camera; this branch does not compensate camera motion',
                           'road geometry uses a separate offline calibration window']}
    artifact('summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
