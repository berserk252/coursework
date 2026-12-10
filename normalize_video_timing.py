"""Prepare lossless CFR analysis copies; retain originals and verify decoded pixels."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time


FPS_FILTER='setpts=PTS-STARTPTS,fps=fps=30:start_time=0:round=up:eof_action=pass'
UNCHANGED={'EJodW3XFdU4_00.mp4','video147.mp4'}


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda:source.read(1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def run_json(command):
    return json.loads(subprocess.run(command,check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True).stdout)


def probe(path):
    data=run_json(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-show_packets',
                   '-show_entries','stream=index,codec_name,width,height,pix_fmt,time_base,r_frame_rate,avg_frame_rate,color_range,color_space,color_transfer,color_primaries:packet=pts,pts_time,duration,duration_time',
                   '-of','json',str(path)])
    stream=data['streams'][0];packets=data['packets']
    base=Fraction(stream['time_base'])
    pts=sorted(Fraction(p['pts'])*base for p in packets if 'pts' in p)
    end=max(Fraction(p['pts'])*base+Fraction(p.get('duration',0))*base for p in packets if 'pts' in p)
    return stream,pts,end


def grid_indices(pts,fps=30):
    first=pts[0]
    return [math.ceil((value-first)*fps) for value in pts]


def validate_grid(source_pts,output_pts,fps=30):
    expected=[Fraction(i,fps) for i in range(len(output_pts))]
    if output_pts!=expected:raise ValueError('Output PTS are not exactly the requested CFR grid')
    indices=grid_indices(source_pts,fps)
    if len(indices)!=len(set(indices)):raise ValueError('Source has multiple frames mapping to one CFR grid tick')
    if indices[-1]>=len(output_pts):raise ValueError('CFR output ends before final source frame')
    return indices


def frame_hashes(path,pixel_format,output_path):
    command=['ffmpeg','-hide_banner','-nostdin','-v','error','-threads','2','-i',str(path),'-map','0:v:0',
             '-an','-fps_mode','passthrough','-pix_fmt',pixel_format,'-threads','1','-f','framemd5','-y',str(output_path)]
    subprocess.run(command,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    result=[]
    for line in output_path.read_text().splitlines():
        if line and not line.startswith('#'):result.append(line.split(',')[-1].strip())
    return result


def normalize(item,timing,out_dir):
    started=time.monotonic();source=Path(item['source']);filename=item['filename']
    source_sha=digest(source)
    if source_sha!=item['sha256']:raise ValueError(f'Original SHA changed: {filename}')
    source_stream,source_pts,source_end=probe(source)
    result={'filename':filename,'original_source':str(source),'original_sha256':source_sha,
            'source_frames':len(source_pts),'source_last_pts_s':float(source_pts[-1]),
            'source_video_end_s':float(source_end),'source_declared_duration_s':timing['duration_s'],
            'source_pixel_format':source_stream['pix_fmt'],'source_timing':timing,
            'prepared_utc':datetime.now(timezone.utc).isoformat()}
    if filename in UNCHANGED:
        path=source;stream,pts,end=source_stream,source_pts,source_end
        fps=Fraction(stream['avg_frame_rate'])
        if any(value!=Fraction(i,1)/fps for i,value in enumerate(pts)):
            raise ValueError(f'Original marked CFR has irregular PTS: {filename}')
        result.update(normalized=False,source=str(path),prepared_source=str(path),fps=float(fps),
                      frames=len(pts),duration_s=float(end),output_sha256=source_sha,
                      verification={'strict_cfr':True,'no_source_frames_lost':True,'original_unchanged':True})
        return result
    path=out_dir/filename;partial=path.with_name(path.stem+'.partial.mp4')
    command=['ffmpeg','-hide_banner','-nostdin','-y','-threads','2','-i',str(source),'-map','0:v:0',
             '-an','-vf',FPS_FILTER,'-fps_mode','passthrough','-c:v','libx264','-preset','ultrafast',
             '-qp','0','-threads','2','-movflags','+faststart',str(partial)]
    command_path=out_dir/(path.stem+'.command.json');log_path=out_dir/(path.stem+'.ffmpeg.log')
    command_path.write_text(json.dumps(command,ensure_ascii=False,indent=2)+'\n')
    with log_path.open('w') as log:
        subprocess.run(command,check=True,stdout=subprocess.DEVNULL,stderr=log)
    stream,pts,end=probe(partial)
    indices=validate_grid(source_pts,pts)
    if stream['pix_fmt']!=source_stream['pix_fmt']:
        raise ValueError(f'Native pixel format changed: {filename}: {source_stream["pix_fmt"]} -> {stream["pix_fmt"]}')
    if (stream['width'],stream['height'])!=(source_stream['width'],source_stream['height']):
        raise ValueError(f'Geometry changed: {filename}')
    source_hashes=frame_hashes(source,source_stream['pix_fmt'],out_dir/(path.stem+'.source.framemd5'))
    output_hashes=frame_hashes(partial,source_stream['pix_fmt'],out_dir/(path.stem+'.normalized.framemd5'))
    if len(source_hashes)!=len(source_pts) or len(output_hashes)!=len(pts):
        raise ValueError(f'Decoded frame counts differ from packet counts: {filename}')
    mismatches=[i for i,index in enumerate(indices) if source_hashes[i]!=output_hashes[index]]
    if mismatches:raise ValueError(f'Native decoded source frames differ: {filename}: {mismatches[:20]}')
    # Also check every duplicated frame against the source frame that precedes
    # it on the causal grid: duplicates cannot introduce interpolated content.
    cursor=0
    for i,value in enumerate(output_hashes):
        while cursor+1<len(indices) and indices[cursor+1]<=i:cursor+=1
        if value!=source_hashes[cursor]:raise ValueError(f'Unexpected/interpolated frame: {filename}: {i}')
    tolerance=Fraction(1,30)+max(Fraction(0),source_pts[0])
    duration_error=abs(end-(source_end-source_pts[0]))
    if duration_error>tolerance+Fraction(1,1000000):
        raise ValueError(f'Video duration differs by > one CFR frame: {filename}: {float(duration_error)}')
    if digest(source)!=source_sha:raise ValueError(f'Original changed during preparation: {filename}')
    partial.replace(path)
    result.update(normalized=True,source=str(path),prepared_source=str(path),fps=30.,frames=len(pts),
                  duration_s=float(end),last_pts_s=float(pts[-1]),output_sha256=digest(path),
                  output_bytes=path.stat().st_size,command=command,ffmpeg_log=str(log_path),
                  source_color_metadata={key:source_stream.get(key) for key in ('color_range','color_space','color_transfer','color_primaries')},
                  output_color_metadata={key:stream.get(key) for key in ('color_range','color_space','color_transfer','color_primaries')},
                  verification={'strict_cfr':True,'no_source_frames_lost':True,'original_unchanged':True,
                                'all_source_decoded_native_frames_equal':True,'source_pixel_checks':len(source_hashes),
                                'all_output_frames_exact_source_or_duplicate':True,'output_pixel_checks':len(output_hashes),
                                'first_and_last_decode_verified':True,'duration_error_s':float(duration_error),
                                'duration_tolerance_s':float(tolerance),'rounding':'up; no source image shown early',
                                'maximum_grid_delay_s':float(max(Fraction(index,30)-(value-source_pts[0]) for index,value in zip(indices,source_pts)))},
                  elapsed_s=round(time.monotonic()-started,3))
    (out_dir/(path.stem+'.provenance.json')).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metadata',required=True);ap.add_argument('--timing',required=True)
    ap.add_argument('--out_dir',required=True);ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    if not 1<=args.workers<=2:ap.error('--workers must be 1 or 2')
    metadata=json.loads(Path(args.metadata).read_text());timings={v['filename']:v for v in json.loads(Path(args.timing).read_text())}
    out_dir=Path(args.out_dir);out_dir.mkdir(parents=True,exist_ok=True)
    results=[];errors=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(normalize,item,timings[item['filename']],out_dir):item for item in metadata}
        for future in as_completed(futures):
            item=futures[future]
            try:
                result=future.result();results.append(result)
                print(json.dumps({'done':item['filename'],'completed':len(results),'total':len(metadata),
                                  'normalized':result['normalized'],'frames':result['frames'],
                                  'duration_s':result['duration_s'],'elapsed_s':result.get('elapsed_s',0)},ensure_ascii=False),flush=True)
            except Exception as error:
                errors.append({'filename':item['filename'],'error':str(error)})
                print(json.dumps(errors[-1],ensure_ascii=False),flush=True)
            ordered=sorted(results,key=lambda v:next(i for i,item in enumerate(metadata) if item['filename']==v['filename']))
            temporary=out_dir.parent/'normalized_inputs.partial.json'
            temporary.write_text(json.dumps(ordered,ensure_ascii=False,indent=2)+'\n')
    (out_dir.parent/'normalization_errors.json').write_text(json.dumps(errors,ensure_ascii=False,indent=2)+'\n')
    if errors:raise SystemExit(f'{len(errors)} normalization errors; see normalization_errors.json')
    (out_dir.parent/'normalized_inputs.partial.json').replace(out_dir.parent/'normalized_inputs.json')
    print(json.dumps({'complete':True,'inputs':len(results),'normalized':sum(x['normalized'] for x in results)},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
