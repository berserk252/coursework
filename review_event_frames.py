"""Export source-only frame evidence for independent accident annotations."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


def export(manifest, video_id, output, *, start=0., end=None, step=1., times=None,
           columns=4, rows=4, width=480, crop=None, grid=False):
    data = json.loads(Path(manifest).read_text())
    item = next(row for row in data['videos'] if row['id'] == video_id)
    if step <= 0 or columns <= 0 or rows <= 0 or width <= 0:
        raise ValueError('Positive step/layout dimensions required')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    fps = item['fps']; total = item['frames']; duration = total / fps
    if times is None:
        last = min(duration-1/fps, end if end is not None else duration-1/fps)
        values = [start+i*step for i in range(max(0, math.floor((last-start)/step)+1))]
        values.append(last)
    else:
        values = times
    indices = sorted({min(total-1,max(0,round(value*fps))) for value in values})
    cap = cv2.VideoCapture(item['source'], cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened(): raise ValueError('Cannot open source: '+item['source'])
    font = ImageFont.truetype('/usr/share/fonts/noto/NotoSans-Regular.ttf', 17)
    small = ImageFont.truetype('/usr/share/fonts/noto/NotoSans-Regular.ttf', 12)
    images = []; records=[]
    try:
        previous = None
        for index in indices:
            if previous is None or index - previous > 3 * fps:
                cap.set(cv2.CAP_PROP_POS_FRAMES,index)
                ok, frame = cap.read()
            else:
                ok = True
                for _ in range(index - previous):
                    if not cap.grab():
                        ok = False
                        break
                if ok:
                    ok, frame = cap.retrieve()
            if not ok: raise ValueError(f'Cannot read {video_id} frame{index}')
            previous = index
            if crop:
                x1,y1,x2,y2=crop
                if max(crop)<=1: x1,x2=x1*item['width'],x2*item['width'];y1,y2=y1*item['height'],y2*item['height']
                frame=frame[round(y1):round(y2),round(x1):round(x2)]
                if not frame.size: raise ValueError('Empty crop')
            image=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
            image.thumbnail((width, max(width,round(width*item['height']/item['width']))))
            if grid and not crop:
                draw=ImageDraw.Draw(image)
                for number in range(1,20):
                    x=round(image.width*number/20);y=round(image.height*number/20)
                    draw.line((x,0,x,image.height),fill=(120,160,150),width=1)
                    draw.line((0,y,image.width,y),fill=(120,160,150),width=1)
                    if number%2==0:
                        draw.text((x+1,2),f'{number/20:.1f}',font=small,fill='yellow',stroke_width=1,stroke_fill='black')
                        draw.text((1,y+1),f'{number/20:.1f}',font=small,fill='yellow',stroke_width=1,stroke_fill='black')
            images.append(image)
            records.append(dict(frame=index,time_s=index/fps,source=item['source'],crop=crop))
    finally:
        cap.release()
    paths=[]
    if images:
        cell_h=max(im.height for im in images)+30
        batch=columns*rows
        for offset in range(0,len(images),batch):
            group=images[offset:offset+batch];nrows=math.ceil(len(group)/columns)
            sheet=Image.new('RGB',(columns*width,nrows*cell_h+30),'#15191f');draw=ImageDraw.Draw(sheet)
            draw.text((6,3),video_id+' | SOURCE ONLY',font=font,fill='white')
            for j,im in enumerate(group):
                x=(j%columns)*width;y=30+(j//columns)*cell_h
                sheet.paste(im,(x,y));r=records[offset+j]
                draw.text((x+5,y+im.height+2),f"frame={r['frame']} t={r['time_s']:.3f}s",font=font,fill='white')
            path=output/f'{video_id}_{offset//batch+1:02d}.jpg';sheet.save(path,quality=94);paths.append(str(path))
    metadata=dict(video_id=video_id,source=item['source'],source_sha256=item['sha256'],fps=fps,
                  width=item['width'],height=item['height'],frames=records,sheets=paths,
                  detector_outputs_used=False)
    (output/(video_id+'_evidence.json')).write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    return paths


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--video-id',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--start',type=float,default=0)
    parser.add_argument('--end',type=float)
    parser.add_argument('--step',type=float,default=1.)
    parser.add_argument('--times',help='Comma separated source seconds')
    parser.add_argument('--columns',type=int,default=4)
    parser.add_argument('--rows',type=int,default=4)
    parser.add_argument('--width',type=int,default=480)
    parser.add_argument('--crop',help='x1,y1,x2,y2, normalized or source pixels')
    parser.add_argument('--grid',action='store_true')
    args=parser.parse_args();cv2.setNumThreads(1)
    paths=export(args.manifest,args.video_id,args.output,start=args.start,end=args.end,step=args.step,
                 times=[float(x) for x in args.times.split(',')] if args.times else None,
                 columns=args.columns,rows=args.rows,width=args.width,
                 crop=[float(x) for x in args.crop.split(',')] if args.crop else None,grid=args.grid)
    print(json.dumps(paths,ensure_ascii=False))


if __name__=='__main__':main()
