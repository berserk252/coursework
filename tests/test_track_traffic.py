import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import track_traffic
from vehicle_tracker import Vehicle,MotionState


class FakeCapture:
    def __init__(self,*args):self.index=0;self.released=False
    def isOpened(self):return True
    def get(self,prop):return {3:80,4:60,5:10,7:6}[prop]
    def set(self,prop,value):self.index=int(value)
    def read(self):
        if self.index>=6:return False,None
        self.index+=1
        return True,np.full((60,80,3),80,np.uint8)
    def release(self):self.released=True


class FakeRoad:
    def label_map(self,w,h):return np.zeros((h,w),np.int32)
    def save(self,path):Path(path).write_text('{}\n')
    def __len__(self):return 1


class FakeGuard:
    def __init__(self,*args):self.index=0
    def update(self,gray):
        self.index+=1
        return self.index==3,self.index!=3


class FakeTracker:
    def __init__(self,*args,**kwargs):self.resets=0;self.updates=[]
    def reset(self):self.resets+=1
    def metadata(self):return {}
    def update(self,frame,t,*args,**kwargs):
        self.updates.append(t)
        return [],True


class TrackTrafficTests(unittest.TestCase):
    def test_vehicle_outside_automatic_road_has_full_frame_background_evidence(self):
        class PartialRoad(FakeRoad):
            def label_map(self,w,h):
                labels=np.full((h,w),-1,np.int32);labels[:,:20]=0
                return labels
        class Capture(FakeCapture):
            def get(self,prop):return {3:80,4:60,5:4,7:24}[prop]
            def read(self):
                if self.index>=24:return False,None
                image=np.full((60,80,3),80,np.uint8)
                if self.index>=10:image[20:40,40:60]=180
                self.index+=1
                return True,image
        class Tracker(FakeTracker):
            def update(self,frame,t,*args,**kwargs):
                if t<2.5:return [],True
                motion=MotionState(state='stationary',stop_s=8.,prior_motion=True)
                return [Vehicle(1,np.array([40,20,60,40]),'car',.9,None,motion,t,'test',part=-1)],True
        class Guard:
            def __init__(self,*args):pass
            def update(self,gray):return False,True
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);video=root/'source.mp4';video.write_bytes(b'test provenance')
            out=root/'result'
            with (patch.object(track_traffic.cv2,'VideoCapture',Capture),
                  patch.object(track_traffic,'VehicleTracker',Tracker),
                  patch.object(track_traffic,'SceneGuard',Guard),
                  patch.object(track_traffic,'infer_road',return_value=(PartialRoad(),{})),
                  contextlib.redirect_stdout(io.StringIO())):
                track_traffic.main(['--video',str(video),'--out_dir',str(out),'--no_video',
                                    '--snapshot_times','','--bg_delay_s','.5','--bg_min_s','.5'])
            summary=json.loads((out/'summary.json').read_text())
            self.assertEqual(summary['background_domain'],'full_frame')
            self.assertGreater(summary['incident_candidate_frames'],0)
            with (out/'tracks.csv').open() as source:rows=list(csv.DictReader(source))
            self.assertTrue(all(row['part']=='0' for row in rows))
            self.assertTrue(any(row['incident_candidate']=='1' and float(row['background_known_fraction'])>=.5 for row in rows))
            self.assertEqual(json.loads((out/'provenance.json').read_text())['background_domain'],'full_frame')

    def test_all_frames_written_and_invalid_cut_resets_before_next_measurement(self):
        tracker=FakeTracker()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);video=root/'source.mp4';video.write_bytes(b'test provenance')
            out=root/'result'
            with (patch.object(track_traffic.cv2,'VideoCapture',FakeCapture),
                  patch.object(track_traffic,'VehicleTracker',return_value=tracker),
                  patch.object(track_traffic,'SceneGuard',FakeGuard),
                  patch.object(track_traffic,'infer_road',return_value=(FakeRoad(),{'offline_lookahead':True})),
                  contextlib.redirect_stdout(io.StringIO())):
                track_traffic.main(['--video',str(video),'--out_dir',str(out),'--no_video',
                                    '--snapshot_times','','--bg_delay_s','.25','--bg_min_s','1',
                                    '--road_seconds','2','--incident_s','4'])
            summary=json.loads((out/'summary.json').read_text())
            with (out/'incidents.csv').open() as source:rows=list(csv.DictReader(source))
            self.assertEqual(summary['frames'],6)
            self.assertEqual(summary['source_total_frames'],6)
            self.assertTrue(summary['full_source_run'])
            self.assertEqual(summary['parameters']['incident_s'],4.)
            self.assertEqual(summary['parameters']['road_seconds'],2.)
            self.assertEqual(summary['cuts'],1)
            self.assertEqual(tracker.resets,1)
            self.assertEqual(len(rows),6)
            self.assertEqual(rows[2]['cut'],'1')
            self.assertEqual(rows[2]['valid'],'0')
            self.assertEqual(rows[2]['background_samples'],'0')
            self.assertEqual(rows[2]['scene_elapsed_s'],'0.000')
            self.assertEqual(rows[3]['background_samples'],'1')
            self.assertEqual(rows[3]['scene_id'],'1')
            self.assertFalse((out/'tracking.mp4').exists())
            self.assertEqual(len(json.loads((out/'provenance.json').read_text())['source']['sha256']),64)


if __name__=='__main__':unittest.main()
