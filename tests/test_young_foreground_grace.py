"""Causal young-grace behavior; real Farneback on small synthetic patterns."""
import unittest
import cv2
import numpy as np
from foreground_objects import ForegroundObjects, stable_output_regions
from flow_filters import FlowCleaner

class YoungForegroundGraceTest(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
        self.shape=(96,128);self.known=np.ones(self.shape,bool);self.labels=np.zeros(self.shape,np.int16)
        self.bg=np.full(self.shape,80,np.float32);self.mask=np.zeros(self.shape,bool);self.mask[26:68,40:90]=True
        self.gray=np.full(self.shape,80,np.uint8);self.gray[self.mask]=170;self.gray[32:38,44:84]=230;self.gray[45:53,47:83]=35;self.gray[59:63,47:86]=220
    def run_frames(self,fps,frames,enabled=True):
        fo=ForegroundObjects(self.shape,fps,refine_young_grace=enabled);objects=orange=0
        for i,(gray,fg,moving) in enumerate(frames):
            found=fo.update(gray,self.bg,fg,moving,self.labels,i/fps,8,12,16,known=self.known)
            objects+=bool(found);orange+=bool(stable_output_regions(found,fo.confirm_s))
        return fo,objects,orange
    def noise_case(self,fps):
        first=round(1.4*fps);period=round(1.52*fps)
        def frames():
            for i in range(round(10*fps)):
                yield self.gray,self.mask,self.mask if i>=first and (i-first)%period==0 else np.zeros(self.shape,bool)
        _,old,_=self.run_frames(fps,frames(),False);_,_,new=self.run_frames(fps,frames(),True)
        self.assertEqual(old,0);self.assertGreater(new,0)
    def test_single_frame_noise_25fps_allows_stationary_maturity(self):self.noise_case(25.)
    def test_single_frame_noise_30fps_allows_stationary_maturity(self):self.noise_case(30.)
    def test_continuous_motion_never_matures(self):
        for enabled in (True,False):
            _,n,_=self.run_frames(25.,((self.gray,self.mask,self.mask) for _ in range(200)),enabled)
            self.assertEqual(n,0)
    def test_point4s_motion_plus_hold_resets_young_age(self):
        for enabled in (True,False):
            fo,_,_=self.run_frames(25.,((self.gray,self.mask,self.mask if 35<=i<45 else np.zeros(self.shape,bool)) for i in range(53)),enabled)
            self.assertLess(float(np.median(fo.age[self.mask])),.1)
    def test_two_frame_motion_does_not_receive_single_frame_noise_grace(self):
        fo,_,_=self.run_frames(25.,((self.gray,self.mask,self.mask if 35<=i<37 else np.zeros(self.shape,bool)) for i in range(44)))
        self.assertLess(float(np.median(fo.age[self.mask])),.01)
    def draw(self,gray,mask,x,y,flipped=False):
        x=int(x);y=int(y);w,h=30,20
        if x+w<=0 or x>=self.shape[1] or y+h<=0 or y>=self.shape[0]:return
        patch=np.full((h,w),200 if flipped else 170,np.uint8);patch[3:8,3:27]=35;patch[11:16,5:24]=230;patch[:,::7]=115
        x0,x1=max(0,x),min(self.shape[1],x+w);y0,y1=max(0,y),min(self.shape[0],y+h)
        gray[y0:y1,x0:x1]=patch[y0-y:y1-y,x0-x:x1-x];mask[y0:y1,x0:x1]=True
    def physical(self,kind,n):
        cleaner=FlowCleaner(egomotion=False,road_mask=False);previous=None
        for i in range(n):
            gray=np.full(self.shape,80,np.uint8);fg=np.zeros(self.shape,bool)
            if kind=='translate':self.draw(gray,fg,-32+(2*i)%200,35)
            elif kind=='crossing':self.draw(gray,fg,-32+(2*i)%200,35);self.draw(gray,fg,130-(2*i)%200,44,True)
            else:self.draw(gray,fg,min(45,-32+2*i),35)
            if previous is None:moving=np.zeros(self.shape,bool)
            else:
                flow=cv2.calcOpticalFlowFarneback(previous,gray,None,.5,3,15,3,5,1.2,0)
                moving=cleaner.update(flow,gray,previous).moving
            yield gray,fg,moving;previous=gray
    def test_actual_farneback_translating_body_no_false_orange(self):
        _,_,orange=self.run_frames(25.,self.physical('translate',220));self.assertEqual(orange,0)
    def test_actual_farneback_crossing_bodies_no_false_orange(self):
        _,_,orange=self.run_frames(30.,self.physical('crossing',250));self.assertEqual(orange,0)
    def test_actual_farneback_moving_then_stopped_body_kept(self):
        _,_,orange=self.run_frames(25.,self.physical('stop',260));self.assertGreater(orange,0)
