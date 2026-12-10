"""Fresh opt-in lifecycle and post-spatial validation, without neural models."""
import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import flow_polygons
from flow_canvas import Text
from flow_filters import CleanFlow
from flow_holes import Hole
from foreground_objects import FlowRegionConfirmation
from spatial_support import SpatialSupport
from stationary_confirmation import CurrentStationaryConfirmationV2


class StopConfirmationIntegrationTests(unittest.TestCase):
    def setUp(self):cv2.setNumThreads(1)

    def test_cli_default_opt_in_and_rejection_before_video_or_model(self):
        for extra,mode in [([], 'legacy'),(['--stop_confirmation','fresh'],'fresh')]:
            with patch.object(sys,'argv',['flow_polygons.py','--video','missing.mp4',*extra]), \
                    patch.object(flow_polygons,'process') as process,patch.object(flow_polygons,'Text'):
                flow_polygons.main()
                self.assertEqual(process.call_args.args[3].stop_confirmation,mode)
        for extra in [['--velocity_source','yolo_tracks'],['--bg','0']]:
            with patch.object(sys,'argv',['flow_polygons.py','--video','missing.mp4',
                    '--stop_confirmation','fresh',*extra]),patch.object(flow_polygons,'process') as process, \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):flow_polygons.main()
                process.assert_not_called()
        args=SimpleNamespace(stop_confirmation='fresh',velocity_source='yolo_tracks')
        with patch.object(flow_polygons.cv2,'VideoCapture',side_effect=AssertionError('must reject first')):
            with self.assertRaisesRegex(ValueError,'requires'):flow_polygons.process('missing','unused','.',args,None)

    def test_factory_uses_actual_occupancy_fps_and_candidate_duration(self):
        occupancy=SimpleNamespace(fps=50.,confirm_s=1.6)
        legacy=flow_polygons.make_confirmation(SimpleNamespace(incident_s=4.),occupancy)
        self.assertIs(type(legacy),FlowRegionConfirmation)
        fresh=flow_polygons.make_confirmation(SimpleNamespace(incident_s=4.,stop_confirmation='fresh'),occupancy)
        self.assertIsInstance(fresh,CurrentStationaryConfirmationV2)
        self.assertEqual((fresh.fps,fresh.candidate_s),(50.,1.6))

    def crop_fixture(self):
        shape=(48,64);mask=np.zeros(shape,bool);mask[12:36,20:44]=True
        known=np.ones(shape,bool);labels=np.zeros(shape,np.int8);grid=np.ones((6,8),bool)
        hole=Hole(id=2000001,part=0,cells=grid,core=grid,polygons=[],mask=mask,
            area_px=int(mask.sum()),idle_s=2.,age_s=12.,observed_s=12.,v_in=0.,
            bg_valid=True,bg_diff=1.,bg_coverage=1.,kind='flow_gap')
        gate=CurrentStationaryConfirmationV2(4.,fps=25.,candidate_s=2.)
        return shape,mask,known,labels,hole,gate

    def through_actual_spatial_crop(self,hole,mask,known,labels,crop):
        support=SpatialSupport(mask.shape)
        with patch.object(support.memory,'update',side_effect=lambda actors,*unused:[(actors[0],actors[0]['mask'],'tracked')]), \
                patch('spatial_support.appearance_bounded',return_value=crop):
            return support.update([hole],np.zeros(mask.shape,np.uint8),np.zeros(mask.shape,np.float32),
                4.2,known=known,foreground=mask,pixel_age=np.full(mask.shape,5.8),scene_id=0)

    def test_spatial_crop_selecting_moving_minority_is_hidden_whole(self):
        shape,mask,known,labels,hole,gate=self.crop_fixture()
        quiet=np.zeros(shape,bool);quiet[12:36,20:34]=True
        moving=mask&~quiet
        for frame in range(106):gate.observe_stop_evidence(quiet=mask,known=known,moving=moving,
            t=frame/25.,dt=.04,frame_index=frame)
        self.assertTrue(gate._support(mask,known)['candidate_duration_supported'])
        cropped=self.through_actual_spatial_crop(hole,mask,known,labels,moving)
        self.assertEqual(len(cropped),1)
        self.assertAlmostEqual(cropped[0].idle_s,5.8)  # unchanged spatial code uses legacy age
        self.assertFalse(gate.finalize_visible_regions(cropped,known))

    def test_cropped_idle_is_two_fresh_seconds_instead_of_legacy_5point8(self):
        shape,mask,known,labels,hole,gate=self.crop_fixture()
        for frame in range(51):gate.observe_stop_evidence(quiet=mask,known=known,moving=np.zeros(shape,bool),
            t=frame/25.,dt=.04,frame_index=frame)
        crop=np.zeros(shape,bool);crop[12:36,20:34]=True
        cropped=self.through_actual_spatial_crop(hole,mask,known,labels,crop)
        self.assertAlmostEqual(cropped[0].idle_s,5.8)
        final=gate.finalize_visible_regions(cropped,known)
        self.assertEqual(len(final),1)
        self.assertAlmostEqual(final[0].idle_s,2.)
        self.assertEqual(final[0].age_s,12.)
        np.testing.assert_array_equal(final[0].mask,crop)

    def test_process_order_50fps_and_invalid_cut_reset(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);video=root/'source.mp4'
            writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),50.,(192,128))
            self.assertTrue(writer.isOpened())
            image=np.random.default_rng(9).integers(20,220,(128,192,3),dtype=np.uint8)
            for _ in range(7):writer.write(image)
            writer.release()
            road=root/'road.json';road.write_text(json.dumps(dict(video=video.name,frame_size=[192,128],reviewed=True,
                parts=[dict(name='road',points=[[0,0],[1,0],[1,1],[0,1]])])))
            args=SimpleNamespace(profile='standard',road_mode='manual',road_annotation=str(road),
                parts_dir=directory,seconds=0.,max_width=192,egomotion=1,cell=24,memory=.9,
                bg=1,bg_camera_mode='fixed',stop_confirmation='fresh',outputs_set=set(),outputs='none',snapshot_times='',
                bg_diff_frac=.25,edges=0,include_frame_zero=1,video_id='source',
                predictions_jsonl=str(root/'predictions.jsonl'),velocity_source='farneback')
            events=[];context={'frame':-1};case=self
            class Guard:
                def __init__(self,fps):case.assertEqual(fps,50.)
                def update(self,gray):
                    context['frame']+=1
                    return context['frame']==5,context['frame']!=2
            class Cleaner:
                def __init__(self,**kwargs):pass
                def update(self,flow,gray,previous):
                    shape=gray.shape
                    return CleanFlow(np.zeros((*shape,2),np.float32),np.zeros(shape,np.float32),
                        np.zeros(shape,np.float32),np.zeros(shape,bool),np.ones(shape,np.float32))
            class Occupancy(flow_polygons.ForegroundObjects):
                def update(self,*args,**kwargs):
                    events.append(('objects',context['frame']))
                    return super().update(*args,**kwargs)
            class Confirmation(CurrentStationaryConfirmationV2):
                def observe_stop_evidence(self,**kwargs):
                    events.append(('observe',context['frame']))
                    case.assertAlmostEqual(kwargs['dt'],.02)
                    result=super().observe_stop_evidence(**kwargs)
                    if context['frame'] in [2,5]:
                        case.assertFalse(self.stop_age.any());case.assertFalse(self.anchors)
                    if context['frame'] in [1,4]:
                        self.stop_age.fill(4.);self.previous_quiet.fill(True)
                        self.anchors[2000001]={'mask':np.ones(self.stop_age.shape,bool),'last_seen':kwargs['t']}
                    return result
                def update(self,*args,**kwargs):
                    events.append(('confirmation',context['frame']))
                    case.assertEqual(self.observed_t,context['frame']/50.)
                    return super().update(*args,**kwargs)
                def finalize_visible_regions(self,*args,**kwargs):
                    events.append(('terminal',context['frame']))
                    return super().finalize_visible_regions(*args,**kwargs)
            class Spatial(flow_polygons.SpatialSupport):
                def update(self,*args,**kwargs):
                    events.append(('spatial',context['frame']))
                    return super().update(*args,**kwargs)
            with patch.object(flow_polygons,'SceneGuard',Guard),patch.object(flow_polygons,'FlowCleaner',Cleaner), \
                    patch.object(flow_polygons,'ForegroundObjects',Occupancy), \
                    patch('stationary_confirmation.CurrentStationaryConfirmationV2',Confirmation), \
                    patch.object(flow_polygons,'SpatialSupport',Spatial),contextlib.redirect_stdout(io.StringIO()):
                flow_polygons.process(str(video),str(root/'out'),'.',args,Text())
            for frame in range(1,7):
                self.assertLess(events.index(('objects',frame)),events.index(('observe',frame)))
            for frame in [1,3,4,6]:
                for left,right in [('observe','confirmation'),('confirmation','spatial'),('spatial','terminal')]:
                    self.assertLess(events.index((left,frame)),events.index((right,frame)))
            metadata=json.loads((root/'out/run_settings/source.json').read_text())
            self.assertEqual(metadata['stop_confirmation'],'fresh')
            self.assertIn('fresh consecutive',metadata['stop_clock_semantics'])
            self.assertEqual(len(Path(args.predictions_jsonl).read_text().splitlines()),7)


if __name__=='__main__':unittest.main()
