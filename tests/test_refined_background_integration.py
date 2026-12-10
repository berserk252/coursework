"""Refined opt-in CLI, current manual parts and registered scene lifecycle."""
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
import refined_background
from flow_canvas import Text
from road_parts import RoadParts
from stationary_confirmation import CurrentStationaryConfirmationV2
import test_registered_background_integration as registered_helpers


class RefinedBackgroundIntegrationTests(unittest.TestCase):
    def setUp(self):cv2.setNumThreads(1)

    def test_cli_defaults_and_refined_fresh_combo(self):
        for extra,camera,stop in [([], 'fixed','legacy'),
                (['--bg_camera_mode','refined'],'refined','legacy'),
                (['--bg_camera_mode','refined','--stop_confirmation','fresh'],'refined','fresh')]:
            with self.subTest(extra=extra),patch.object(sys,'argv',['flow_polygons.py','--video','missing.mp4',*extra]), \
                    patch.object(flow_polygons,'process') as process,patch.object(flow_polygons,'Text'):
                flow_polygons.main();args=process.call_args.args[3]
                self.assertEqual((args.bg_camera_mode,args.stop_confirmation),(camera,stop))
        for extra in [['--velocity_source','yolo_tracks'],['--egomotion','0'],['--bg','0']]:
            with self.subTest(extra=extra),patch.object(sys,'argv',
                    ['flow_polygons.py','--video','missing.mp4','--bg_camera_mode','refined',*extra]), \
                    patch.object(flow_polygons,'process') as process,contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):flow_polygons.main()
                process.assert_not_called()

    def test_programmatic_guards_and_factory_preserve_actual_parts(self):
        for settings in [dict(velocity_source='yolo_tracks'),dict(egomotion=0),dict(bg=0)]:
            args=SimpleNamespace(**dict(dict(bg_camera_mode='refined',velocity_source='farneback',egomotion=1,bg=1),**settings))
            with patch.object(flow_polygons.cv2,'VideoCapture',side_effect=AssertionError('reject before video')):
                with self.assertRaisesRegex(ValueError,'requires'):
                    flow_polygons.process('missing.mp4','unused','.',args,None)
        labels=np.zeros((64,96),np.int32);labels[:,48:]=1;road=labels>=0
        args=SimpleNamespace(bg_camera_mode='refined',velocity_source='farneback',egomotion=1,bg=1,stop_confirmation='fresh',incident_s=4.)
        model=flow_polygons.make_background(args,50.,road,labels)
        self.assertIs(type(model),refined_background.RefinedBackground)
        np.testing.assert_array_equal(model.parts,labels)
        with self.assertRaisesRegex(ValueError,'labels'):flow_polygons.make_background(args,50.,road)
        confirmation=flow_polygons.make_confirmation(args,SimpleNamespace(fps=50.,confirm_s=1.6))
        self.assertIsInstance(confirmation,CurrentStationaryConfirmationV2)
        self.assertEqual((confirmation.fps,confirmation.candidate_s),(50.,1.6))

    def test_refined_fresh_uses_registered_invalid_cut_and_camera_order(self):
        helper=registered_helpers.RegisteredBackgroundIntegrationTests()
        with TemporaryDirectory() as directory:
            root,video,args,_=helper.fixture(directory);args.bg_camera_mode='refined';args.stop_confirmation='fresh'
            Guard,Cleaner,OldBackground,events,_=helper.instrumentation();context=OldBackground.test_context
            instances=[]
            class Background(refined_background.RefinedBackground):
                def __init__(self,*a,**kw):super().__init__(*a,**kw);self.poses={};instances.append(self)
                def advance_camera(self,matrix):events.append(('advance',context['frame']));return super().advance_camera(matrix)
                def reset(self):events.append(('reset',context['frame']));return super().reset()
                def update(self,*a,**kw):events.append(('background_update',context['frame']));return super().update(*a,**kw)
                def foreground(self,*a,**kw):
                    events.append(('foreground',context['frame']));self.poses[context['frame']]=self.reference_to_current
                    return super().foreground(*a,**kw)
                def empty_cells(self,*a,**kw):events.append(('empty_cells',context['frame']));return super().empty_cells(*a,**kw)
            with patch.object(flow_polygons,'SceneGuard',Guard),patch.object(flow_polygons,'FlowCleaner',Cleaner), \
                    patch.object(refined_background,'RefinedBackground',Background),contextlib.redirect_stdout(io.StringIO()):
                flow_polygons.process(str(video),str(root/'out'),'.',args,Text())
            self.assertEqual(len(instances),1);model=instances[0]
            np.testing.assert_array_equal(model.parts,RoadParts.load(args.road_annotation).label_map(192,128))
            self.assertEqual([f for name,f in events if name=='advance'],[1,3,4,6])
            self.assertEqual([f for name,f in events if name=='background_update'],[1,3,4,6])
            for frame in [1,3,4,6]:
                self.assertLess(events.index(('cleaner',frame)),events.index(('advance',frame)))
                for name in ['background_update','foreground','empty_cells']:
                    if (name,frame) in events:self.assertLess(events.index(('advance',frame)),events.index((name,frame)))
            for frame,dx in [(1,1.),(2,0.),(3,1.),(4,2.),(5,0.),(6,1.)]:
                np.testing.assert_array_equal(model.poses[frame],[[1.,0.,dx],[0.,1.,0.],[0.,0.,1.]])
            self.assertGreaterEqual(model.refinement_resets,2);self.assertIsNone(model.last_refinement)
            metadata=json.loads((root/'out/run_settings/source.json').read_text())
            self.assertEqual((metadata['bg_camera_mode'],metadata['stop_confirmation']),('refined','fresh'))
            self.assertEqual(metadata['bg_camera_invalid_reanchor_frames'],[2])
            self.assertEqual(metadata['bg_camera_refinement']['version'],'causal_native_foreground_safe3_v3')
            rows=[json.loads(x) for x in Path(args.predictions_jsonl).read_text().splitlines()]
            self.assertEqual([x['frame'] for x in rows],list(range(7)))
            self.assertFalse(rows[2]['incident'])

if __name__=='__main__':unittest.main()
