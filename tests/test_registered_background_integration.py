"""Production selection, camera ordering and scene lifecycle; no neural models."""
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import flow_polygons
import registered_background
from bg_model import BackgroundModel
from flow_canvas import Text
from flow_filters import CleanFlow
from road_parts import RoadParts


class RegisteredBackgroundIntegrationTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    def fixture(self, directory):
        root = Path(directory)
        video = root / 'source.mp4'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 25., (192, 128))
        self.assertTrue(writer.isOpened())
        rng = np.random.default_rng(51)
        image = rng.integers(30, 220, (128, 192, 3), dtype=np.uint8)
        for _ in range(7):
            writer.write(image)
        writer.release()
        parts = [dict(name='left', points=[[0,0],[.5,0],[.5,1],[0,1]])]
        road = root / 'manual.json'
        road.write_text(json.dumps(dict(video=video.name, frame_size=[192,128], reviewed=True, parts=parts)))
        args = SimpleNamespace(profile='standard', road_mode='manual', road_annotation=str(road),
            parts_dir=directory, seconds=0., max_width=192, egomotion=1, cell=24, memory=.9,
            bg=1, bg_camera_mode='registered', outputs_set=set(), outputs='none', snapshot_times='',
            bg_diff_frac=.25, edges=0, include_frame_zero=1, video_id='source',
            predictions_jsonl=str(root/'predictions.jsonl'), velocity_source='farneback')
        return root, video, args, parts

    def instrumentation(self):
        context = {'frame': -1}
        events, instances = [], []
        transform = np.array([[1.,0.,1.],[0.,1.,0.]])

        class Guard:
            def __init__(self, fps):
                pass

            def update(self, gray):
                context['frame'] += 1
                index = context['frame']
                return index == 5, index != 2

        class Cleaner:
            def __init__(self, **kwargs):
                self.camera = SimpleNamespace(matrix=None)

            def update(self, flow, gray, previous):
                events.append(('cleaner', context['frame']))
                if context['frame'] == 2 and 'seed_before_invalid' in context:
                    context['seed_before_invalid']()
                # Set only inside update: an advance before update sees None.
                self.camera.matrix = transform.copy()
                shape = gray.shape
                return CleanFlow(np.zeros((*shape,2),np.float32), np.zeros(shape,np.float32),
                    np.zeros(shape,np.float32), np.zeros(shape,bool), np.ones(shape,np.float32))

        class Background(registered_background.RegisteredBackground):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.poses = {}
                instances.append(self)

            def advance_camera(self, matrix):
                events.append(('advance', context['frame']))
                np.testing.assert_array_equal(matrix, transform)
                return super().advance_camera(matrix)

            def reset(self):
                events.append(('reset', context['frame']))
                return super().reset()

            def update(self, *args, **kwargs):
                events.append(('background_update', context['frame']))
                return super().update(*args, **kwargs)

            def foreground(self, *args, **kwargs):
                events.append(('foreground', context['frame']))
                if context['frame'] == 2 and 'check_invalid_reference' in context:
                    context['check_invalid_reference'](self)
                self.poses[context['frame']] = self.reference_to_current
                return super().foreground(*args, **kwargs)

            def empty_cells(self, *args, **kwargs):
                events.append(('empty_cells', context['frame']))
                return super().empty_cells(*args, **kwargs)

        Background.test_context = context
        return Guard, Cleaner, Background, events, instances

    def test_cli_default_opt_in_and_unsupported_modes(self):
        for extra, expected in [([], 'fixed'), (['--bg_camera_mode','registered'], 'registered')]:
            with self.subTest(extra=extra), patch.object(sys,'argv',['flow_polygons.py','--video','source.mp4',*extra]), \
                    patch.object(flow_polygons,'process') as process, patch.object(flow_polygons,'Text'):
                flow_polygons.main()
                self.assertEqual(process.call_args.args[3].bg_camera_mode, expected)
        for extra in [['--velocity_source','yolo_tracks'], ['--egomotion','0']]:
            with self.subTest(reject=extra), patch.object(sys,'argv',
                    ['flow_polygons.py','--video','source.mp4','--bg_camera_mode','registered',*extra]), \
                    patch.object(flow_polygons,'process') as process, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    flow_polygons.main()
                self.assertEqual(raised.exception.code, 2)
                process.assert_not_called()

    def test_programmatic_invalid_modes_fail_before_video_or_neural_imports(self):
        for velocity, egomotion in [('yolo_tracks',1), ('farneback',0)]:
            args = SimpleNamespace(bg_camera_mode='registered',velocity_source=velocity,egomotion=egomotion)
            with self.subTest(velocity=velocity,egomotion=egomotion), \
                    patch.object(flow_polygons.cv2,'VideoCapture',side_effect=AssertionError('must reject before video')):
                with self.assertRaisesRegex(ValueError,'requires'):
                    flow_polygons.process('missing.mp4','unused','.',args,None)

    def test_factory_keeps_legacy_default_and_disabled_background(self):
        road = np.ones((32,48),bool)
        args = SimpleNamespace(bg=1,egomotion=0)
        model = flow_polygons.make_background(args,25.,road)
        self.assertIs(type(model),BackgroundModel)
        args.bg = 0
        self.assertIsNone(flow_polygons.make_background(args,25.,road))

    def test_valid_camera_advance_precedes_background_and_cut_resets_pose(self):
        with TemporaryDirectory() as directory:
            root, video, args, _ = self.fixture(directory)
            Guard,Cleaner,Background,events,instances = self.instrumentation()
            with patch.object(flow_polygons,'SceneGuard',Guard), patch.object(flow_polygons,'FlowCleaner',Cleaner), \
                    patch.object(registered_background,'RegisteredBackground',Background), \
                    contextlib.redirect_stdout(io.StringIO()):
                flow_polygons.process(str(video),str(root/'out'),'.',args,Text())
            self.assertEqual(len(instances),1)
            self.assertEqual([frame for event,frame in events if event=='advance'],[1,3,4,6])
            self.assertEqual([frame for event,frame in events if event=='background_update'],[1,3,4,6])
            for frame in [1,3,4,6]:
                self.assertLess(events.index(('cleaner',frame)),events.index(('advance',frame)))
                for event in ['background_update','foreground','empty_cells']:
                    if (event,frame) in events:
                        self.assertLess(events.index(('advance',frame)),events.index((event,frame)))
            for frame, dx in [(1,1.),(2,0.),(3,1.),(4,2.),(5,0.),(6,1.)]:
                np.testing.assert_array_equal(instances[0].poses[frame],[[1.,0.,dx],[0.,1.,0.],[0.,0.,1.]])
            metadata=json.loads((root/'out/run_settings/source.json').read_text())
            self.assertEqual(metadata['bg_camera_mode'],'registered')
            self.assertEqual(metadata['bg_camera_invalid_reanchors'],1)
            self.assertEqual(metadata['bg_camera_invalid_reanchor_frames'],[2])
            predictions=[json.loads(line) for line in Path(args.predictions_jsonl).read_text().splitlines()]
            self.assertEqual([r['frame'] for r in predictions],list(range(7)))

    def test_auto_scene_uses_factory_with_new_road_and_fresh_reference(self):
        with TemporaryDirectory() as directory:
            root,video,args,parts = self.fixture(directory)
            args.road_mode,args.road_annotation='auto',None
            first=RoadParts(parts,video.name,[192,128])
            second=RoadParts([dict(name='right',points=[[.5,0],[1,0],[1,1],[.5,1]])],video.name,[192,128])
            plans=[(0,first,{}),(5,second,{})]
            Guard,Cleaner,Background,events,instances=self.instrumentation()
            with patch.object(flow_polygons,'SceneGuard',Guard), patch.object(flow_polygons,'FlowCleaner',Cleaner), \
                    patch.object(flow_polygons,'scene_plans',return_value=plans), \
                    patch.object(registered_background,'RegisteredBackground',Background), \
                    contextlib.redirect_stdout(io.StringIO()):
                flow_polygons.process(str(video),str(root/'out'),'.',args,Text())
            self.assertEqual(len(instances),2)
            np.testing.assert_array_equal(instances[0].road,first.label_map(192,128)>=0)
            np.testing.assert_array_equal(instances[1].road,second.label_map(192,128)>=0)
            np.testing.assert_array_equal(instances[1].poses[5],np.eye(3))
            self.assertEqual(instances[1].poses[6][0,2],1.)

    def test_invalid_reanchor_discards_trained_background_old_ages_and_anchors(self):
        with TemporaryDirectory() as directory:
            root,video,args,_=self.fixture(directory)
            Guard,Cleaner,Background,events,instances=self.instrumentation()
            context=Background.test_context
            objects={}
            case=self
            original_holes=flow_polygons.HoleDetector
            original_occupancy=flow_polygons.ForegroundObjects
            original_confirmation=flow_polygons.FlowRegionConfirmation
            original_spatial=flow_polygons.SpatialSupport

            class Holes(original_holes):
                def __init__(self,*a,**kw):
                    super().__init__(*a,**kw);objects['holes']=self

            class Occupancy(original_occupancy):
                def __init__(self,*a,**kw):
                    super().__init__(*a,**kw);objects['occupancy']=self

                def update(self,*a,**kw):
                    if context['frame']==3:
                        case.assertEqual(self.last_t,2/25.)
                        case.assertFalse(self.age.any())
                        case.assertFalse(self.previous)
                    result=super().update(*a,**kw)
                    if context['frame']==2:
                        case.assertEqual(self.last_t,2/25.)
                    return result

            class Confirmation(original_confirmation):
                def __init__(self,*a,**kw):
                    super().__init__(*a,**kw);objects['confirmation']=self

            class Spatial(original_spatial):
                def __init__(self,*a,**kw):
                    super().__init__(*a,**kw);objects['spatial']=self

            def seed():
                model=instances[0];model.core.bg.fill(120.);model.core.cnt.fill(20.);model.core.var.fill(0.)
                model.core.ring.append((np.full((128,192),120.,np.float32),np.ones((128,192),bool)))
                model.invalidate_projection()
                holes=objects['holes'];holes.passes.fill(8);holes.hole_since.fill(0.);holes.still_since.fill(0.)
                holes.state.holes=[SimpleNamespace(id=999)];holes.t0=0.
                occ=objects['occupancy'];occ.age.fill(10.);occ.probability.fill(1.);occ.active.fill(True)
                occ.previous={999:{'mask':np.ones((128,192),bool)}};occ.last_t=1/25.
                objects['confirmation'].anchors[999]={'mask':np.ones((128,192),bool),'last_seen':1/25.}
                objects['spatial'].memory.states[999]=object()

            def verify(model):
                self.assertFalse(model.trusted().any())
                self.assertFalse(model.cnt.any());self.assertFalse(model.core.ring)
                hd=objects['holes'];self.assertFalse(hd.passes.any())
                self.assertFalse(np.isfinite(hd.hole_since).any());self.assertFalse(hd.state.holes)
                occ=objects['occupancy'];self.assertFalse(occ.age.any());self.assertFalse(occ.active.any())
                self.assertFalse(occ.probability.any());self.assertFalse(occ.previous);self.assertIsNone(occ.last_t)
                self.assertFalse(objects['confirmation'].anchors)
                self.assertFalse(objects['spatial'].memory.states)
                self.assertFalse(model.empty_cells(np.full((128,192),120,np.uint8),hd.cell,hd.gh,hd.gw).any())
                context['checked']=True

            context.update(seed_before_invalid=seed,check_invalid_reference=verify)
            with patch.object(flow_polygons,'SceneGuard',Guard),patch.object(flow_polygons,'FlowCleaner',Cleaner), \
                    patch.object(registered_background,'RegisteredBackground',Background), \
                    patch.object(flow_polygons,'HoleDetector',Holes),patch.object(flow_polygons,'ForegroundObjects',Occupancy), \
                    patch.object(flow_polygons,'FlowRegionConfirmation',Confirmation),patch.object(flow_polygons,'SpatialSupport',Spatial), \
                    contextlib.redirect_stdout(io.StringIO()):
                flow_polygons.process(str(video),str(root/'out'),'.',args,Text())
            self.assertTrue(context['checked'])
            predictions=[json.loads(line) for line in Path(args.predictions_jsonl).read_text().splitlines()]
            self.assertFalse(predictions[2]['incident'])
            self.assertEqual(predictions[2]['boxes_xyxy_norm'],[])


if __name__=='__main__':
    unittest.main()
