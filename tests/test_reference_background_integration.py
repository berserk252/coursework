"""Reference camera wiring and lifecycle, using tiny synthetic frames only."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import flow_polygons as flow
import flow_trace
import reference_background as reference
import run_manual_evaluation as batch
from bg_model import BackgroundModel
from flow_canvas import Text
from road_parts import RoadParts
import test_registered_background_integration as existing
import test_manual_evaluation_run as existing_batch


class ReferenceWiringTests(unittest.TestCase):
    def setUp(self):cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)

    def test_cli_reference_opt_in_preserves_fixed_legacy_defaults(self):
        for extra,mode in [([], 'fixed'),(['--bg_camera_mode','reference'],'reference')]:
            with patch.object(sys,'argv',['flow_polygons.py','--video','source.mp4',*extra]),patch.object(flow,'process') as process,patch.object(flow,'Text'):
                flow.main()
                args=process.call_args.args[3]
                self.assertEqual((args.bg_camera_mode,args.stop_confirmation),(mode,'legacy'))

    def test_reference_rejects_yolo_no_egomotion_or_disabled_bg_before_video(self):
        for changes in (dict(velocity_source='yolo_tracks'),dict(egomotion=0),dict(bg=0)):
            values=dict(bg_camera_mode='reference',velocity_source='farneback',egomotion=1,bg=1);values.update(changes)
            with self.subTest(changes=changes),patch.object(flow.cv2,'VideoCapture',side_effect=AssertionError('video opened')):
                with self.assertRaisesRegex(ValueError,'requires'):flow.process('missing','unused','.',SimpleNamespace(**values),None)

    def test_factory_passes_exact_labels_and_preserves_fixed_class(self):
        labels=np.full((48,64),-1,np.int16);labels[10:40,20:44]=3
        args=SimpleNamespace(bg=1,bg_camera_mode='reference',egomotion=1,velocity_source='farneback',bg_delay_s=2.)
        with flow.make_background(args,25.,labels>=0,labels) as model:
            self.assertIsInstance(model,reference.ReferenceRegisteredBackground)
            np.testing.assert_array_equal(model._camera_labels,labels)
            self.assertEqual(model.core.delay_n,10)
        args.bg_camera_mode='fixed';self.assertIs(type(flow.make_background(args,25.,labels>=0,labels)),BackgroundModel)
        args.bg_camera_mode='reference'
        with self.assertRaisesRegex(ValueError,'labels'):flow.make_background(args,25.,labels>=0)

    def test_trace_prefix_hashes_cover_all_four_runtime_modules(self):
        names=('reference_background.py','reference_camera_policy.py','camera_v3.py','reference_klt_base_v2.py')
        with TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source';source.write_bytes(b'fixture')
            writer=flow_trace.TraceWriter(root/'trace',source,25.,(48,64),1,[],1.)
            for name in names:
                self.assertIn(name,flow_trace.PREFIX_FILES)
                self.assertEqual(writer.header['prefix_sha256'][name],hashlib.sha256(Path(flow.__file__).with_name(name).read_bytes()).hexdigest())
            writer.close()

    def test_batch_reference_is_frozen_forwarded_and_resume_guarded(self):
        helper=existing_batch.ManualBatchTests();helper.setUp();self.addCleanup(helper.tearDown)
        options=dict(bg_camera_mode='reference',stop_confirmation='legacy')
        _,frozen=helper.frozen_fixture(methods=['optical_flow'],optical_options=options,threads=1)
        self.assertEqual(frozen['flow_options'],options)
        batch.verify_frozen(helper.out/'_run')
        command=batch.detector_command(helper.item,'optical_flow',helper.config,helper.out,helper.root,options)
        self.assertEqual(command[command.index('--bg_camera_mode')+1],'reference')
        self.assertEqual(command[command.index('--stop_confirmation')+1],'legacy')
        self.assertEqual(command[command.index('--debug_masks')+1],'1')
        yolo=batch.detector_command(helper.item,'yolo_vectors',helper.config,helper.out,helper.root,options)
        self.assertNotIn('--bg_camera_mode',yolo)
        self.assertNotIn('event.json',' '.join(command))
        with self.assertRaisesRegex(ValueError,'options differ'):
            batch.prepare(helper.runtime,helper.evaluation,helper.out,methods=['optical_flow'],threads_per_worker=1)
        self.assertEqual(batch.FLOW_DEFAULTS,dict(bg_camera_mode='fixed',stop_confirmation='legacy'))

    def instrument(self):
        guard,cleaner,old,events,_=existing.RegisteredBackgroundIntegrationTests().instrumentation();context=old.test_context;instances=[]
        class Background(reference.ReferenceRegisteredBackground):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs);self.core.step=1;self.poses={};self.read_sources={};instances.append(self)
            def advance_camera(self,matrix,gray,previous):
                events.append(('advance',context['frame']));return super().advance_camera(matrix,gray,previous)
            def update(self,*args,**kwargs):
                events.append(('background_update',context['frame']));return super().update(*args,**kwargs)
            def foreground(self,*args,**kwargs):
                events.append(('foreground',context['frame']));self.poses[context['frame']]=self.reference_to_current;self.read_sources[context['frame']]=self.source_reference
                return super().foreground(*args,**kwargs)
            def empty_cells(self,*args,**kwargs):
                events.append(('empty_cells',context['frame']));return super().empty_cells(*args,**kwargs)
            def close(self):
                events.append(('close',context['frame']));return super().close()
        return guard,cleaner,Background,events,instances

    def run_fixture(self,automatic=False):
        temporary=TemporaryDirectory();self.addCleanup(temporary.cleanup)
        root,video,args,parts=existing.RegisteredBackgroundIntegrationTests().fixture(temporary.name);args.bg_camera_mode='reference'
        guard,cleaner,background,events,instances=self.instrument()
        first=RoadParts(parts,video.name,[192,128]);second=RoadParts([dict(name='right',points=[[.5,0],[1,0],[1,1],[.5,1]])],video.name,[192,128])
        if automatic:args.road_mode,args.road_annotation='auto',None
        accepted=dict(accepted=True,reason='synthetic_wiring_fixture',output_matrix=[[1.,0.,7.],[0.,1.,1.],[0.,0.,1.]])
        with patch.object(flow,'SceneGuard',guard),patch.object(flow,'FlowCleaner',cleaner),patch.object(reference,'ReferenceRegisteredBackground',background),patch.object(reference,'estimate_camera',return_value=accepted),patch.object(flow,'scene_plans',return_value=[(0,first,{}),(5,second,{})]),contextlib.redirect_stdout(io.StringIO()):
            flow.process(str(video),str(root/'out'),'.',args,Text())
        return root,args,events,instances

    def test_accepted_camera_precedes_first_bg_reads_and_recovers_after_invalid_and_cut(self):
        root,args,events,instances=self.run_fixture();self.assertEqual(len(instances),1);model=instances[0]
        self.assertEqual([f for event,f in events if event=='advance'],[1,3,4,6])
        for frame in [1,3,4,6]:
            for kind in ('foreground','empty_cells','background_update'):
                if (kind,frame) in events:self.assertLess(events.index(('advance',frame)),events.index((kind,frame)))
            self.assertEqual(model.poses[frame][0,2],7.)
        for frame in (2,5):
            np.testing.assert_array_equal(model.poses[frame],np.eye(3));self.assertIsNone(model.read_sources[frame])
        self.assertIsNone(model._camera_executor)
        metadata=json.loads((root/'out/run_settings/source.json').read_text())
        self.assertEqual(metadata['bg_camera_reference']['mode'],'source_reference_klt')
        self.assertEqual(metadata['bg_camera_invalid_reanchor_frames'],[2])
        self.assertEqual(len(Path(args.predictions_jsonl).read_text().splitlines()),7)

    def test_automatic_cut_closes_old_executor_before_replacement_and_finish_closes_new(self):
        _,_,events,instances=self.run_fixture(automatic=True)
        self.assertEqual(len(instances),2)
        self.assertEqual([frame for event,frame in events if event=='close'],[5,6])
        for model in instances:self.assertIsNone(model._camera_executor)
        self.assertIsNone(instances[1].read_sources[5]);self.assertIsNotNone(instances[1].read_sources[6])
        self.assertFalse(np.array_equal(instances[0].road,instances[1].road))

    def test_close_helper_keeps_existing_models_and_none_compatible(self):
        flow.close_background(None);flow.close_background(BackgroundModel(25.,np.ones((8,8),bool)))
        calls=[];flow.close_background(SimpleNamespace(close=lambda:calls.append('closed')))
        self.assertEqual(calls,['closed'])

if __name__=='__main__':unittest.main()
