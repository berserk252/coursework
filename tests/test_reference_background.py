import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','CV_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys
sys.dont_write_bytecode=True
import ast
import hashlib
import importlib.abc
import json
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock, patch


class NoNeural(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'torch','torchvision','ultralytics','vehicle_tracker','yolo_velocity_source'}:
            raise ImportError('No neural module in portable adapter tests: '+fullname)


_guard=NoNeural()
sys.meta_path.insert(0,_guard)
import cv2
import numpy as np
import reference_background as adapter
from reference_background import ReferenceRegisteredBackground
from reference_camera_policy import POLICY
sys.meta_path.remove(_guard)

cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
HERE=Path(adapter.__file__).resolve().parent
RNG_EVIDENCE={}
CALLER_BUDGET_EVIDENCE={}


def translation(x,y=0):
    return np.array([[1.,0.,x],[0.,1.,y],[0.,0.,1.]])


def decision(accepted,matrix=None):
    return dict(accepted=accepted,reason='test_accepted' if accepted else 'test_rejected',
                output_matrix=np.asarray(matrix).tolist() if accepted else None)


def real_fixture():
    reference=cv2.GaussianBlur(np.random.default_rng(934217).integers(0,256,(360,640),np.uint8),(3,3),.7)
    labels=np.full(reference.shape,-1,np.int8);labels[190:335,220:430]=0
    truth=translation(2.5,-1.5);prior=truth.copy();prior[:2,2]+=[1.6,-1.3]
    current=cv2.warpAffine(reference,truth[:2],(640,360),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    return reference,current,labels,truth,prior


class ReferenceBackgroundTests(unittest.TestCase):
    def setUp(self):
        self.labels=np.full((48,64),-1,np.int16);self.labels[10:40,20:44]=0
        self.previous=np.full(self.labels.shape,17,np.uint8)
        self.current=np.full(self.labels.shape,203,np.uint8)

    def model(self,fps=5.,labels=None):
        labels=self.labels if labels is None else labels
        model=ReferenceRegisteredBackground(fps,labels>=0,labels=labels)
        self.addCleanup(model.close)
        return model

    def test_frozen_solver_ast_bytes_and_literal_policy_are_exact(self):
        expected={'camera_v3.py':'620b635a8e36baf00d50904ebf09a0656f7f37021a2e0b7cfa587c512dec9fed',
                  'reference_klt_base_v2.py':'23ad3abd46facdf29693fd10192cc113a2e3c02626f77d0be738598a76b1b718',
                  'reference_camera_policy.py':'f79ee92586f9b3a32af223a41cbe31e198e5908f87f813c39f2bf4ad56e0105e'}
        for name,digest in expected.items():
            self.assertEqual(hashlib.sha256((HERE/name).read_bytes()).hexdigest(),digest)
        self.assertEqual(POLICY['photometric']['minimum_relative_gain'],.1)
        for name in ('reference_background.py','reference_camera_policy.py','camera_v3.py','reference_klt_base_v2.py'):
            tree=ast.parse((HERE/name).read_text())
            imported={node.module for node in ast.walk(tree) if isinstance(node,ast.ImportFrom)}
            imported|={alias.name for node in ast.walk(tree) if isinstance(node,ast.Import) for alias in node.names}
            self.assertFalse(imported&{'json','pathlib','sys','os','importlib'})

    def test_accepted_pose_is_absolute_off_main_before_bg_reads_and_preserves_caller_budget(self):
        cv2.setNumThreads(2);self.addCleanup(cv2.setNumThreads,1)
        model=self.model();seen=[];main=threading.get_ident()
        self.assertEqual(cv2.getNumThreads(),2)
        def solve(reference,current,labels,prior,policy):
            seen.append(dict(thread=threading.get_ident(),prior=prior.copy(),opencl=cv2.ocl.useOpenCL(),cv_threads=cv2.getNumThreads()))
            return decision(True,translation(7.,1.))
        with patch.object(adapter,'estimate_camera',side_effect=solve):
            result=model.advance_camera(translation(2.),self.current,self.previous)
        np.testing.assert_array_equal(result,translation(7.,1.))
        np.testing.assert_array_equal(seen[0]['prior'],translation(2.))
        self.assertNotEqual(seen[0]['thread'],main);self.assertFalse(seen[0]['opencl'])
        self.assertEqual(seen[0]['cv_threads'],2)
        self.assertEqual(cv2.getNumThreads(),2)
        self.assertEqual(model.reference_camera_metadata()['opencv_threads'],2)
        CALLER_BUDGET_EVIDENCE.update(status='PASS',requested_opencv_threads=2,
            worker_actual_opencv_threads=seen[0]['cv_threads'],main_actual_after_result=cv2.getNumThreads(),
            metadata_actual_opencv_threads=model.reference_camera_metadata()['opencv_threads'],
            runtime_changes_global_thread_budget=False,cleanup_restores_test_budget=1)
        self.assertTrue(model.camera_diagnostic['accepted'])
        _=model.bg
        np.testing.assert_array_equal(model.reference_to_current,result)

    def test_rejection_keeps_composed_prediction_without_identity_fallback(self):
        model=self.model();model.set_reference_to_current(translation(7.,1.))
        with patch.object(adapter,'estimate_camera',return_value=decision(False)) as solve:
            result=model.advance_camera(translation(3.,2.),self.current,self.previous)
        np.testing.assert_array_equal(result,translation(10.,3.))
        np.testing.assert_array_equal(solve.call_args.args[3],translation(10.,3.))
        self.assertFalse(model.camera_diagnostic['accepted'])

    def test_sampling_cadence_follows_prospective_bg_update(self):
        model=self.model(fps=25.);seen=[]
        def solve(*args):seen.append(model.core.i);return decision(False)
        with patch.object(adapter,'estimate_camera',side_effect=solve):
            for frame in range(1,11):
                model.advance_camera(translation(1.),self.current,self.previous)
                self.assertEqual(model.camera_diagnostic['attempted'],frame%model.core.step==0)
                model.update(self.current,np.ones_like(self.labels,bool),np.zeros_like(self.labels,bool))
        self.assertEqual(seen,[4,9])
        np.testing.assert_array_equal(model.reference_to_current,translation(10.))

    def test_public_and_direct_core_reset_allow_accepted_pose_in_new_reference_epoch(self):
        for direct in (False,True):
            model=self.model();references=[];priors=[]
            def solve(reference,current,labels,prior,policy):
                references.append(reference.copy());priors.append(prior.copy())
                return decision(True,translation(8. if len(references)==1 else 4.))
            with self.subTest(direct=direct),patch.object(adapter,'estimate_camera',side_effect=solve):
                model.advance_camera(translation(8.),self.current,self.previous)
                model.core.reset() if direct else model.reset()
                newprevious=np.full_like(self.previous,71)
                result=model.advance_camera(translation(2.),self.current,newprevious)
            np.testing.assert_array_equal(result,translation(4.))
            np.testing.assert_array_equal(priors[-1],translation(2.))
            np.testing.assert_array_equal(references[-1],newprevious)
            np.testing.assert_array_equal(model.source_reference,newprevious)
            self.assertTrue(model.camera_diagnostic['attempted'])
            self.assertTrue(model.camera_diagnostic['accepted'])

    def test_reference_is_first_previous_not_future_frames_and_all_inputs_are_immutable(self):
        model=self.model();references=[];saved=[a.copy() for a in [self.previous,self.current,self.labels]]
        with self.assertRaises(ValueError):
            model.advance_camera(np.zeros((3,3)),self.current,self.previous)
        self.assertIsNone(model.source_reference)
        np.testing.assert_array_equal(model.reference_to_current,np.eye(3))
        def solve(reference,*args):references.append(reference.copy());return decision(False)
        with patch.object(adapter,'estimate_camera',side_effect=solve):
            model.advance_camera(np.eye(3),self.current,self.previous)
            for current,original in zip([self.previous,self.current,self.labels],saved):np.testing.assert_array_equal(current,original)
            self.previous[:]=99;self.current[:]=222
            exposed=model.source_reference;exposed[:]=0
            model.advance_camera(np.eye(3),self.current,self.previous)
        for reference in references:np.testing.assert_array_equal(reference,saved[0])
        np.testing.assert_array_equal(model.source_reference,saved[0])

    def test_pose_source_never_fills_unknown_bg_and_learning_input_is_current_observation(self):
        model=self.model();before={name:getattr(model.core,name).copy() for name in ('bg','cnt','var','recovered')}
        with patch.object(adapter,'estimate_camera',return_value=decision(True,translation(2.,1.))):
            model.advance_camera(np.eye(3),self.current,self.previous)
        for name,original in before.items():np.testing.assert_array_equal(getattr(model.core,name),original)
        foreground,known=model.foreground(self.current)
        self.assertFalse(known.any());self.assertFalse(model.trusted().any());self.assertFalse(model.bg.any())
        self.assertEqual(len(model.core.ring),0);self.assertEqual(model.core.i,0)
        expected=model._to_reference(self.current,cv2.INTER_LINEAR)
        with patch.object(model.core,'update') as update:
            model.update(self.current,np.zeros_like(self.labels,bool),np.zeros_like(self.labels,bool))
        np.testing.assert_array_equal(update.call_args.args[0],expected)
        self.assertFalse(np.array_equal(update.call_args.args[0],model.source_reference))

    def test_real_frozen_solver_accepts_known_synthetic_pose_without_mutating_inputs(self):
        reference,current,labels,truth,prior=real_fixture();model=self.model(labels=labels)
        saved=[a.copy() for a in (reference,current,labels)]
        result=model.advance_camera(prior,current,reference)
        self.assertTrue(model.camera_diagnostic['accepted'],model.camera_diagnostic['reason'])
        self.assertTrue(model.camera_diagnostic['solver']['geometry']['accepted'])
        self.assertTrue(model.camera_diagnostic['solver']['photometric']['accepted'])
        grid=np.array([[x*640,y*360,1.] for x in (.1,.5,.9) for y in (.1,.5,.9)])
        self.assertLess(np.sqrt(np.mean(np.linalg.norm(grid@(result-truth)[:2].T,axis=1)**2)),1.)
        for actual,original in zip((reference,current,labels),saved):np.testing.assert_array_equal(actual,original)
        self.assertNotIn('torch',adapter.__dict__)

    def test_main_affine_and_rng_stream_match_baseline_with_inline_sensitive_control(self):
        reference,current,labels,truth,prior=real_fixture()
        x,y=np.meshgrid(np.linspace(40,600,16),np.linspace(30,330,8));points=np.column_stack([x.ravel(),y.ravel()]);moved=points.copy();moved[::2]+=[4.,-2.];moved[1::2]+=[-3.,2.]
        def series(mode):
            model=self.model(labels=labels) if mode=='thread' else None
            cv2.setRNGSeed(24680);matrices=[];randoms=[];accepted=[]
            try:
                for i in range(6):
                    matrix,inliers=cv2.estimateAffine2D(points,moved,method=cv2.RANSAC,ransacReprojThreshold=.2,maxIters=12,confidence=.9,refineIters=0)
                    matrices.append((matrix.tobytes(),inliers.tobytes()))
                    if mode=='thread':
                        model.advance_camera(prior@np.linalg.inv(model.reference_to_current),current,reference)
                        accepted.append(model.camera_diagnostic['accepted'])
                    elif mode=='inline':accepted.append(adapter.estimate_camera(reference,current,labels,prior,POLICY)['accepted'])
                    draw=np.zeros(8,np.float32);cv2.randu(draw,0,1);randoms.append(draw.tobytes())
            finally:
                if model:model.close()
            return matrices,randoms,accepted
        baseline=series('baseline');thread=series('thread');inline=series('inline')
        self.assertEqual(baseline[:2],thread[:2]);self.assertNotEqual(baseline[1],inline[1]);self.assertTrue(all(thread[2]))
        RNG_EVIDENCE.update(status='PASS',main_affine_exact_thread_baseline=baseline[0]==thread[0],
            main_rng_stream_exact_thread_baseline=baseline[1]==thread[1],inline_rng_positive_control_changed=baseline[1]!=inline[1],
            inline_main_affine_changed=baseline[0]!=inline[0],thread_solver_accepts=thread[2],
            baseline_rng_sha256=hashlib.sha256(b''.join(baseline[1])).hexdigest(),
            thread_rng_sha256=hashlib.sha256(b''.join(thread[1])).hexdigest(),
            attribution='Adapted author test_rng_isolation.py through the actual portable BG API; real frozen solver+photometric call runs on its dedicated worker.')

    def test_worker_exception_is_observed_and_close_prevents_silent_reuse(self):
        model=self.model()
        with patch.object(adapter,'estimate_camera',side_effect=RuntimeError('solver fixture failure')):
            with self.assertRaisesRegex(RuntimeError,'solver fixture failure'):
                model.advance_camera(translation(3.),self.current,self.previous)
        np.testing.assert_array_equal(model.reference_to_current,translation(3.))
        model.close();model.close()
        with self.assertRaisesRegex(RuntimeError,'closed'):
            model.advance_camera(translation(8.),self.current,self.previous)
        np.testing.assert_array_equal(model.reference_to_current,translation(3.))


if __name__=='__main__':unittest.main(verbosity=2)
