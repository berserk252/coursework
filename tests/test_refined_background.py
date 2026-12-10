"""Small meaningful wiring assertions, no videos/models/actual case runs."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,unittest,tempfile,json
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import cv2,numpy as np
cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
from refined_background import RefinedBackground

def RefinedRegisteredBackground(fps,road):
    return RefinedBackground(fps,road,parts=np.where(road,0,-1))


class RefinedBackgroundTests(unittest.TestCase):
    def test_live_binding_before_learning_and_left_composition(self):
        road=np.ones((64,96),bool);gray=np.full(road.shape,110,np.uint8);empty=np.zeros_like(road)
        model=RefinedRegisteredBackground(25.,road)
        model.core.i=4;model.core.bg[:]=110.;model.core.cnt[:]=20
        M=np.array([[1.,.03,.2],[-.02,1.,.1],[0.,0.,1.]])
        model.advance_camera(M);expected=model.reference_to_current.copy()
        D=np.eye(3);D[:2,2]=[.1,-.2];calls=[]
        class Spy:
            def estimate(self,b,g,k,m,f,p,**kwargs):
                calls.append(True)
                selftest.assertEqual(model.core.i,4)
                selftest.assertIs(kwargs['canonical_background'],model.core.bg)
                selftest.assertIn('preliminary_foreground',kwargs)
                native_fg,native_known=model.foreground(gray,still_ref=~empty&~empty)
                np.testing.assert_array_equal(kwargs['preliminary_foreground'],native_fg)
                selftest.assertIs(g,gray);selftest.assertIs(m,empty);selftest.assertIs(f,empty)
                np.testing.assert_array_equal(kwargs['A_pred'],expected)
                np.testing.assert_array_equal(kwargs['canonical_known'],model.core.trusted())
                return dict(accepted=True,reason='test_accept',D_current_view_to_image=D.tolist())
        selftest=self;model.refiner=Spy()
        core_update=model.core.update;core_calls=[]
        def check_core_update(pulled,moving,frozen,frame=None):
            core_calls.append(True)
            np.testing.assert_allclose(model.reference_to_current,D@expected)
            expected_gray=cv2.warpAffine(gray,np.linalg.inv(D@expected)[:2],(model.W,model.H),flags=cv2.INTER_LINEAR)
            np.testing.assert_array_equal(pulled,expected_gray)
            return core_update(pulled,moving,frozen,frame=frame)
        model.core.update=check_core_update
        model.update(gray,empty,empty)
        trace=model.last_refinement
        self.assertTrue(trace['accepted'])
        np.testing.assert_allclose(trace['A_after'],D@expected)
        self.assertEqual(len(core_calls),1)
        self.assertEqual(len(calls),1);self.assertEqual(model.core.i,5)
        np.testing.assert_allclose(model.reference_to_current,D@expected)
        # Public values remain the exact same nearest-neighbour donor tuple.
        model.core.bg[:]=np.arange(64*96,dtype=float).reshape(64,96)%253
        model.invalidate_projection()
        indices=(np.arange(64*96,dtype=np.float64)+1).reshape(64,96)
        donors=cv2.warpAffine(indices,(D@expected)[:2],(96,64),flags=cv2.INTER_NEAREST).astype(np.int64)-1
        for name in ('bg','cnt','var'):
            projected=getattr(model.core,name).ravel()[np.clip(donors,0,64*96-1)].copy()
            projected[~model.projection_valid]=0
            np.testing.assert_array_equal(getattr(model,name),projected)
        next_M=np.array([[1.,.01,.7],[0.,1.,-.3],[0.,0.,1.]])
        model.advance_camera(next_M)
        np.testing.assert_allclose(model.reference_to_current,next_M@D@expected)

    def test_original_frozen_mask_remains_unchanged_for_core_learning(self):
        road=np.ones((64,96),bool);gray=np.full(road.shape,110,np.uint8);empty=np.zeros_like(road)
        gray[20:40,35:60]=37;frozen=road.copy();model=RefinedRegisteredBackground(25.,road)
        model.core.i=4;model.core.bg[:]=110.;model.core.cnt[:]=30.;model.invalidate_projection()
        check=self
        class Spy:
            def estimate(self,b,g,k,m,f,p,**kwargs):
                check.assertIs(f,frozen)
                expected,_=model.foreground(gray,still_ref=~empty&~frozen)
                np.testing.assert_array_equal(kwargs['preliminary_foreground'],expected)
                check.assertGreater(int(expected.sum()),0)
                return dict(accepted=False,reason='test_hold',D_current_view_to_image=np.eye(3).tolist())
        model.refiner=Spy();called=[];original=model.core.update
        def core_update(g,m,f,frame=None):
            check.assertIs(f,frozen);np.testing.assert_array_equal(f,road);called.append(True)
            return original(g,m,f,frame=frame)
        model.core.update=core_update;model.update(gray,empty,frozen)
        self.assertEqual(len(called),1);np.testing.assert_array_equal(frozen,road)

    def test_only_existing_sampling_cadence_and_correction_holds(self):
        road=np.ones((64,96),bool);gray=np.full(road.shape,110,np.uint8);empty=np.zeros_like(road)
        model=RefinedRegisteredBackground(25.,road);calls=[];D=np.eye(3);D[0,2]=1.
        class Spy:
            def estimate(self,*args,**kwargs):
                calls.append(model.core.i)
                return dict(accepted=True,reason='test_accept',D_current_view_to_image=D.tolist())
        model.refiner=Spy();increment=np.eye(3);increment[0,2]=.1
        for _ in range(12):model.advance_camera(increment);model.update(gray,empty,empty)
        self.assertEqual(calls,[4,9]);self.assertAlmostEqual(model.reference_to_current[0,2],3.2)
        model.reset();np.testing.assert_array_equal(model.reference_to_current,np.eye(3));self.assertEqual(model.core.i,0)

    def test_parts_are_required_copied_and_preserve_distinct_connected_labels(self):
        road=np.ones((64,96),bool);parts=np.zeros(road.shape,np.int32);parts[:,48:]=1
        model=RefinedBackground(25.,road,parts=parts)
        parts[:]=7
        self.assertEqual(set(np.unique(model.parts)),{0,1})
        self.assertFalse(model.parts.flags.writeable)
        with self.assertRaisesRegex(ValueError,'Parts'):
            RefinedBackground(25.,road,parts=np.full(road.shape,-1))
        model.core.i=4;gray=np.full(road.shape,110,np.uint8);empty=np.zeros_like(road)
        class Spy:
            def estimate(self,*args,**kwargs):
                np.testing.assert_array_equal(args[5],model.parts)
                return dict(accepted=False,reason='test_hold',D_current_view_to_image=np.eye(3).tolist())
        model.refiner=Spy();model.update(gray,empty,empty)
        model.reset();self.assertIsNone(model.last_refinement)
        self.assertEqual(model.metadata()['resets'],1)

    def test_all_frozen_road_still_supplies_pose_without_erasing_stationary_car(self):
        from background_registration_refiner import TranslationRefiner
        shape=(192,320);yy,xx=np.indices(shape,dtype=float)
        def field(x,y):return 112+19*np.sin(x/8.1)+17*np.cos(y/10.7)+13*np.sin((x+.7*y)/5.3)
        road=np.ones(shape,bool);model=RefinedBackground(25.,road,parts=np.zeros(shape,np.int32))
        model.core.bg[:]=field(xx,yy);model.core.cnt[:]=30;model.invalidate_projection()
        gray=field(xx-1.5,yy+.6).astype(np.float32);car=np.zeros(shape,bool);car[75:115,125:180]=True;gray[car]=37
        moving=np.zeros(shape,bool);fg,known=model.foreground(gray,still_ref=~road)
        result=TranslationRefiner().estimate(model.bg,gray,known,moving,road,model.parts,
            canonical_background=model.core.bg,canonical_known=model.core.trusted(),
            A_pred=model.reference_to_current,preliminary_foreground=fg)
        self.assertTrue(result['accepted'],result['reason'])
        np.testing.assert_allclose(np.asarray(result['D_current_view_to_image'])[:2,2],[1.5,-.6],atol=.02)
        self.assertGreater(result['support']['frozen_background_in_training'],1024)
        model.set_reference_to_current(result['D_current_view_to_image'])
        after,after_known=model.foreground(gray,still_ref=~road)
        interior=np.zeros(shape,bool);interior[80:110,130:175]=True
        self.assertTrue(after_known[interior].all());self.assertGreaterEqual(float(after[interior].mean()),.95)

    def test_native_foreground_unknown_rim_poison_does_not_vote_for_pose(self):
        from background_registration_refiner import TranslationRefiner
        from bg_model import BackgroundModel
        shape=(192,320);yy,xx=np.indices(shape,dtype=float)
        def field(x,y):return 112+19*np.sin(x/8.1)+17*np.cos(y/10.7)+13*np.sin((x+.7*y)/5.3)+7*np.cos((x-1.3*y)/17)
        bg=field(xx,yy);gray=field(xx-1.5,yy+.6);known=np.ones(shape,bool);known[60:105,130:175]=False
        road=np.ones(shape,bool);empty=np.zeros(shape,bool);results=[];masks=[]
        for poisoned in [False,True]:
            b,g=bg.copy(),gray.copy()
            if poisoned:b[~known]=254;g[~known]=1
            model=BackgroundModel(25.,road);model.bg[:]=b;model.cnt[:]=np.where(known,30,0)
            fg,_=model.foreground(g,still_ref=road);masks.append(fg)
            results.append(TranslationRefiner().estimate(b,g,known,empty,empty,road,preliminary_foreground=fg))
        self.assertGreater(int((masks[0]!=masks[1]).sum()),0)
        self.assertTrue(all(x['accepted'] for x in results))
        self.assertEqual(results[0]['D_current_view_to_image'],results[1]['D_current_view_to_image'])

if __name__=='__main__':unittest.main(verbosity=2)
