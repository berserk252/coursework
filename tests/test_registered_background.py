"""Known-transform numeric tests; no videos, event labels or model inference."""
from pathlib import Path
import hashlib
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from bg_model import BackgroundModel
from registered_background import RegisteredBackground


class RegisteredBackgroundTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        self.shape=(128,192)
        self.road=np.ones(self.shape,bool)
        self.clear=np.zeros(self.shape,bool)
        self.image=np.full(self.shape,160,np.uint8)
        for x in (30,65,100,145):cv2.line(self.image,(x,10),(x,115),240,3)
        for y in (35,90):cv2.line(self.image,(12,y),(180,y),65,3)

    def trained(self,road=None):
        model=RegisteredBackground(5.,self.road if road is None else road,delay_s=2.5)
        for _ in range(35):model.update(self.image,self.clear,self.clear)
        return model

    def warp(self,image,A,interpolation=cv2.INTER_LINEAR):
        return cv2.warpAffine(image,np.asarray(A)[:2],(self.shape[1],self.shape[0]),flags=interpolation)

    def transforms(self):
        integer=np.array([[1.,0.,5.],[0.,1.,-4.],[0.,0.,1.]])
        subpixel=np.array([[1.,0.,2.35],[0.,1.,-1.65],[0.,0.,1.]])
        rotation=np.vstack([cv2.getRotationMatrix2D((96.,64.),2.,1.),[0.,0.,1.]])
        affine=np.array([[1.008,.012,-1.3],[-.007,.994,2.1],[0.,0.,1.]])
        return [integer,subpixel,rotation,affine]

    def test_identity_is_bit_exact_base_for_queue_stats_and_comparisons(self):
        actual=RegisteredBackground(5.,self.road,delay_s=2.5)
        expected=BackgroundModel(5.,self.road,delay_s=2.5)
        rng=np.random.default_rng(101)
        for i in range(70):
            frame=self.image.copy()
            moving=self.clear.copy();frozen=self.clear.copy()
            if i%9 in (2,3):
                frame[40:70,75:125]=30;moving[40:70,75:125]=True
            if i>45:frozen[40:70,75:125]=True
            if i%7==0:frame=np.clip(frame.astype(np.int16)+rng.integers(-2,3,self.shape),0,255).astype(np.uint8)
            actual.update(frame,moving,frozen);expected.update(frame,moving,frozen)
            for name in ('bg','cnt','var','recovered','newly_recovered'):
                np.testing.assert_array_equal(getattr(actual,name),getattr(expected,name))
            for a,b in zip(actual.foreground(frame),expected.foreground(frame)):
                np.testing.assert_array_equal(a,b)
        self.assertEqual(len(actual.core.ring),len(expected.ring))
        for a,b in zip(actual.core.ring,expected.ring):
            for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
        np.testing.assert_array_equal(actual.empty_cells(self.image,8,16,24),expected.empty_cells(self.image,8,16,24))
        self.assertEqual(actual.compare(self.image,self.road),expected.compare(self.image,self.road))

    def test_static_roadmarks_stay_background_for_integer_subpixel_rotation_and_affine(self):
        model=self.trained()
        for A in self.transforms():
            with self.subTest(A=A.tolist()):
                current=self.warp(self.image,A)
                model.set_reference_to_current(A)
                fg,known=model.foreground(current)
                interior=cv2.erode(known.astype(np.uint8),np.ones((9,9),np.uint8))>0
                self.assertGreater(interior.sum(),self.image.size*.65)
                self.assertLess(float(fg[interior].mean()),.005)
        # A counterfactual without registration actually differs at the marks.
        base=self.trained().core
        fg,known=base.foreground(self.warp(self.image,self.transforms()[0]))
        self.assertGreater(float(fg[known].mean()),.03)

    def test_observations_are_inverse_warped_instead_of_moving_the_reference_model(self):
        model=RegisteredBackground(5.,self.road,delay_s=2.5)
        A=self.transforms()[0]
        model.set_reference_to_current(A)
        current=self.warp(self.image,A)
        for _ in range(35):model.update(current,self.clear,self.clear)
        central=(slice(12,-12),slice(12,-12))
        np.testing.assert_allclose(model.core.bg[central],model.smooth(self.image)[central],atol=1e-6)
        self.assertGreater(model.core.trusted()[central].mean(),.9)

    def test_nearest_donor_intensity_count_variance_and_recovery_are_coherent(self):
        model=self.trained();index=np.arange(self.image.size,dtype=np.float32).reshape(self.shape)
        model.core.bg[:]=index;model.core.cnt[:]=index+100.;model.core.var[:]=index+200.
        model.core.recovered[:]=(index%2)==0;model.core.newly_recovered[:]=(index%3)==0
        A=self.transforms()[1];model.set_reference_to_current(A)
        expected=self.warp(index+1,A,cv2.INTER_NEAREST)-1;valid=model.projection_valid
        np.testing.assert_array_equal(model.bg[valid],expected[valid])
        np.testing.assert_array_equal(model.cnt[valid],expected[valid]+100.)
        np.testing.assert_array_equal(model.var[valid],expected[valid]+200.)
        np.testing.assert_array_equal(model.recovered[valid],(expected[valid]%2)==0)
        np.testing.assert_array_equal(model.newly_recovered[valid],(expected[valid]%3)==0)

    def test_warp_border_and_unknown_donor_hole_are_unknown_never_empty(self):
        model=self.trained();model.core.cnt[40:64,48:72]=0
        model.set_reference_to_current([[1.,0.,12.],[0.,1.,0.]])
        current=self.warp(self.image,model.reference_to_current)
        unknown=self.clear.copy();unknown[:,:12]=True;unknown[40:64,60:84]=True
        fg,known=model.foreground(current)
        self.assertFalse(known[unknown].any());self.assertFalse(fg[unknown].any())
        self.assertTrue((model.cnt[unknown]==0).all())
        self.assertFalse(model.projection_valid[:,:12].any())
        fraction,ok=model.compare(current,unknown)
        self.assertFalse(ok);self.assertTrue(np.isnan(fraction))
        self.assertFalse(model.empty_cells(current,4,32,48)[:,:3].any())
        # Invalid inverse-warped observation pixels cannot seed unknown core.
        fresh=RegisteredBackground(5.,self.road,delay_s=2.5)
        fresh.set_reference_to_current([[1.,0.,12.],[0.,1.,0.]])
        for _ in range(70):fresh.update(current,self.clear,self.clear)
        self.assertFalse(fresh.core.trusted()[:,-12:].any())
        self.assertTrue((fresh.core.cnt[:,-12:]==0).all())

    def test_projection_clips_untouched_current_manual_road_and_never_fills_its_hole(self):
        road=self.road.copy();road[:8]=False;road[50:70,70:90]=False
        snapshot=road.copy();model=self.trained(road)
        model.set_reference_to_current(self.transforms()[1])
        self.assertFalse(model.trusted()[~road].any())
        self.assertTrue((model.cnt[~road]==0).all())
        np.testing.assert_array_equal(road,snapshot);np.testing.assert_array_equal(model.road,snapshot)

    def test_every_bilinear_donor_must_be_inside_the_current_manual_road(self):
        # Under x2 sampling no reference centre has nearest donor x41, yet
        # reference x20 samples25% of x41. The black nonroad stripe must never
        # become a trusted grey road sample just because its nearest is x40.
        road=self.road.copy();road[:,41]=False
        model=RegisteredBackground(5.,road,delay_s=2.5)
        model.set_reference_to_current([[2.,0.,.25],[0.,1.,0.]])
        current=np.full(self.shape,160,np.uint8);current[:,41]=0
        for _ in range(70):model.update(current,self.clear,self.clear)
        self.assertEqual(model.core.cnt[64,20],0.)
        self.assertFalse(model.core.trusted()[64,20])
        self.assertFalse(model._input_valid[64,20])
        # Also cover a fractional sample of a simple road boundary.
        edge=self.road.copy();edge[:,:10]=False
        boundary=RegisteredBackground(5.,edge,delay_s=2.5)
        boundary.set_reference_to_current([[1.,0.,-.25],[0.,1.,0.]])
        boundary._mapping()
        self.assertFalse(boundary._input_valid[64,10])

    def test_any_moving_or_frozen_linear_donor_prevents_learning_a_thin_surface(self):
        # x41 contributes25% to reference x20, but is never a nearest sample.
        # This tests observable learning, not only the internal warped mask.
        uniform=np.full(self.shape,160,np.uint8)
        for mode in ('moving','frozen'):
            with self.subTest(mode=mode):
                model=RegisteredBackground(5.,self.road,delay_s=2.5)
                for _ in range(35):model.update(uniform,self.clear,self.clear)
                model.set_reference_to_current([[2.,0.,.25],[0.,1.,0.]])
                changed=uniform.copy();changed[:,41]=80
                protected=self.clear.copy();protected[:,41]=True
                moving=protected if mode=='moving' else self.clear
                frozen=protected if mode=='frozen' else self.clear
                before=float(model.core.bg[64,20])
                for _ in range(80):model.update(changed,moving,frozen)
                self.assertEqual(model.core.bg[64,20],before)

    def test_true_new_stationary_object_is_not_absorbed_in_registered_coordinates(self):
        model=self.trained();A=self.transforms()[3];model.set_reference_to_current(A)
        occupied=self.image.copy();occupied[45:80,115:140]=15
        object_ref=self.clear.copy();object_ref[45:80,115:140]=True
        current=self.warp(occupied,A);protect=self.warp(object_ref.astype(np.uint8),A,cv2.INTER_NEAREST)>0
        before=model.core.bg[52:74,120:135].copy()
        for _ in range(100):model.update(current,self.clear,protect)
        fg,known=model.foreground(current)
        interior=cv2.erode(protect.astype(np.uint8),np.ones((9,9),np.uint8))>0
        self.assertTrue(known[interior].all());self.assertGreater(fg[interior].mean(),.95)
        np.testing.assert_array_equal(model.core.bg[52:74,120:135],before)

    def test_warped_frozen_core_prevents_absorbing_a_similar_but_changed_surface(self):
        model=self.trained();A=self.transforms()[0];model.set_reference_to_current(A)
        changed=self.image.copy();changed[45:80,115:140]=140
        object_ref=self.clear.copy();object_ref[45:80,115:140]=True
        current=self.warp(changed,A);protect=self.warp(object_ref.astype(np.uint8),A,cv2.INTER_NEAREST)>0
        before=model.core.bg[52:74,120:135].copy()
        for _ in range(80):model.update(current,self.clear,protect)
        np.testing.assert_array_equal(model.core.bg[52:74,120:135],before)

    def test_camera_updates_do_not_resample_core_stats_or_queued_frames(self):
        model=self.trained()
        def fingerprint():
            h=hashlib.sha256()
            for array in (model.core.bg,model.core.cnt,model.core.var):h.update(array.tobytes())
            for pair in model.core.ring:
                for array in pair:h.update(array.tobytes())
            return h.hexdigest()
        before=fingerprint();expected=np.eye(3)
        M=np.vstack([cv2.getRotationMatrix2D((96.,64.),.12,1.),[0.,0.,1.]])
        M[:2,2]+=[.07,-.04]
        for _ in range(100):
            expected=M@expected;model.advance_camera(M);_ = model.bg
        np.testing.assert_allclose(model.reference_to_current,expected,atol=1e-12)
        self.assertEqual(before,fingerprint())
        hold=model.reference_to_current;model.advance_camera(None)
        np.testing.assert_array_equal(model.reference_to_current,hold)
        external=model.reference_to_current;external[0,2]=999
        np.testing.assert_array_equal(model.reference_to_current,hold)

    def test_reset_clears_history_and_returns_reference_to_current_identity(self):
        model=self.trained();model.advance_camera(self.transforms()[0]);model.reset()
        np.testing.assert_array_equal(model.reference_to_current,np.eye(3))
        self.assertFalse(model.trusted().any());self.assertFalse(model.cnt.any());self.assertFalse(model.core.ring)
        self.assertFalse(model.recovered.any());self.assertFalse(model.newly_recovered.any())

    def test_invalid_transforms_are_rejected_without_changing_the_state(self):
        model=self.trained()
        for invalid in [np.zeros((2,3)),np.full((2,3),np.nan),np.ones((3,3)),np.eye(2)]:
            with self.subTest(matrix=str(invalid)):
                with self.assertRaises(ValueError):model.advance_camera(invalid)
                np.testing.assert_array_equal(model.reference_to_current,np.eye(3))


if __name__=='__main__':unittest.main(verbosity=2)
