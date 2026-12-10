import math
import json
from pathlib import Path
from dataclasses import replace
import sys
import unittest

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from flow_holes import Hole
from foreground_objects import ForegroundObjects
from stationary_confirmation import CurrentStationaryConfirmationV2

cv2.setNumThreads(1)


class StationaryV2Tests(unittest.TestCase):
    def setUp(self):
        self.shape = (48, 64)
        self.mask = np.zeros(self.shape, bool)
        self.mask[12:36, 20:44] = True
        self.known = np.ones(self.shape, bool)
        self.labels = np.zeros(self.shape, np.int8)
        self.grid = np.ones((6, 8), bool)
        self.hole = Hole(id=0, part=0, cells=self.grid, core=self.grid, polygons=[],
                         mask=self.mask, area_px=int(self.mask.sum()), idle_s=6., age_s=6., v_in=0.)
        self.gate = CurrentStationaryConfirmationV2(4., fps=25., candidate_s=2.)

    def obj(self, mask=None, *, anchor=None, ident=1000000):
        mask = self.mask if mask is None else mask
        return Hole(id=ident, part=0, cells=self.grid, core=self.grid, polygons=[],
                    mask=mask.copy(), area_px=int(mask.sum()), idle_s=6., age_s=6.,
                    observed_s=6., v_in=0., bg_valid=True, bg_diff=1., bg_coverage=1.,
                    kind='stationary', track_anchor=(mask if anchor is None else anchor).copy())

    def observe(self, frame, *, quiet=None, known=None, moving=None, valid=True, cut=False,
                t=None, dt=.04, gate=None):
        gate = self.gate if gate is None else gate
        return gate.observe_stop_evidence(quiet=self.mask if quiet is None else quiet,
            known=self.known if known is None else known,
            moving=np.zeros(self.shape, bool) if moving is None else moving,
            t=frame/25. if t is None else t, dt=dt, frame_index=frame, valid=valid, cut=cut)

    def update(self, frame, objects=None, *, known=None):
        return self.gate.update([self.hole], [self.obj()] if objects is None else objects,
            self.labels, 8, frame/25., self.mask,
            self.known if known is None else known)

    def warm(self, stop=100, **kwargs):
        for frame in range(stop + 1):
            self.observe(frame, **kwargs)

    def test_first_sample_is_zero_and_four_seconds_are_required(self):
        self.observe(0)
        self.assertEqual(float(self.gate.stop_age.max()), 0.)
        for f in range(1,100):self.observe(f)
        self.assertFalse(any(h.incident for h in self.update(99)))
        self.observe(100)
        self.assertTrue(any(h.incident for h in self.update(100)))

    def test_valid_full_body_is_not_clipped_to_fresh_pixels(self):
        moving = np.zeros(self.shape, bool);moving[:,20:24] = True
        self.warm(moving=moving)
        red = [h for h in self.update(100) if h.incident]
        self.assertEqual(len(red),1)
        np.testing.assert_array_equal(red[0].mask,self.mask)
        self.assertEqual(red[0].id,2000000)

    def test_stationary_majority_outside_anchor_cannot_confirm_moving_red(self):
        old = np.zeros(self.shape,bool);old[12:36,20:30] = True
        self.warm(quiet=old)
        initial = self.update(100,[self.obj(old)])
        self.assertTrue(any(h.incident for h in initial))
        # Stationary context grows outside the old anchor while its old body
        # moves. Only the outside majority earns the new four-second clock.
        for f in range(101,202):self.observe(f,moving=old)
        result = self.update(201,[self.obj(anchor=old)])
        self.assertTrue(result)
        self.assertFalse(any(h.incident for h in result))
        self.assertFalse(self.gate.anchors)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].id,2000001)
        np.testing.assert_array_equal(result[0].mask,self.mask)
        trace = self.gate.last_gate[0]
        self.assertTrue(trace['stationary_duration_supported'])
        self.assertTrue(trace['bounded_red_rejected'])

    def test_actual_FO_grace_does_not_reconfirm_after_short_quiet(self):
        fg = ForegroundObjects(self.shape,25.)
        gray = np.where(self.mask,220,0).astype(np.uint8)
        background = np.zeros(self.shape,np.float32)
        history = {}
        for frame in range(319):
            motion = self.mask if 200 <= frame < 210 else np.zeros(self.shape,bool)
            t = frame/25.
            previous_t = fg.last_t
            objects = fg.update(gray,background,self.mask,motion,self.labels,t,8,6,8,known=self.known)
            dt = 1/fg.fps if previous_t is None else min(max(t-previous_t,0.),3/fg.fps)
            self.gate.observe_stop_evidence(quiet=fg.gap==0,known=self.known,
                moving=fg.motion_hold>0,t=t,dt=dt,frame_index=frame)
            result = self.gate.update([self.hole],objects,self.labels,8,t,self.mask,self.known)
            history[frame] = any(h.incident for h in result)
            if frame == 217:
                self.assertGreater(float(np.median(fg.age[self.mask])),7.)
                self.assertLessEqual(float(self.gate.stop_age.max()),1e-9)
        self.assertTrue(history[199])
        self.assertFalse(any(history[f] for f in range(200,317)))
        self.assertTrue(history[318])

    def test_motion_reset_requires_a_fresh_four_seconds(self):
        self.warm();self.assertTrue(any(h.incident for h in self.update(100)))
        self.observe(101,moving=self.mask)
        self.assertFalse(any(h.incident for h in self.update(101)))
        for f in range(102,202):self.observe(f)
        self.assertFalse(any(h.incident for h in self.update(201)))
        self.observe(202)
        self.assertTrue(any(h.incident for h in self.update(202)))

    def test_orange_requires_fresh_candidate_duration(self):
        for f in range(50):self.observe(f)
        self.assertFalse(self.update(49))
        self.observe(50)
        orange=self.update(50)
        self.assertTrue(orange)
        self.assertFalse(any(h.incident for h in orange))
        self.assertEqual(orange[0].id,2000001)
        np.testing.assert_array_equal(orange[0].mask,self.mask)

    def test_moving_or_unknown_majority_is_hidden_even_if_FO_body_survives(self):
        self.warm();self.update(100)
        self.observe(101,moving=self.mask)
        self.assertFalse(self.update(101))
        self.assertFalse(self.gate.anchors)
        self.assertEqual(int(self.mask.sum()),576)  # internal body was not edited

    def test_fps50_is_used_instead_of_an_assumed_fps25(self):
        gate=CurrentStationaryConfirmationV2(4.,fps=50.,candidate_s=2.)
        for f in range(200):
            gate.observe_stop_evidence(quiet=self.mask,known=self.known,moving=np.zeros(self.shape,bool),
                                      t=f/50.,dt=.02,frame_index=f)
        self.assertLess(float(gate.stop_age.max()),4.)
        gate.observe_stop_evidence(quiet=self.mask,known=self.known,moving=np.zeros(self.shape,bool),
                                  t=4.,dt=.02,frame_index=200)
        self.assertAlmostEqual(float(gate.stop_age.max()),4.)

    def test_unknown_pixels_reset_clocks_without_becoming_empty(self):
        self.warm()
        unknown = self.known.copy();unknown[self.mask] = False
        self.observe(101,known=unknown)
        self.assertEqual(float(self.gate.stop_age.max()),0.)
        self.assertFalse(self.update(101,known=unknown))
        for f in range(102,202):self.observe(f)
        self.assertFalse(any(h.incident for h in self.update(201)))

    def test_not_quiet_resets_even_when_motion_hold_is_zero(self):
        self.warm()
        self.observe(101,quiet=np.zeros(self.shape,bool))
        self.assertEqual(float(self.gate.stop_age.max()),0.)
        self.assertFalse(self.update(101))

    def test_missing_source_index_resets_anchor_and_clock(self):
        self.warm();self.update(100);self.assertTrue(self.gate.anchors)
        self.observe(102)
        self.assertFalse(self.gate.anchors)
        self.assertEqual(float(self.gate.stop_age.max()),0.)
        self.assertFalse(any(h.incident for h in self.update(102)))

    def test_invalid_frame_and_cut_clear_clock_and_anchor(self):
        for options in [dict(valid=False),dict(cut=True)]:
            self.setUp();self.warm();self.update(100)
            self.observe(101,**options)
            self.assertFalse(self.gate.anchors)
            self.assertEqual(float(self.gate.stop_age.max()),0.)
            self.assertFalse(self.update(101))
            self.observe(102)
            self.assertFalse(any(h.incident for h in self.update(102)))

    def test_nonconsecutive_time_or_capped_dt_cannot_donate_age(self):
        self.warm();self.update(100)
        self.observe(101,t=7.,dt=.12)
        self.assertFalse(self.gate.anchors)
        self.assertEqual(float(self.gate.stop_age.max()),0.)

    def test_omitted_observation_cannot_reuse_old_arrays(self):
        self.warm()
        with self.assertRaisesRegex(ValueError,'required first'):self.update(101)

    def test_recovered_background_forgets_only_its_own_stop_evidence(self):
        self.warm();self.update(100)
        cleared = np.zeros(self.shape,bool);cleared[:,20:24] = True
        self.gate.forget_background(cleared)
        self.assertEqual(float(self.gate.stop_age[cleared].max()),0.)
        self.assertFalse(self.gate.previous_quiet[cleared].any())
        self.assertGreater(float(self.gate.stop_age[self.mask & ~cleared].min()),3.99)

    def test_reset_preserves_odd_orange_even_red_namespace(self):
        self.warm();red=self.update(100)
        self.assertTrue(any(h.id==2000000 and h.incident for h in red))
        self.gate.reset()
        for frame in range(101,152):self.observe(frame)
        result=self.update(151)
        self.assertEqual(len(result),1)
        self.assertFalse(result[0].incident)
        self.assertEqual(result[0].id,2000001)

    def test_bad_time_shape_and_fps_are_explicit_errors(self):
        with self.assertRaises(ValueError):CurrentStationaryConfirmationV2(4.,fps=math.nan,candidate_s=2.)
        with self.assertRaises(ValueError):self.observe(0,t=math.nan)
        with self.assertRaises(ValueError):self.observe(0,dt=-.01)
        with self.assertRaises(ValueError):self.observe(0,quiet=np.zeros((2,2),bool))

    def test_actual_production_adapter_uses_FO_timing_and_observes_invalid_frames(self):
        from flow_polygons import observe_confirmation
        fo=ForegroundObjects(self.shape,50.,confirm_s=1.6)
        gate=CurrentStationaryConfirmationV2(4.,fps=fo.fps,candidate_s=fo.confirm_s)
        gray=np.where(self.mask,220,0).astype(np.uint8)
        for frame in range(220):
            previous_t=fo.last_t
            fo.update(gray,np.zeros(self.shape,np.float32),self.mask,
                np.zeros(self.shape,bool),self.labels,frame/50.,8,6,8,known=self.known)
            observe_confirmation(gate,fo,known=self.known,labels=self.labels,t=frame/50.,
                previous_t=previous_t,frame_index=frame,valid=True,cut=False)
            self.assertEqual(gate.last_frame,frame)
            np.testing.assert_array_equal(gate.previous_quiet,
                (fo.gap==0)&self.known&~(fo.motion_hold>0))
        self.assertEqual(gate.fps,50.)
        self.assertEqual(gate.candidate_s,1.6)
        self.assertGreater(float(gate.stop_age.max()),0.)
        previous_t=fo.last_t
        fo.update(gray,np.zeros(self.shape,np.float32),self.mask,
            np.zeros(self.shape,bool),self.labels,4.4,8,6,8,known=self.known,valid=False)
        observe_confirmation(gate,fo,known=self.known,labels=self.labels,t=4.4,
            previous_t=previous_t,frame_index=220,valid=False,cut=False)
        self.assertFalse(gate.observation_valid)
        self.assertEqual(float(gate.stop_age.max()),0.)

    def test_published_idle_is_fresh_support_not_twelve_second_lifetime(self):
        self.warm(105)
        obj=replace(self.obj(),age_s=12.,observed_s=12.,idle_s=12.)
        red=[h for h in self.update(105,[obj]) if h.incident]
        self.assertEqual(len(red),1)
        self.assertAlmostEqual(red[0].idle_s,4.2)
        self.assertEqual(red[0].age_s,12.)
        self.assertEqual(red[0].observed_s,12.)
        self.assertEqual(red[0].confirmation_s,4.2)
        published=self.gate.last_gate[0]['published_regions'][0]
        self.assertAlmostEqual(published['fresh_idle_s'],4.2)
        self.assertEqual(published['lifetime_age_s'],12.)

    def test_majority_order_statistic_is_not_a_low_quantile(self):
        self.warm(105)
        indices=np.flatnonzero(self.mask)
        self.gate.stop_age.flat[indices]=0.
        self.gate.stop_age.flat[indices[:math.ceil(.51*len(indices))]]=4.2
        red=[h for h in self.update(105) if h.incident]
        self.assertEqual(len(red),1)
        self.assertEqual(float(np.quantile(self.gate.stop_age[self.mask],.4)),0.)
        self.assertAlmostEqual(red[0].idle_s,4.2)

    def test_multiple_red_components_publish_minimum_supported_duration(self):
        self.warm(130)
        self.gate.stop_age[self.mask]=5.2
        left=np.zeros(self.shape,bool);left[12:36,20:28]=True
        right=np.zeros(self.shape,bool);right[12:36,36:44]=True
        self.gate.stop_age[left]=4.2
        red=[h for h in self.update(130,[self.obj(anchor=left|right)]) if h.incident]
        self.assertEqual(len(red),1)
        self.assertAlmostEqual(red[0].idle_s,4.2)
        components=self.gate.last_gate[0]['bounded_red_components']
        self.assertEqual(len(components),2)
        self.assertAlmostEqual(min(c['fresh_support_duration_s'] for c in components),4.2)

    def test_final_moving_orange_rest_is_hidden_without_clipping_valid_red(self):
        anchor=np.zeros(self.shape,bool);anchor[12:36,20:34]=True
        moving=self.mask&~anchor
        self.warm(moving=moving)
        result=self.update(100,[self.obj(anchor=anchor)])
        self.assertEqual(len(result),1)
        red=result[0]
        self.assertTrue(red.incident)
        self.assertEqual(int(red.mask.sum()),360)
        self.assertEqual(int((red.mask & moving).sum()),24)  # supported whole body keeps its edge
        rejected=self.gate.last_gate[0]['orange_proposals']
        self.assertEqual(len(rejected),1)
        self.assertFalse(rejected[0]['published'])
        self.assertEqual(rejected[0]['area'],216)
        self.assertEqual(rejected[0]['quiet_pixels'],0)

    def test_final_valid_orange_partial_body_is_kept_whole(self):
        anchor=np.zeros(self.shape,bool);anchor[12:36,20:30]=True
        self.warm()
        result=self.update(100,[self.obj(anchor=anchor)])
        red=[h for h in result if h.incident]
        orange=[h for h in result if not h.incident]
        self.assertEqual(len(red),1)
        self.assertEqual(len(orange),1)
        np.testing.assert_array_equal(orange[0].mask,self.mask & ~red[0].mask)
        self.assertEqual(orange[0].id,2000001)
        self.assertAlmostEqual(orange[0].idle_s,4.)
        self.assertTrue(self.gate.last_gate[0]['orange_proposals'][0]['published'])


if __name__=='__main__':
    unittest.main()
