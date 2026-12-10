import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tracking_evidence import TrackBackground,vehicle_region
from vehicle_tracker import MotionState,Vehicle


def vehicle(prior=True):
    motion=MotionState(state='stationary',stop_s=8.,prior_motion=prior)
    return Vehicle(1,np.array([20,20,40,40]),'car',.9,None,motion,0.,'test')


class TrackingEvidenceTests(unittest.TestCase):
    def model(self):
        return TrackBackground(4.,np.ones((60,80),bool),delay_s=2.,min_s=1.)

    def test_current_vehicle_never_enters_bootstrap_or_later_background(self):
        bg=self.model();v=vehicle();gray=np.full(bg.road.shape,80,np.uint8)
        gray[20:40,20:40]=180
        for _ in range(40):bg.observe(gray,[v])
        self.assertTrue(bg._bootstrapped)
        self.assertGreater(bg.coverage(bg.road),.5)
        self.assertFalse(bg.trusted()[25:35,25:35].any())
        bg.evidence(gray,[v])
        self.assertFalse(v.evidence['incident_candidate'])
        self.assertEqual(v.evidence['status'],'background_unconfirmed')

    def test_fresh_known_foreground_confirms_only_after_prior_movement(self):
        bg=self.model();gray=np.full(bg.road.shape,80,np.uint8)
        for _ in range(12):bg.observe(gray,[])
        self.assertTrue(bg.trusted().all())
        occupied=gray.copy();occupied[20:40,20:40]=180
        moved,parked=vehicle(),vehicle(prior=False)
        bg.evidence(occupied,[moved,parked])
        self.assertTrue(moved.evidence['incident_candidate'])
        self.assertFalse(parked.evidence['incident_candidate'])
        for _ in range(80):bg.observe(occupied,[moved])
        bg.evidence(occupied,[moved])
        self.assertTrue(moved.evidence['incident_candidate'])
        self.assertAlmostEqual(float(bg.bg[30,30]),80.)

    def test_known_empty_road_suppresses_raw_stop_candidate(self):
        bg=self.model();gray=np.full(bg.road.shape,80,np.uint8)
        for _ in range(12):bg.observe(gray,[])
        v=vehicle();self.assertTrue(v.motion.prolonged_stop_candidate)
        bg.evidence(gray,[v])
        self.assertTrue(v.evidence['background_ready'])
        self.assertEqual(v.evidence['foreground_fraction'],0.)
        self.assertFalse(v.evidence['incident_candidate'])
        self.assertEqual(v.evidence['status'],'background_matches_empty_road')

    def test_delay_does_not_use_future_frames_or_prior_scene(self):
        bg=self.model();gray=np.full(bg.road.shape,80,np.uint8)
        for _ in range(8):bg.observe(gray,[])
        self.assertFalse(bg._bootstrapped)
        self.assertFalse(bg.trusted().any())
        bg.observe(gray,[])
        self.assertTrue(bg.trusted().all())
        bg=self.model()
        self.assertEqual(bg.samples,0)
        self.assertFalse(bg.trusted().any())

    def test_background_delay_alone_cannot_satisfy_longer_minimum_observation(self):
        bg=TrackBackground(4.,np.ones((60,80),bool),delay_s=.5,min_s=2.)
        gray=np.full(bg.road.shape,80,np.uint8)
        for _ in range(3):bg.observe(gray,[])
        self.assertTrue(bg._bootstrapped)
        self.assertFalse(bg.trusted().any())
        v=vehicle();bg.evidence(gray,[v])
        self.assertEqual(v.evidence['status'],'background_unconfirmed')
        for _ in range(12):bg.observe(gray,[])
        self.assertTrue(bg.trusted().all())

    def test_offscreen_box_does_not_wrap_into_frame(self):
        v=vehicle();v.box=np.array([-20,20,-10,40])
        self.assertFalse(vehicle_region(v,(60,80)).any())


if __name__=='__main__':unittest.main()
