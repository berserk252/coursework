import sys
import unittest
import importlib.util
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vehicle_tracker import MotionState,VehicleTracker,Vehicle,TRACK_FIELDS,track_row


class VehicleMotionTests(unittest.TestCase):
    def test_predictor_thread_reset_respects_requested_cpu_budget(self):
        # Ultralytics may reset Torch's thread pool during predictor startup.
        # The wrapper must restore the allocated budget after that call.
        tracker = VehicleTracker.__new__(VehicleTracker)
        tracker.cpu_threads = 1
        tracker._torch = SimpleNamespace(set_num_threads=Mock())
        tracker.imgsz, tracker.conf = 640, .15

        def predict(*args, **kwargs):
            tracker._torch.set_num_threads(8)
            return [SimpleNamespace(boxes=[], masks=None)]

        model = SimpleNamespace(names={0:'car'}, predict=predict)
        tracker.models = [('custom', model, None)]
        self.assertEqual(tracker.detect(np.zeros((32,48,3),np.uint8)), [])
        self.assertEqual([call.args[0] for call in tracker._torch.set_num_threads.call_args_list], [8,1])

    @unittest.skipUnless(importlib.util.find_spec('ultralytics'), 'YOLO environment required')
    def test_bytetrack_keeps_ids_across_short_occlusion(self):
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.engine.results import Boxes
        tracker=BYTETracker(SimpleNamespace(track_high_thresh=.25,track_low_thresh=.1,
                                            new_track_thresh=.25,track_buffer=6,match_thresh=.8,fuse_score=True))
        original=None
        for step in range(7):
            rows=[[10+step,20,30+step,50,.95,0],[90-step,20,110-step,50,.95,0]]
            if step==3:rows=rows[1:]
            found=tracker.update(Boxes(np.array(rows,np.float32),(100,160)))
            ids={int(row[4]) for row in found}
            if original is None:original=ids
            if step!=3:self.assertEqual(ids,original)
    def test_speed_uses_time_and_is_independent_of_sample_rate(self):
        speeds=[]
        for hz in (2,10):
            state=MotionState()
            for t in np.arange(0,5,1/hz):
                state.update(np.array([10+10*t,20,40+10*t,50]),float(t))
            speeds.append(state.speed)
            self.assertEqual(state.state,'moving')
        self.assertAlmostEqual(speeds[0],10,places=4)
        self.assertAlmostEqual(speeds[1],10,places=4)

    def test_stopped_car_survives_detection_jitter(self):
        state=MotionState()
        for i,t in enumerate(np.arange(0,6,.2)):
            jitter=(-1)**i*.4
            state.update(np.array([20+jitter,30,60+jitter,80]),float(t))
        self.assertEqual(state.state,'stationary')
        self.assertGreater(state.stop_s,4)

    def test_hidden_interval_is_not_counted_as_observed_stop(self):
        state=MotionState()
        for t in np.arange(0,5,.2):state.update(np.array([20,30,60,80]),float(t))
        state.update(np.array([20,30,60,80]),10.)
        self.assertEqual(state.state,'warming')
        self.assertEqual(state.stop_s,0)

    def test_parked_vehicle_cannot_be_prolonged_stop_candidate(self):
        state=MotionState(stationary_s=1.,incident_s=2.)
        for t in np.arange(0,8,.2):state.update(np.array([20,30,60,80]),float(t))
        self.assertEqual(state.state,'stationary')
        self.assertFalse(state.prior_motion)
        self.assertFalse(state.prolonged_stop_candidate)

    def test_candidate_needs_prior_movement_and_configured_stop_duration(self):
        state=MotionState(stationary_s=.8,incident_s=2.5)
        for t in np.arange(0,3,.2):state.update(np.array([20+10*t,30,60+10*t,80]),float(t))
        self.assertTrue(state.prior_motion)
        for t in np.arange(3,5,.2):state.update(np.array([50,30,90,80]),float(t))
        self.assertFalse(state.prolonged_stop_candidate)
        for t in np.arange(5,8,.2):state.update(np.array([50,30,90,80]),float(t))
        self.assertTrue(state.prolonged_stop_candidate)
        state.update(np.array([50,30,90,80]),10.)
        self.assertFalse(state.prior_motion)
        self.assertFalse(state.prolonged_stop_candidate)

    def test_configured_stationary_duration_does_not_change_speed(self):
        states=[MotionState(stationary_s=n) for n in (.5,5.)]
        for state in states:
            for t in np.arange(0,3,.2):state.update(np.array([20,30,60,80]),float(t))
        self.assertEqual(states[0].state,'stationary')
        self.assertEqual(states[1].state,'slow')
        self.assertEqual(states[0].speed,states[1].speed)

    def test_initially_parked_track_can_gain_prior_movement_after_driving(self):
        state=MotionState(stationary_s=1.,incident_s=2.)
        for t in np.arange(0,5,.2):state.update(np.array([20,30,60,80]),float(t))
        self.assertFalse(state.prior_motion)
        for t in np.arange(5,9,.2):state.update(np.array([20+15*(t-5),30,60+15*(t-5),80]),float(t))
        self.assertTrue(state.prior_motion)
        for t in np.arange(9,15,.2):state.update(np.array([80,30,120,80]),float(t))
        self.assertTrue(state.prolonged_stop_candidate)

    def test_expired_boxes_are_not_returned_between_inferences(self):
        tracker=VehicleTracker.__new__(VehicleTracker);tracker.hz=4
        vehicle=Vehicle(1,np.array([20,30,60,80]),'car',.9,None,MotionState(),2.,'test')
        tracker.current=[vehicle]
        self.assertEqual(tracker.visible(2.1),[vehicle])
        self.assertEqual(tracker.visible(2.5),[])
        self.assertEqual(len(track_row(vehicle,1,2.)),len(TRACK_FIELDS))


if __name__=='__main__':unittest.main()
