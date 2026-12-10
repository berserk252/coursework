"""Research-only causal stop clocks and whole-region confirmation.

The caller observes immediately AFTER ForegroundObjects.update, including
invalid/cut frames. quiet is exactly FO.gap == 0; moving is FO.motion_hold > 0.
FO.age and FO body/ID tracking are not modified. No neural model, background,
road, flow or incident threshold changes occur here.
"""
from dataclasses import replace
import math

import cv2
import numpy as np

from foreground_objects import FlowRegionConfirmation, link_flow_regions


class CurrentStationaryConfirmationV2(FlowRegionConfirmation):
    def __init__(self, incident_s=20., *, fps, candidate_s):
        self.fps = float(fps)
        if not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError('fps must be positive and finite')
        self.candidate_s = float(candidate_s)
        if not math.isfinite(self.candidate_s) or not 0 <= self.candidate_s <= incident_s:
            raise ValueError('candidate_s must be finite and between zero and incident_s')
        self.stop_age = None
        self.previous_quiet = None
        self.last_frame = None
        self.last_t = None
        self.observed_t = None
        self.observation_valid = False
        self.last_gate = []
        super().__init__(incident_s)

    def reset(self):
        super().reset()
        if self.stop_age is not None:
            self.stop_age.fill(0.)
            self.previous_quiet.fill(False)
        self.last_frame = self.last_t = self.observed_t = None
        self.observation_valid = False
        self.last_gate = []

    def forget_background(self, cleared):
        super().forget_background(cleared)
        if self.stop_age is not None:
            if np.shape(cleared) != self.stop_age.shape:
                raise ValueError('cleared background must match stop clocks')
            self.stop_age[cleared] = 0.
            self.previous_quiet[cleared] = False

    def observe_stop_evidence(self, *, quiet, known, moving, t, dt, frame_index,
                              valid=True, cut=False):
        """Observe one source frame after FO updates its gap and motion hold.

        Durations integrate only BETWEEN consecutive eligible observations.
        The first quiet sample contributes zero duration. A frame/time gap,
        invalid/cut or missing observation resets clocks and anchors. Pixel
        motion, unknown or not-quiet resets the corresponding fresh clock.
        dt is the actual causal dt used by FO, not wall-clock processing time.
        """
        known = np.asarray(known, dtype=bool)
        quiet = np.asarray(quiet, dtype=bool)
        moving = np.asarray(moving, dtype=bool)
        if known.ndim != 2 or quiet.shape != known.shape or moving.shape != known.shape:
            raise ValueError('quiet/known/moving must share a processing image')
        t, dt = float(t), float(dt)
        if not math.isfinite(t) or not math.isfinite(dt) or dt < 0:
            raise ValueError('source time and causal dt must be finite; dt nonnegative')
        if not isinstance(frame_index, (int, np.integer)) or frame_index < 0:
            raise ValueError('frame_index must be a nonnegative source index')
        if self.stop_age is None:
            self.stop_age = np.zeros(known.shape, dtype=np.float64)
            self.previous_quiet = np.zeros(known.shape, dtype=bool)
        elif known.shape != self.stop_age.shape:
            raise ValueError('shape change requires a new confirmation instance')
        tolerance = max(1e-9, 1e-7 / self.fps)
        period = 1. / self.fps
        consecutive = (self.last_frame is not None and frame_index == self.last_frame + 1
                       and self.last_t is not None and t > self.last_t
                       and abs((t - self.last_t) - period) <= tolerance
                       and abs(dt - (t - self.last_t)) <= tolerance)
        # Explicit missing frames and repeated/reordered calls cannot donate
        # elapsed time. A valid current sample may start a new zero-age run.
        if cut or not valid or not consecutive:
            self.stop_age.fill(0.)
            self.previous_quiet.fill(False)
            self.anchors.clear()
        eligible = quiet & known & ~moving if valid and not cut else np.zeros_like(known)
        if consecutive and valid and not cut:
            self.stop_age = np.where(eligible & self.previous_quiet,
                                     self.stop_age + (t - self.last_t), 0.)
        self.previous_quiet = eligible.copy()
        self.last_frame, self.last_t, self.observed_t = int(frame_index), t, t
        self.observation_valid = bool(valid and not cut)
        return self.stop_age.copy()

    def _support(self, mask, known):
        mask = np.asarray(mask, dtype=bool)
        area = int(mask.sum())
        quiet = mask & known & self.previous_quiet
        # One scale-independent majority, retaining the frozen minimum count.
        matured = quiet & (self.stop_age + 1e-9 >= self.incident_s)
        candidate = quiet & (self.stop_age + 1e-9 >= self.candidate_s)
        q, n = int(quiet.sum()), int(matured.sum())
        required = max(20, math.ceil(.5 * area))
        duration = (float(np.partition(self.stop_age[quiet], q-required)[q-required])
                    if q >= required else 0.)
        return dict(area=area, quiet_pixels=q, fresh_stop_pixels=n,
                    fresh_candidate_pixels=int(candidate.sum()),
                    required_support_pixels=required, fresh_support_duration_s=duration,
                    quiet_majority=q >= 20 and q >= .5 * area,
                    candidate_duration_supported=int(candidate.sum()) >= 20 and int(candidate.sum()) >= .5 * area,
                    stationary_duration_supported=n >= 20 and n >= .5 * area)

    @staticmethod
    def _object_id(hole):
        return hole.id // 2 if hole.incident else (hole.id - 1) // 2

    def update(self, holes, objects, labels, cell, t, foreground, known):
        if self.observed_t is None or not math.isclose(float(t), self.observed_t, rel_tol=0., abs_tol=1e-9):
            raise ValueError('observe_stop_evidence for this source frame is required first')
        if not self.observation_valid:
            return []
        if labels.shape != self.stop_age.shape or np.shape(known) != labels.shape:
            raise ValueError('confirmation geometry must match stop clocks')
        known = np.asarray(known, dtype=bool)
        eligible, candidates = [], []
        self.last_gate = []
        traces = {}
        for obj in objects:
            support = self._support(obj.mask, known)
            trace = dict(id=int(obj.id), lifetime_age_s=float(obj.age_s),
                         lifetime_observed_s=float(obj.observed_s), **support)
            traces[obj.id] = trace
            self.last_gate.append(trace)
            if support['quiet_majority'] and support['stationary_duration_supported']:
                eligible.append(obj)
            else:
                self.anchors.pop(2 * obj.id + 1, None)
                if support['quiet_majority'] and support['candidate_duration_supported']:
                    candidates.append(obj)
        proposed = super().update(holes, eligible, labels, cell, t, foreground, known)
        rejected = set()
        red_durations = {}
        for region in proposed:
            if not region.incident:
                continue
            ident = self._object_id(region)
            n, components = cv2.connectedComponents(np.asarray(region.mask, dtype=np.uint8), connectivity=8)
            supports = [self._support(components == i, known) for i in range(1, n)]
            traces[ident]['bounded_red_components'] = supports
            red_durations[id(region)] = min((s['fresh_support_duration_s'] for s in supports), default=0.)
            if not supports or any(not s['stationary_duration_supported'] for s in supports):
                rejected.add(ident)
                self.anchors.pop(2 * ident + 1, None)
                traces[ident]['bounded_red_rejected'] = True
        # Reject a whole unsupported red proposal. No sparse pixel clipping:
        # recover the complete orange body once, using its odd namespace ID.
        output = [replace(r, idle_s=(red_durations[id(r)] if r.incident
                                     else self._support(r.mask, known)['fresh_support_duration_s']))
                  for r in proposed if self._object_id(r) not in rejected]
        candidates.extend(obj for obj in eligible if obj.id in rejected)
        output.extend(replace(r, idle_s=self._support(r.mask, known)['fresh_support_duration_s'])
                      for r in link_flow_regions(holes, candidates, labels, cell, incident_s=math.inf))
        kept = []
        for region in output:
            if not region.incident:
                support = self._support(region.mask, known)
                publish = support['quiet_majority'] and support['candidate_duration_supported']
                traces[self._object_id(region)].setdefault('orange_proposals', []).append(
                    dict(id=int(region.id), published=publish, **support))
                if not publish:
                    continue
            kept.append(region)
        output = kept
        for region in output:
            traces[self._object_id(region)].setdefault('published_regions', []).append(dict(
                id=int(region.id), incident=bool(region.incident),
                fresh_idle_s=float(region.idle_s), lifetime_age_s=float(region.age_s),
                lifetime_observed_s=float(region.observed_s),
                confirmation_s=(float(region.confirmation_s) if math.isfinite(region.confirmation_s) else None)))
        return output

    def finalize_visible_regions(self, regions, known):
        """Revalidate final masks after spatial cropping and refresh display time.

        Same support and thresholds as update; keep or omit each complete
        proposal. The archived af6 research algorithm is otherwise unchanged.
        """
        if not self.observation_valid:
            return []
        known = np.asarray(known, dtype=bool)
        if known.shape != self.stop_age.shape:
            raise ValueError('final visible regions must match fresh stop clocks')
        result = []
        self.last_terminal_gate = []
        for region in regions:
            if region.incident:
                n, labels = cv2.connectedComponents(np.asarray(region.mask, np.uint8), connectivity=8)
                supports = [self._support(labels == i, known) for i in range(1, n)]
                keep = bool(supports) and all(s['stationary_duration_supported'] for s in supports)
                duration = min((s['fresh_support_duration_s'] for s in supports), default=0.)
                if not keep:
                    self.anchors.pop(2 * self._object_id(region) + 1, None)
            else:
                supports = [self._support(region.mask, known)]
                keep = supports[0]['quiet_majority'] and supports[0]['candidate_duration_supported']
                duration = supports[0]['fresh_support_duration_s']
            self.last_terminal_gate.append(dict(id=int(region.id), incident=bool(region.incident),
                                                published=keep, supports=supports))
            if keep:
                result.append(replace(region, idle_s=duration))
        return result
