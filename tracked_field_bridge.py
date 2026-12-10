"""Bridge a reconstructed traffic velocity field to existing display/statistics.

This estimates conditional velocity v, not the legacy occupancy-weighted q.
It never changes the observed vehicle mask, occupancy or measured-stop clock.
"""
from __future__ import annotations

import math
import numpy as np

from divergence_curl import DivCurl
from tracked_velocity_field import TrackVelocityObservation


def observed_track_points(rows, scale_xy, time_s):
    """Convert fresh, measured CSV/live rows from source to processing pixels."""
    scale = np.asarray(scale_xy, dtype=float)
    if scale.shape != (2,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Expected positive source-to-processing x/y scale')
    output = []
    for row in rows:
        flag = lambda key: str(row.get(key, False)).lower() in ('true', '1')
        if not flag('velocity_valid') or not flag('fresh_observation'):
            continue
        if int(row.get('support_area_px', 0)) <= 0 or int(row.get('part', -1)) < 0:
            continue
        stamp = float(row['time_s'])
        if not math.isfinite(stamp) or abs(stamp - time_s) > 1e-6:
            raise ValueError('Fresh track points must match the current source timestamp')
        xy = np.array([(float(row['x1_source_px']) + float(row['x2_source_px'])) / 2,
                       (float(row['y1_source_px']) + float(row['y2_source_px'])) / 2])
        velocity = np.array([float(row['vx_px_s']), float(row['vy_px_s'])])
        if not np.isfinite(xy).all() or not np.isfinite(velocity).all():
            raise ValueError('Valid track row contains nonfinite position or velocity')
        output.append(TrackVelocityObservation(
            track_id=int(row['track_id']), time_s=stamp, point_xy=tuple(xy * scale),
            velocity_xy_px_s=tuple(velocity * scale), confidence=float(row['confidence']),
            part=int(row['part']), velocity_valid=True))
    return output


class ReconstructedDivCurl(DivCurl):
    """DivCurl-compatible view with analytic derivatives in SOURCE coordinates.

    Grid arrows use processing px/frame as required by the existing renderer.
    Jacobians/div/curl are already 1/s and are never multiplied by FPS again.
    Temporal smoothing uses only supported consecutive fresh snapshots; a miss
    or expiry clears support and never turns unknown values into zeros.
    """
    field_quantity = 'conditional_velocity_v'
    field_estimator = 'per_part_local_affine_track_fit'
    # Display only: do not amplify floating point noise in a constant field.
    # Raw Jacobians/statistics remain unchanged; this is no detection threshold.
    display_derivative_floor = 1e-10

    def __init__(self, estimator, cell=24, memory=.9, fps=30.):
        if not math.isfinite(fps) or fps <= 0 or not 0 <= memory <= 1:
            raise ValueError('Expected positive finite FPS and memory in [0, 1]')
        self.estimator = estimator
        self.last_estimate = None
        super().__init__(cell, memory, fps)

    def reset(self):
        super().reset()
        self.estimator.reset()
        self.last_estimate = None
        self.derivative_support = None
        self._snapshot_time = None
        self._smooth_velocity = self._smooth_jacobian = self._smooth_support = None

    def update_observations(self, time_s, observations=None, valid=True):
        if not valid:
            self.reset()
            observations = []
        result = self.estimator.update(time_s, observations)
        self.last_estimate = result
        supported = (result.estimated_mask & np.isfinite(result.jacobian_source_per_s).all(axis=(-2, -1))
                     & np.isfinite(result.grid_velocity_px_s).all(axis=-1))
        if observations is not None or self._smooth_support is None:
            velocity = result.grid_velocity_px_s.copy()
            jacobian = result.jacobian_source_per_s.copy()
            if (self._smooth_support is not None and self._snapshot_time is not None
                    and time_s - self._snapshot_time <= self.estimator.settings.max_age_s + 1e-9):
                both = supported & self._smooth_support
                factor = self.memory ** (max(0., time_s - self._snapshot_time) * self.fps)
                velocity[both] = factor * self._smooth_velocity[both] + (1 - factor) * velocity[both]
                jacobian[both] = factor * self._smooth_jacobian[both] + (1 - factor) * jacobian[both]
            self._smooth_velocity, self._smooth_jacobian = velocity, jacobian
            self._smooth_support, self._snapshot_time = supported.copy(), time_s
        else:
            velocity, jacobian = self._smooth_velocity, self._smooth_jacobian
        self.derivative_support = supported
        self.active = supported.copy()
        self.grid = np.where(supported[..., None], velocity / self.fps, np.nan)
        self.state = self.grid.copy()
        self.div = np.where(supported, jacobian[..., 0, 0] + jacobian[..., 1, 1], np.nan)
        self.rot = np.where(supported, jacobian[..., 1, 0] - jacobian[..., 0, 1], np.nan)
        # 'cover' is display confidence in this view, not measured occupancy.
        self.cover = np.where(supported, result.confidence, 0.).astype(np.float32)
        if supported.any():
            div, rot = self.div[supported], np.abs(self.rot[supported])
            vals = div.mean(), div.min(), div.max(), rot.mean(), rot.max()
            self.stats = {key: float(value) for key, value in zip(self.STAT_KEYS, vals)}
            self.scale_div = max(self.display_derivative_floor,
                self._envelope(self.scale_div, float(np.percentile(np.abs(div), 99))))
            self.scale_rot = max(self.display_derivative_floor,
                self._envelope(self.scale_rot, float(np.percentile(rot, 99))))
            speed = np.linalg.norm(self.grid[supported], axis=1)
            self.scale_arrow = self._envelope(self.scale_arrow, float(np.percentile(speed, 95)))
        else:
            self.stats = dict.fromkeys(self.STAT_KEYS, float('nan'))
            self.scale_div = self.scale_rot = self.scale_arrow = 0.
            # Expired support must not survive the next fresh observation.
            self._smooth_support = supported.copy()
        self.stats['active_cells'] = int(supported.sum())
        return self

    def metadata(self):
        return {**self.estimator.metadata(), 'field_quantity': self.field_quantity,
                'derivative_coordinates': 'original source image pixels',
                'derivative_units': '1/s; FPS applied only to display arrows',
                'comparison_caution': 'Conditional velocity v differs from legacy occupancy-weighted q.',
                'observed_vehicle_support_changed': False,
                'temporal_memory_per_source_frame': self.memory,
                'display_derivative_floor_per_s': self.display_derivative_floor,
                'smoothing_policy': 'only consecutive valid fresh snapshots; never fill missing support'}
