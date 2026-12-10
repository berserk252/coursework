"""Canonical-coordinate background storage with a registered current view.

Transforms map processing-pixel centres from the original reference to the
current image. No transform estimation, neural inference, thresholds or road
annotation changes occur here. The imported BackgroundModel is supplied by the
caller (normally the frozen, quiet-only-bootstrap implementation).
"""
from __future__ import annotations

import cv2
import numpy as np

from bg_model import BackgroundModel as BaseBackground


class RegisteredBackground:
    """Keep one background/queue in reference coordinates; project donor tuples.

    Public unknown numerical fill follows BaseBackground (zero background,
    count and variance); it is always accompanied by trusted()==False. A zero
    fill is not an observed empty road. projection_valid is geometric validity;
    trusted() additionally requires a sufficiently supported reference donor.
    """

    def __init__(self, fps, road, **kwargs):
        self._road = np.array(road, dtype=bool, copy=True)
        if self._road.ndim != 2 or not self._road.size:
            raise ValueError('road must be a nonempty 2D mask')
        self._road.flags.writeable = False
        self.H, self.W = self._road.shape
        self.core = BaseBackground(fps, self._road.copy(), **kwargs)
        yy, xx = np.indices(self._road.shape, dtype=np.float64)
        self._xx, self._yy = xx, yy
        self._identity = np.eye(3, dtype=np.float64)
        self._A = self._identity.copy()
        self._inverse = self._identity.copy()
        self._mapping_dirty = True
        self._view_dirty = True
        self._view = None

    @property
    def road(self):
        return self._road

    @property
    def reference_to_current(self):
        return self._A.copy()

    @staticmethod
    def _matrix(matrix):
        value = np.asarray(matrix, dtype=np.float64)
        if value.shape == (2, 3):
            value = np.vstack((value, [0., 0., 1.]))
        if value.shape != (3, 3) or not np.isfinite(value).all():
            raise ValueError('camera transform must be finite 2x3 or 3x3 affine')
        if not np.allclose(value[2], [0., 0., 1.], rtol=0., atol=1e-12):
            raise ValueError('only affine camera transforms are supported')
        value = value.copy()
        value[2] = [0., 0., 1.]
        if abs(np.linalg.det(value[:2, :2])) <= np.finfo(np.float64).eps:
            raise ValueError('camera transform must be invertible')
        return value

    def set_reference_to_current(self, matrix):
        """Set an absolute reference->current transform; never rebase history."""
        value = self._matrix(matrix)
        inverse = np.linalg.inv(value)
        if not np.isfinite(inverse).all():
            raise ValueError('camera inverse is not finite')
        self._A, self._inverse = value, inverse
        self._mapping_dirty = self._view_dirty = True
        return self.reference_to_current

    def advance_camera(self, previous_to_current):
        """Compose A_new=M_previous_to_current @ A_old; None holds A."""
        if previous_to_current is None:
            return self.reference_to_current
        return self.set_reference_to_current(self._matrix(previous_to_current) @ self._A)

    def reset(self):
        self.core.reset()
        self._A = self._identity.copy()
        self._inverse = self._identity.copy()
        self._mapping_dirty = self._view_dirty = True

    def _is_identity(self):
        return np.array_equal(self._A, self._identity)

    def invalidate_projection(self):
        """Call after intentional external modification of the test/probe core."""
        self._view_dirty = True

    def _bounds(self, matrix):
        x = matrix[0, 0]*self._xx + matrix[0, 1]*self._yy + matrix[0, 2]
        y = matrix[1, 0]*self._xx + matrix[1, 1]*self._yy + matrix[1, 2]
        return (x >= 0.) & (x <= self.W-1) & (y >= 0.) & (y <= self.H-1)

    def _mapping(self):
        if not self._mapping_dirty:
            return
        # One nearest-neighbour donor index supplies intensity, count, variance
        # and boolean state together. Unknown donors never borrow known stats.
        indices = (np.arange(self.H*self.W, dtype=np.float64)+1).reshape(self.H, self.W)
        donors = cv2.warpAffine(indices, self._A[:2], (self.W, self.H),
                                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=0).astype(np.int64)-1
        self._donors = np.clip(donors, 0, self.H*self.W-1)
        domain = self.core.road.ravel()[self._donors]
        self._projection_valid = (donors >= 0) & self._bounds(self._inverse) & domain & self._road
        self._input_valid = self._bounds(self._A)
        # Do not learn pixels currently outside the untouched manual road.
        # The incoming image is pulled with bilinear interpolation: every
        # contributing donor must be a road pixel, not merely its nearest one.
        current_road_at_reference = cv2.warpAffine(self._road.astype(np.float32), self._inverse[:2],
            (self.W, self.H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)>=1.-1e-6
        self._input_valid &= current_road_at_reference
        self._mapping_dirty = False

    @property
    def projection_valid(self):
        if self._is_identity():
            return self._road.copy()
        self._mapping()
        return self._projection_valid.copy()

    def _project(self, values):
        projected = values.ravel()[self._donors].copy()
        projected[~self._projection_valid] = 0
        return projected

    def _current_view(self):
        if self._is_identity():
            return self.core
        self._mapping()
        if self._view_dirty:
            # Base methods need only these fields. This is a comparison view,
            # never another model with a second queue or a learning lifecycle.
            view = object.__new__(BaseBackground)
            view.road = self._road
            view.min_cnt = self.core.min_cnt
            view.diff_thr = self.core.diff_thr
            view.std_max = self.core.std_max
            for name in ('bg', 'cnt', 'var', 'recovered', 'newly_recovered'):
                setattr(view, name, self._project(getattr(self.core, name)))
            self._view = view
            self._view_dirty = False
        return self._view

    @property
    def bg(self): return self._current_view().bg
    @property
    def cnt(self): return self._current_view().cnt
    @property
    def var(self): return self._current_view().var
    @property
    def recovered(self): return self._current_view().recovered
    @property
    def newly_recovered(self): return self._current_view().newly_recovered
    @property
    def min_cnt(self): return self.core.min_cnt
    @property
    def std_max(self): return self.core.std_max
    @property
    def diff_thr(self): return self.core.diff_thr

    @staticmethod
    def smooth(gray):
        return BaseBackground.smooth(gray)

    def _offset(self, gray, reference):
        return self._current_view()._offset(gray, reference)

    def trusted(self):
        return self._current_view().trusted() & self._road

    def coverage(self, region):
        return float(self.trusted()[region].mean()) if region.any() else 0.

    def foreground(self, gray, still_ref=None):
        return self._current_view().foreground(gray, still_ref)

    def compare(self, gray, region, still_ref=None):
        return self._current_view().compare(gray, region, still_ref)

    def empty_cells(self, gray, cell, gh, gw, frac_thr=.25, still_ref=None):
        return self._current_view().empty_cells(gray, cell, gh, gw, frac_thr, still_ref)

    def _to_reference(self, image, interpolation):
        return cv2.warpAffine(image, self._inverse[:2], (self.W, self.H),
                              flags=interpolation, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def update(self, gray, moving, frozen, frame=None):
        if np.shape(gray) != (self.H, self.W) or np.shape(moving) != (self.H, self.W) or np.shape(frozen) != (self.H, self.W):
            raise ValueError('observation masks must match the reference image dimensions')
        if frame is not None and np.shape(frame) != (self.H, self.W, 3):
            raise ValueError('BGR frame must match the reference image dimensions')
        if self._is_identity():
            self.core.update(gray, moving, frozen, frame=frame)
        else:
            self._mapping()
            inverse_gray = self._to_reference(gray, cv2.INTER_LINEAR)
            inverse_frame = self._to_reference(frame, cv2.INTER_LINEAR) if frame is not None else None
            # Any moving/protected bilinear donor protects the reference pixel.
            # Nearest masks can completely miss a thin donor under downsampling
            # while its intensity still enters the pulled observation.
            inverse_moving = self._to_reference(np.asarray(moving, bool).astype(np.float32), cv2.INTER_LINEAR)>0
            inverse_frozen = self._to_reference(np.asarray(frozen, bool).astype(np.float32), cv2.INTER_LINEAR)>0
            invalid = ~self._input_valid
            inverse_moving |= invalid
            inverse_frozen |= invalid
            self.core.update(inverse_gray, inverse_moving, inverse_frozen, frame=inverse_frame)
        self._view_dirty = True
