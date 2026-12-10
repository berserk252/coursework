"""Unpromoted source-reference camera adapter for RegisteredBackground.

The caller advances the camera before current-frame BG reads, then uses the
unchanged inherited BG/foreground APIs. No research files are read at runtime.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import cv2
import numpy as np

from camera_v3 import estimate as estimate_camera
from reference_camera_policy import POLICY, FROZEN_PROTOCOL_SHA256
from registered_background import RegisteredBackground


def _initialize_camera_thread():
    cv2.ocl.setUseOpenCL(False)


class ReferenceRegisteredBackground(RegisteredBackground):
    """Source-image pose correction; learned BG/unknown tuples remain inherited."""

    def __init__(self, fps, road, *, labels=None, **kwargs):
        super().__init__(fps, road, **kwargs)
        labels = np.where(self.road, 0, -1) if labels is None else np.asarray(labels)
        if labels.shape != self.road.shape or not np.array_equal(labels >= 0, self.road):
            raise ValueError('Untouched manual labels must match the inherited road mask')
        self._camera_labels = np.array(labels, copy=True)
        self._camera_labels.flags.writeable = False
        self._source_reference = None
        self._core_ring = self.core.ring
        self._policy = deepcopy(POLICY)
        self._last_camera_decision = None
        self._camera_advances = 0
        cv2.ocl.setUseOpenCL(False)
        self._camera_executor = ThreadPoolExecutor(max_workers=1,
            thread_name_prefix='source-reference-camera', initializer=_initialize_camera_thread)

    @property
    def source_reference(self):
        return None if self._source_reference is None else self._source_reference.copy()

    @property
    def camera_diagnostic(self):
        return deepcopy(self._last_camera_decision)

    def reset(self):
        super().reset()
        self._source_reference = None
        self._core_ring = self.core.ring
        self._last_camera_decision = None
        self._camera_advances = 0

    def advance_camera(self, previous_to_current, current_gray, previous_gray):
        if self._camera_executor is None:
            raise RuntimeError('Reference camera executor is closed')
        current_gray, previous_gray = np.asarray(current_gray), np.asarray(previous_gray)
        if any(gray.dtype != np.uint8 or gray.shape != (self.H, self.W) or gray.ndim != 2
               for gray in (current_gray, previous_gray)):
            raise ValueError('Current and previous uint8 grayscale must match BG dimensions')
        if previous_to_current is not None:
            previous_to_current = self._matrix(previous_to_current)
        # BaseBackground.reset creates a new queue. Public reset handles this
        # normally; also recognize an explicit core reset before composing A.
        if self.core.ring is not self._core_ring:
            self.reset()
        if self._source_reference is None:
            self._source_reference = previous_gray.copy()
            self._source_reference.flags.writeable = False
        predicted = super().advance_camera(previous_to_current)
        self._camera_advances += 1
        diagnostic = dict(attempted=False, accepted=False, reason='between_background_samples',
            advance_index=self._camera_advances, core_index=self.core.i,
            predicted_reference_to_current=predicted.tolist(), reference_to_current=predicted.tolist())
        if (self.core.i + 1) % self.core.step == 0:
            # The ENTIRE frozen geometric+photometric estimate runs on the
            # dedicated RNG thread. Main waits before any current-frame BG read.
            decision = self._camera_executor.submit(estimate_camera,
                self._source_reference, current_gray.copy(), self._camera_labels,
                predicted.copy(), self._policy).result()
            if decision['accepted']:
                self.set_reference_to_current(decision['output_matrix'])
            diagnostic.update(attempted=True, accepted=bool(decision['accepted']),
                reason=decision['reason'], solver=decision,
                reference_to_current=self.reference_to_current.tolist())
        self._last_camera_decision = diagnostic
        return self.reference_to_current

    @staticmethod
    def reference_camera_metadata():
        return dict(mode='source_reference_klt',
            protocol_sha256=FROZEN_PROTOCOL_SHA256, policy=deepcopy(POLICY),
            source='first previous_gray after BG initialization/reset; fixed thereafter',
            cadence='every prospective inherited BG sample',
            prior='M_previous_to_current @ last_BG_reference_to_current',
            rejection='retain predicted pose; do not substitute identity',
            executor_workers=1, main_waits_result=True, opencv_threads=cv2.getNumThreads(), opencl_enabled=False,
            learned_background='unchanged inherited model; source image is pose input only')

    def close(self):
        if self._camera_executor is not None:
            self._camera_executor.shutdown(wait=True, cancel_futures=True)
            self._camera_executor = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


SourceReferenceRegisteredBackground = ReferenceRegisteredBackground
