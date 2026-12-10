"""Opt-in canonical background with causal V3 residual camera refinement."""
from collections import Counter
import time

import numpy as np

from background_registration_refiner import (
    POLICY_VERSION, PROTOCOL_SHA256, PROTOCOL_CHAIN_SHA256, TranslationRefiner,
)
from registered_background import RegisteredBackground


def refinement_policy_metadata():
    """Portable provenance; no runtime path or external policy file required."""
    return dict(version=POLICY_VERSION, policy_sha256=PROTOCOL_SHA256,
                policy_chain_sha256=dict(PROTOCOL_CHAIN_SHA256),
                cadence='existing BG sampling counter, before core learning',
                pose='D_current_view_to_image @ A_reference_to_current',
                foreground='native causal foreground on fully known 3x3 neighborhoods',
                fit='exclude moving and safe native foreground; existing 10px support halo',
                protected='known safe native foreground intersect original frozen',
                public_tuple='unchanged nearest-neighbor donor tuple',
                learning_frozen='original mask, unchanged')


class RefinedBackground(RegisteredBackground):
    """Refine pose at BG sample time; preserve inherited learning/NN view.

    ``parts`` is the current unmodified road label map. The owner advances
    camera motion before the first BG read and calls update only on valid
    observations, using the same cut/invalid lifecycle as registered mode.
    """
    def __init__(self, fps, road, *, parts, **kwargs):
        super().__init__(fps, road, **kwargs)
        self.parts = np.array(parts, copy=True)
        if self.parts.shape != self.road.shape or not np.array_equal(self.parts >= 0, self.road):
            raise ValueError('Parts must exactly match the current unmodified road')
        self.parts.flags.writeable = False
        self.refiner = TranslationRefiner()
        self.refinement_counts = Counter()
        self.refinement_cpu_seconds = 0.
        self.last_refinement = None
        self.refinement_resets = 0

    def reset(self):
        super().reset()
        self.last_refinement = None
        self.refinement_resets += 1

    def metadata(self):
        return dict(refinement_policy_metadata(), counts=dict(self.refinement_counts),
                    cpu_seconds=self.refinement_cpu_seconds, resets=self.refinement_resets,
                    counter_scope='current background instance; counters span its resets')

    def update(self, gray, moving, frozen, frame=None):
        row = None
        if (self.core.i + 1) % self.core.step == 0:
            before_i = self.core.i
            predicted = self.reference_to_current
            public_background = self.bg
            public_known = self.trusted()
            started = time.process_time()
            preliminary_foreground, preliminary_known = self.foreground(
                gray, still_ref=~np.asarray(moving, bool) & ~np.asarray(frozen, bool))
            if not np.array_equal(preliminary_known, public_known):
                raise RuntimeError('Native preliminary known must equal public NN known')
            decision = self.refiner.estimate(
                public_background, gray, public_known, moving, frozen, self.parts,
                canonical_background=self.core.bg, canonical_known=self.core.trusted(),
                A_pred=predicted, preliminary_foreground=preliminary_foreground)
            cpu = time.process_time() - started
            self.refinement_cpu_seconds += cpu
            self.refinement_counts['attempts'] += 1
            self.refinement_counts[decision['reason']] += 1
            if decision['accepted']:
                self.refinement_counts['accepted'] += 1
                self.set_reference_to_current(np.asarray(decision['D_current_view_to_image']) @ predicted)
            row = dict(pre_core_i=before_i, bg_step=self.core.step,
                       accepted=decision['accepted'], reason=decision['reason'],
                       policy_version=POLICY_VERSION, policy_sha256=PROTOCOL_SHA256,
                       A_pred=predicted.tolist(), A_after=self.reference_to_current.tolist(),
                       applied_D=decision['D_current_view_to_image'], cpu_seconds=cpu,
                       candidate_translation_px=decision.get('candidate_translation_px'),
                       support=decision.get('support'), holdout=decision.get('holdout'),
                       coverage=decision.get('coverage'), mask_semantics=decision.get('mask_semantics'))
        # Accepted D is set before the inherited inverse pull/learning. Keep
        # original moving/frozen inputs: pose masks do not thaw background.
        super().update(gray, moving, frozen, frame=frame)
        if row is not None:
            row['post_core_i'] = self.core.i
            self.last_refinement = row
