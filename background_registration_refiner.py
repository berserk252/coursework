"""Causal residual camera translation, opt-in background registration policy V3.

Numerics match the frozen V3 single-canonical-projection estimator. Parameters
are embedded so this module has no external policy files or machine paths.
No object/event labels, final alarms, future images or neural dependencies enter
this estimator. Rejected proposals always apply the identity transform.
"""
import cv2
import numpy as np

POLICY_VERSION = 'causal_native_foreground_safe3_v3'
PROTOCOL_SHA256 = '6ba5e494f56550750fca28b4cfe88fccd4ae2b2031c6307f9e598733752fb224'
REFERENCE_IMPLEMENTATION_SHA256 = '7fa54cb05a6eab780cadef7fc08b50066ee82478ed95a1fdf6382c63b5517055'
PROTOCOL_CHAIN_SHA256 = {'protocol_v1.json': '6faba24fa1f4f67adb0e224d6eddb6c69894a89693666e498922f5fcb97c6238',
 'protocol_v2_single_projection.json': '42f61b08318d2bb65783c01fa7352aa29678a3db44627f10353da2253d96c612',
 'protocol_v3_mask_semantics.json': 'be8793c874b1fda8b9ce1529db1857d83e9c1fbcb2dcb6783d81fcfcee535c2f',
 'protocol_v3_safe3_addendum.json': '6ba5e494f56550750fca28b4cfe88fccd4ae2b2031c6307f9e598733752fb224'}
# Keep the parent policy verbatim, including its historical mask descriptions.
# The V3 addenda above replace those two mask semantics in estimate(): fit uses
# safe native foreground, and protection uses that foreground intersect frozen.
# Numerical fit/acceptance constants remain the unmodified parent values.
P = {'quantity': 'translation of current projected pre-learning background view B '
             'to current image G',
 'sampling': 'exact float64 bilinear intensity and analytic derivatives, not '
             'OpenCV quantized remap',
 'max_translation_px': 8.0,
 'support_halo_px': 10,
 'tile_px': 64,
 'training_tile_parity': 0,
 'holdout_tile_parity': 1,
 'minimum_pixels_each_split': 1024,
 'minimum_span_fraction_each_axis': 0.25,
 'minimum_holdout_tiles': 3,
 'minimum_pixels_per_holdout_tile': 64,
 'minimum_texture_std_8bit': 2.0,
 'maximum_normalized_jacobian_condition': 10000.0,
 'huber_delta_sigma': 1.345,
 'robust_sigma_mad_multiplier': 1.4826,
 'robust_sigma_floor_8bit': 1.0,
 'photo_gain_bounds': [0.5, 2.0],
 'photo_offset_bounds_8bit': [-64.0, 64.0],
 'photo_fit_max_iterations': 20,
 'photo_fit_epsilon': 1e-06,
 'maximum_iterations': 50,
 'maximum_translation_step_px': 1.0,
 'initial_lm_diagonal_factor': 0.001,
 'line_search_factors': [1.0,
                         0.5,
                         0.25,
                         0.125,
                         0.0625,
                         0.03125,
                         0.015625,
                         0.0078125],
 'converged_translation_step_px': 0.02,
 'converged_relative_loss': 1e-05,
 'line_search_relative_numerical_tolerance': 1e-09,
 'mask': 'known_pre & road & ~moving & ~frozen, eroded with fixed halo '
         'separately within each manual-road component and train/holdout tile; '
         'no red/alarms/GT/ROI input',
 'donors': 'ALL four bilinear donors must be known, inside road and in the '
           'query road component'}
Q = {'require_optimizer_convergence': True,
 'require_finite_conditioned_interior_solution': True,
 'minimum_holdout_huber_loss_improvement_fraction': 0.05,
 'holdout_p90_residual_must_not_increase': True,
 'holdout_strict_majority_tiles_must_not_worsen': True,
 'minimum_global_known_overlap_fraction': 0.95,
 'all_previously_known_frozen_pixels_must_remain_known': True,
 'photo_nuisance': 'H0 zero-translation and H1 candidate each fit gain/offset '
                   'only on training pixels; neither nuisance fit is applied '
                   'to background state',
 'failure': 'identity correction with explicit rejection reason; never reuse '
            'an unaccepted iterate'}


def describe_known_loss(known, parts, translation, frozen=None):
    known=np.asarray(known,bool);components=component_labels(parts);height,width=known.shape
    y,x=np.nonzero(known&(components>0));query=components[y,x]
    sx,sy=x-translation[0],y-translation[1]
    x0,y0=np.floor(sx).astype(int),np.floor(sy).astype(int);wx,wy=sx-x0,sy-y0
    reasons={key:np.zeros(len(x),bool) for key in ('image_boundary','road_boundary_or_hole','different_component','untrusted_donor')}
    for xx,yy,w in [(x0,y0,(1-wx)*(1-wy)),(x0+1,y0,wx*(1-wy)),(x0,y0+1,(1-wx)*wy),(x0+1,y0+1,wx*wy)]:
        active=w>1e-12;inside=(xx>=0)&(xx<width)&(yy>=0)&(yy<height);cx,cy=np.clip(xx,0,width-1),np.clip(yy,0,height-1)
        source=components[cy,cx]
        reasons['image_boundary']|=active&~inside
        reasons['road_boundary_or_hole']|=active&inside&(source==0)
        reasons['different_component']|=active&inside&(source>0)&(source!=query)
        reasons['untrusted_donor']|=active&inside&(source==query)&~known[cy,cx]
    lost=np.zeros(len(x),bool)
    for mask in reasons.values():lost|=mask
    primary={};unassigned=lost.copy()
    for key,mask in reasons.items():
        chosen=unassigned&mask;primary[key]=int(chosen.sum());unassigned&=~chosen
    def locations(mask):
        xx,yy=x[mask],y[mask]
        if not len(xx):return dict(count=0,bbox_xyxy_inclusive=None,first64_xy=[],distance_to_image_edge_px=None)
        distance=np.minimum.reduce([xx,width-1-xx,yy,height-1-yy])
        return dict(count=len(xx),bbox_xyxy_inclusive=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())],
                    first64_xy=np.column_stack([xx,yy])[:64].tolist(),
                    distance_to_image_edge_px=dict(min=int(distance.min()),median=float(np.median(distance)),max=int(distance.max())))
    protected=None if frozen is None else np.asarray(frozen,bool)[y,x]&lost
    return dict(previous_known_pixels=len(x),lost_known=locations(lost),
                reason_counts_overlapping={key:int(mask.sum()) for key,mask in reasons.items()},
                primary_reason_counts_disjoint=primary,
                exact_frozen_available=frozen is not None,
                lost_known_frozen=None if protected is None else locations(protected),
                semantics='Same current-view ALL-bilinear-known/component coverage guard as v1; no red/GT/ROI input. Untrusted donor denotes donor-confidence failure, not image/road boundary.')


def huber(residual, delta):
    absolute = np.abs(residual)
    return np.where(absolute <= delta, .5 * residual**2,
                    delta * (absolute - .5 * delta))


def robust_weights(residual, delta):
    return np.minimum(1., delta / np.maximum(np.abs(residual), 1e-12))


def photo_fit(values, observed, delta, start=(1., 0.)):
    """Same training-only nuisance family under zero and shifted hypotheses."""
    a, b = map(float, start)
    for _ in range(P['photo_fit_max_iterations']):
        weights = robust_weights(a * values + b - observed, delta)
        weights /= weights.sum()
        vx, vy = weights @ values, weights @ observed
        centered = values - vx
        variance = weights @ centered**2
        if variance <= 1e-12:
            return None
        new_a = float(np.clip((weights @ (centered * (observed-vy))) / variance,
                              *P['photo_gain_bounds']))
        new_b = float(np.clip(vy - new_a * vx, *P['photo_offset_bounds_8bit']))
        if max(abs(new_a-a), abs(new_b-b)) < P['photo_fit_epsilon']:
            a, b = new_a, new_b
            break
        a, b = new_a, new_b
    return a, b


def exact_bilinear(image, x, y, known=None, components=None, query_component=None):
    """Bilinear value/Jacobian, with ALL nonzero contributors validated."""
    image = np.asarray(image)
    height, width = image.shape
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    wx, wy = x-x0, y-y0
    coords = [(x0, y0), (x0+1, y0), (x0, y0+1), (x0+1, y0+1)]
    weights = [(1-wx)*(1-wy), wx*(1-wy), (1-wx)*wy, wx*wy]
    valid = np.ones(np.shape(x), bool)
    values, donor_indices = [], []
    for (xx, yy), weight in zip(coords, weights):
        inside = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
        cx, cy = np.clip(xx, 0, width-1), np.clip(yy, 0, height-1)
        good = inside.copy()
        if known is not None:
            good &= known[cy, cx]
        if components is not None:
            good &= components[cy, cx] == query_component
        valid &= (weight <= 1e-12) | good
        values.append(image[cy, cx].astype(np.float64))
        donor_indices.append((cy, cx))
    v00, v10, v01, v11 = values
    result = sum(weight * value for weight, value in zip(weights, values))
    dx = (1-wy)*(v10-v00) + wy*(v11-v01)
    dy = (1-wx)*(v01-v00) + wx*(v11-v10)
    return result, dx, dy, valid, donor_indices, weights


def component_labels(parts):
    parts = np.asarray(parts)
    if parts.dtype == bool:
        parts = np.where(parts, 0, -1)
    result = np.zeros(parts.shape, np.int32)
    offset = 0
    for part in np.unique(parts[parts >= 0]):
        count, labels = cv2.connectedComponents((parts == part).astype(np.uint8), connectivity=8)
        selected = labels > 0
        result[selected] = labels[selected] + offset
        offset += count-1
    return result


def coherent_bilinear_view(background, count, variance, trusted, parts, matrix):
    """A-held-fixed anti-alias control from canonical tuples, never a refiner.

    Min donor count and max donor temporal variance are conservative: for
    weights summing to one, the variance of a weighted sum cannot exceed the
    largest variance, even without assuming independent donor errors.
    """
    height, width = background.shape
    yy, xx = np.indices(background.shape, dtype=float)
    inverse = np.linalg.inv(matrix)
    sx = inverse[0, 0]*xx + inverse[0, 1]*yy + inverse[0, 2]
    sy = inverse[1, 0]*xx + inverse[1, 1]*yy + inverse[1, 2]
    components = component_labels(parts)
    values, _, _, valid, donors, weights = exact_bilinear(
        background, sx, sy, trusted, components, components)
    valid &= components > 0
    low = np.full(background.shape, np.inf)
    high = np.zeros(background.shape)
    for (cy, cx), weight in zip(donors, weights):
        selected = weight > 1e-12
        low = np.minimum(low, np.where(selected, count[cy, cx], np.inf))
        high = np.maximum(high, np.where(selected, variance[cy, cx], 0.))
    return (np.where(valid, values, 0.).astype(np.float32),
            np.where(valid, low, 0.).astype(np.float32),
            np.where(valid, high, 0.).astype(np.float32), valid)


class TranslationRefiner:
    def __init__(self):
        self._parts = None
        self._components = None

    def _components_for(self, parts):
        if self._parts is None or not np.array_equal(parts, self._parts):
            self._parts = np.array(parts, copy=True)
            self._components = component_labels(parts)
        return self._components

    def estimate(self, background, current, known, moving, frozen, parts,
                 *, valid=True, cut=False, offline_missing_frozen=False,
                 canonical_background=None, canonical_known=None, A_pred=None, preliminary_foreground=None):
        result = dict(accepted=False, reason=None, protocol_sha256=PROTOCOL_SHA256,
                      D_current_view_to_image=np.eye(3).tolist(),
                      causal_inputs_complete=frozen is not None,
                      offline_missing_frozen=offline_missing_frozen,
                      iteration_trace=[])
        def reject(reason):
            result['reason'] = reason
            return result
        if not valid or cut:
            return reject('invalid_or_cut')
        if preliminary_foreground is None:
            return reject('missing_causal_preliminary_foreground')
        if frozen is None:
            if not offline_missing_frozen:
                return reject('missing_causal_frozen_mask')
            frozen = np.zeros_like(known, dtype=bool)
        b, g = np.asarray(background, float), np.asarray(current, float)
        known, moving, frozen = (np.asarray(x, bool) for x in (known, moving, frozen))
        parts = np.asarray(parts)
        if b.ndim != 2 or any(x.shape != b.shape for x in (g, known, moving, frozen, parts)):
            raise ValueError('All images/masks/parts must share one 2D processing grid')
        if not np.isfinite(b).all() or not np.isfinite(g).all():
            raise ValueError('Intensity arrays must be finite; unknown is represented by mask')
        comp = self._components_for(parts)
        road = comp > 0
        public_known = known.copy()
        canonical = b if canonical_background is None else np.asarray(canonical_background, float)
        canonical_trusted = known if canonical_known is None else np.asarray(canonical_known, bool)
        predicted = np.eye(3) if A_pred is None else np.asarray(A_pred, float)
        if canonical.shape != b.shape or canonical_trusted.shape != b.shape:
            raise ValueError('Canonical arrays must match processing grid')
        if predicted.shape != (3,3) or not np.isfinite(predicted).all():
            return reject('invalid_predicted_pose')
        try:
            C = np.linalg.inv(predicted)
        except np.linalg.LinAlgError:
            return reject('singular_predicted_pose')
        if not np.allclose(C[2], [0.,0.,1.], rtol=0., atol=1e-12):
            return reject('non_affine_predicted_pose')
        py, px = np.indices(b.shape, dtype=float)
        cx = C[0,0]*px + C[0,1]*py + C[0,2]
        cy = C[1,0]*px + C[1,1]*py + C[1,2]
        _, _, _, canonical_pose_valid, _, _ = exact_bilinear(
            canonical, cx, cy, canonical_trusted & road, comp, comp)
        known = public_known & canonical_pose_valid
        result.update(intensity_supplier='one_exact_canonical_pull_inverse_D_times_A',
            predicted_reference_to_current=predicted.tolist(),
            public_known_pixels=int(public_known.sum()),
            pose_all_donor_known_pixels=int(known.sum()))
        preliminary_foreground=np.asarray(preliminary_foreground,bool)
        if preliminary_foreground.shape!=b.shape:
            raise ValueError('Causal preliminary foreground must match processing grid')
        raw_preliminary_foreground=preliminary_foreground
        safe_native_domain=cv2.erode(public_known.astype(np.uint8),np.ones((3,3),np.uint8),
            borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        preliminary_foreground=raw_preliminary_foreground & safe_native_domain
        hard_protected=public_known & preliminary_foreground & frozen & road
        result['mask_semantics']=dict(policy='causal_native_foreground_v3',known_frozen_pixels=int((public_known&frozen&road).sum()),native_foreground_pixels=int(raw_preliminary_foreground.sum()),pose_safe_foreground_pixels=int(preliminary_foreground.sum()),unsafe_native_foreground_pixels=int((raw_preliminary_foreground&~safe_native_domain).sum()),protected_foreground_frozen_pixels=int(hard_protected.sum()),frozen_background_available_for_fit=int((known&road&frozen&~moving&~preliminary_foreground).sum()))
        base = known & road & ~moving & ~preliminary_foreground
        yy, xx = np.indices(b.shape)
        tile = P['tile_px']
        parity = (xx//tile + yy//tile) % 2
        split_masks = []
        kernel = np.ones((2*P['support_halo_px']+1,)*2, np.uint8)
        for selected_parity in (P['training_tile_parity'], P['holdout_tile_parity']):
            mask = np.zeros(b.shape, bool)
            for ident in np.unique(comp[comp > 0]):
                source = base & (comp == ident) & (parity == selected_parity)
                mask |= cv2.erode(source.astype(np.uint8), kernel,
                    borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            split_masks.append(mask)
        train, holdout = split_masks
        result['support'] = dict(base=int(base.sum()), train=int(train.sum()),
            holdout=int(holdout.sum()), train_holdout_overlap=int((train & holdout).sum()),
            frozen_pixels_in_training=int((train & frozen).sum()),
            moving_excluded_from_training=int((train & moving).sum()),
            foreground_excluded_from_training=int((train & preliminary_foreground).sum()),
            frozen_background_in_training=int((train & frozen & ~preliminary_foreground).sum()))
        if min(train.sum(), holdout.sum()) < P['minimum_pixels_each_split']:
            return reject('insufficient_train_or_holdout_support')
        for name, mask in [('train', train), ('holdout', holdout)]:
            sy, sx = np.nonzero(mask)
            if (np.ptp(sx) + 1 < P['minimum_span_fraction_each_axis']*b.shape[1]
                    or np.ptp(sy) + 1 < P['minimum_span_fraction_each_axis']*b.shape[0]):
                return reject('spatially_concentrated_' + name)
        ty, tx = np.nonzero(train)
        hy, hx = np.nonzero(holdout)
        tc, hc = comp[train], comp[holdout]
        observed = g[train]
        known_source = public_known & road
        def sample(x, y, target_comp, t):
            sx = C[0,0]*(x-t[0]) + C[0,1]*(y-t[1]) + C[0,2]
            sy = C[1,0]*(x-t[0]) + C[1,1]*(y-t[1]) + C[1,2]
            values, dx, dy, valid, donors, weights = exact_bilinear(
                canonical, sx, sy, canonical_trusted & road, comp, target_comp)
            # Chain rule for source coordinate C*(current-t): outer J keeps -a.
            return (values, dx*C[0,0]+dy*C[1,0],
                    dx*C[0,1]+dy*C[1,1], valid, donors, weights)
        values, _, _, ok, _, _ = sample(tx, ty, tc, (0., 0.))
        if not ok.all():
            return reject('invalid_initial_donors')
        if min(values.std(), observed.std()) < P['minimum_texture_std_8bit']:
            return reject('insufficient_texture')
        initial_residual = values + np.median(observed-values) - observed
        sigma = max(P['robust_sigma_floor_8bit'], P['robust_sigma_mad_multiplier'] *
                    np.median(np.abs(initial_residual - np.median(initial_residual))))
        delta = P['huber_delta_sigma'] * sigma
        h0 = photo_fit(values, observed, delta)
        if h0 is None:
            return reject('degenerate_photometric_fit')
        a, offset = h0
        translation = np.zeros(2)
        center = float(values.mean())
        mean_parameter = offset + a*center
        current_loss = float(huber(a*values+offset-observed, delta).mean())
        initial_loss = current_loss
        converged = False
        condition = None
        for iteration in range(P['maximum_iterations']):
            v, gx, gy, ok, _, _ = sample(tx, ty, tc, translation)
            if not ok.all():
                return reject('invalid_optimization_donors')
            residual = a*(v-center)+mean_parameter-observed
            weights = robust_weights(residual, delta)
            jacobian = np.column_stack([-a*gx, -a*gy, v-center, np.ones(len(v))])
            scales = np.sqrt(np.mean(weights[:, None]*jacobian**2, axis=0))
            if np.any(scales <= 1e-12):
                return reject('degenerate_jacobian')
            normalized = jacobian / scales
            weighted = np.sqrt(weights)[:, None]*normalized
            singular = np.linalg.svd(weighted, compute_uv=False)
            condition = float(singular[0]/max(singular[-1], 1e-20))
            if condition > P['maximum_normalized_jacobian_condition']:
                return reject('ill_conditioned_jacobian')
            normal = normalized.T @ (weights[:, None]*normalized)/len(v)
            rhs = -(normalized.T @ (weights*residual))/len(v)
            try:
                step = np.linalg.solve(normal + P['initial_lm_diagonal_factor']*np.eye(4), rhs)/scales
            except np.linalg.LinAlgError:
                return reject('singular_normal_equations')
            length = np.linalg.norm(step[:2])
            if length > P['maximum_translation_step_px']:
                step *= P['maximum_translation_step_px']/length
            accepted_step = None
            for factor in P['line_search_factors']:
                proposal = translation + factor*step[:2]
                if np.max(np.abs(proposal)) >= P['max_translation_px']:
                    continue
                new_a = float(np.clip(a+factor*step[2], *P['photo_gain_bounds']))
                new_mean = mean_parameter+factor*step[3]
                new_offset = float(np.clip(new_mean-new_a*center, *P['photo_offset_bounds_8bit']))
                vnew, _, _, good, _, _ = sample(tx, ty, tc, proposal)
                if not good.all():
                    continue
                loss = float(huber(new_a*vnew+new_offset-observed, delta).mean())
                tolerance = P['line_search_relative_numerical_tolerance']*max(1., current_loss)
                if loss <= current_loss+tolerance:
                    accepted_step = proposal, new_a, new_offset, loss, factor
                    break
            if accepted_step is None:
                return reject('line_search_failed')
            proposal, new_a, new_offset, loss, factor = accepted_step
            dt = float(np.linalg.norm(proposal-translation))
            relative = abs(current_loss-loss)/max(current_loss, 1e-12)
            result['iteration_trace'].append(dict(iteration=iteration+1, translation=proposal.tolist(),
                loss=loss, translation_step=dt, relative_loss_change=relative,
                gain=new_a, offset=new_offset, line_factor=factor, condition=condition))
            translation, a, offset = proposal, new_a, new_offset
            mean_parameter = offset + a*center
            current_loss = loss
            if dt <= P['converged_translation_step_px'] and relative <= P['converged_relative_loss']:
                converged = True
                break
        result.update(candidate_translation_px=translation.tolist(), converged=converged,
                      robust_sigma_training=float(sigma), huber_delta=float(delta),
                      normalized_jacobian_condition=condition, training_loss_zero=initial_loss,
                      training_loss_candidate=current_loss, nuisance_zero=dict(gain=h0[0], offset=h0[1]),
                      nuisance_candidate=dict(gain=a, offset=offset))
        if not converged:
            return reject('iteration_limit')
        if np.max(np.abs(translation)) >= P['max_translation_px']-1e-8:
            return reject('translation_boundary')
        if a <= P['photo_gain_bounds'][0]+1e-8 or a >= P['photo_gain_bounds'][1]-1e-8 or abs(offset) >= 64.-1e-8:
            return reject('photometric_boundary')
        # Refit nuisance on training under H1, exactly as under H0; never fit holdout.
        v1, _, _, good, _, _ = sample(tx, ty, tc, translation)
        h1 = photo_fit(v1, observed, delta, (a, offset))
        if h1 is None:
            return reject('candidate_photo_fit_failed')
        z0, _, _, good0, _, _ = sample(hx, hy, hc, (0., 0.))
        z1, _, _, good1, _, _ = sample(hx, hy, hc, translation)
        if not good0.all() or not good1.all():
            return reject('invalid_holdout_donors')
        observed_holdout = g[holdout]
        r0, r1 = h0[0]*z0+h0[1]-observed_holdout, h1[0]*z1+h1[1]-observed_holdout
        loss0, loss1 = float(huber(r0, delta).mean()), float(huber(r1, delta).mean())
        improvement = (loss0-loss1)/max(loss0, 1e-12)
        tiles = (hy//tile)*(1+b.shape[1]//tile)+hx//tile
        tile_results = []
        for ident in np.unique(tiles):
            selected = tiles == ident
            if selected.sum() < P['minimum_pixels_per_holdout_tile']:
                continue
            l0, l1 = float(huber(r0[selected], delta).mean()), float(huber(r1[selected], delta).mean())
            tile_results.append(dict(tile=int(ident), pixels=int(selected.sum()), zero_loss=l0,
                                     candidate_loss=l1, nonworse=bool(l1 <= l0+1e-12)))
        p90 = [float(np.percentile(np.abs(r), 90)) for r in (r0, r1)]
        result['holdout'] = dict(loss_zero=loss0, loss_candidate=loss1, improvement_fraction=improvement,
            absolute_residual_p90=p90, tiles=tile_results,
            nuisance_candidate_training_only=dict(gain=h1[0], offset=h1[1]))
        if improvement < Q['minimum_holdout_huber_loss_improvement_fraction']:
            return reject('insufficient_holdout_improvement')
        if p90[1] > p90[0]+1e-9:
            return reject('holdout_tail_worsened')
        if len(tile_results) < P['minimum_holdout_tiles']:
            return reject('insufficient_holdout_tiles')
        if sum(t['nonworse'] for t in tile_results) <= len(tile_results)/2:
            return reject('holdout_spatial_majority_failed')
        qy, qx = np.nonzero(public_known & road)
        # Same conservative v1 public current-view coverage guard; intensity
        # changes must not quietly change the acceptance/anti-blinding policy.
        _, _, _, known_after, _, _ = exact_bilinear(
            b, qx-translation[0], qy-translation[1], known_source, comp, comp[qy,qx])
        coverage = float(known_after.mean())
        protected = hard_protected[qy, qx]
        lost_protected = int((protected & ~known_after).sum())
        result['coverage'] = dict(known_before=len(qx), previous_known_retained=int(known_after.sum()),
            overlap_fraction=coverage, known_frozen_lost=lost_protected,
            hard_protected_semantics='public_known & safe3_causal_native_foreground & original_frozen',
            evaluation='ALL known bilinear donors of current view; conservative surrogate for future canonical-core reprojection')
        if coverage < Q['minimum_global_known_overlap_fraction'] or lost_protected:
            result['coverage']['rejection_details'] = describe_known_loss(
                public_known, parts, translation,
                hard_protected if result['causal_inputs_complete'] else None)
        if coverage < Q['minimum_global_known_overlap_fraction']:
            return reject('known_overlap_loss')
        if lost_protected:
            return reject('known_frozen_protection_loss')
        matrix = np.eye(3)
        matrix[:2, 2] = translation
        result.update(accepted=True, reason='accepted_by_frozen_policy',
                      D_current_view_to_image=matrix.tolist(),
                      note='Numerical acceptance with surrogate masks is not a causal validation PASS.' if not result['causal_inputs_complete'] else None)
        return result
