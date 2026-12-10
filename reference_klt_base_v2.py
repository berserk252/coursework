"""Small-support source-reference sparse KLT; similarity only, no detector/BG."""
import cv2
import numpy as np

def support(gray,labels,p):
    allowed=np.asarray(labels)<0
    # Make image exterior explicitly forbidden for a true distance margin.
    allowed[[0,-1],:]=False;allowed[:,[0,-1]]=False
    distance=cv2.distanceTransform(allowed.astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    return allowed,np.where(allowed,gray,0).astype(np.uint8),distance

def supported(points,distance,margin):
    good=np.zeros(len(points),bool);h,w=distance.shape
    for i,point in enumerate(points):
        if not np.isfinite(point).all():continue
        x,y=np.rint(point).astype(int)
        good[i]=0<=x<w and 0<=y<h and distance[y,x]>margin+np.sqrt(.5)
    return good

def apply(points,a):return points@np.asarray(a)[:2,:2].T+np.asarray(a)[:2,2]

def fit(ref,cur,shape,p):
    ref=np.asarray(ref,np.float64).reshape(-1,2);cur=np.asarray(cur,np.float64).reshape(-1,2)
    train=np.arange(len(ref))[::2];hold=np.arange(len(ref))[1::2];c=p['acceptance'];f=p['fit'];h,w=shape
    out=dict(accepted=False,reason=None,output_matrix=None,candidate_matrix=None,matches=len(ref),train_matches=len(train),holdout_matches=len(hold),reference_xy=ref.tolist(),current_xy=cur.tolist())
    def reject(r):out['reason']=r;return out
    if len(train)<c['minimum_train_inliers'] or len(hold)<c['minimum_holdout_matches']:return reject('insufficient_matches')
    def one(indices):
        cv2.setRNGSeed(f['rng_seed'])
        a,good=cv2.estimateAffinePartial2D(ref[indices],cur[indices],method=cv2.RANSAC,ransacReprojThreshold=f['ransac_px'],maxIters=f['maxIters'],confidence=f['confidence'],refineIters=f['refineIters'])
        return a,None if good is None else indices[good.ravel().astype(bool)]
    a,tgood=one(train)
    if a is None or not np.isfinite(a).all() or np.linalg.det(a[:,:2])<=0:return reject('missing_similarity')
    a=np.vstack([a,[0.,0.,1.]]);out['candidate_matrix']=a.tolist();out['train_inliers']=len(tgood)
    if len(tgood)<c['minimum_train_inliers']:return reject('insufficient_train_inliers')
    residual=np.linalg.norm(apply(ref[hold],a)-cur[hold],axis=1);hgood=hold[residual<=f['ransac_px']]
    out['holdout_quality']=dict(consistent=len(hgood),fraction=len(hgood)/len(hold),median_px=float(np.median(residual)),residuals_px=residual.tolist())
    if len(hgood)<c['minimum_holdout_consistent'] or len(hgood)/len(hold)<c['minimum_holdout_fraction'] or np.median(residual)>c['maximum_holdout_median_px']:return reject('holdout_residual_failed')
    out['spans']={k:(np.ptp(v,axis=0)/[w,h]).tolist() for k,v in [('train_ref',ref[tgood]),('train_cur',cur[tgood]),('hold_ref',ref[hgood]),('hold_cur',cur[hgood])]}
    if any(max(v)<c['minimum_max_axis_span_fraction'] for v in out['spans'].values()):return reject('insufficient_similarity_span')
    validation,vgood=one(hold)
    if validation is None or len(vgood)<c['minimum_holdout_consistent']:return reject('missing_validation_similarity')
    out['validation_spans']={k:(np.ptp(v,axis=0)/[w,h]).tolist() for k,v in [('ref',ref[vgood]),('cur',cur[vgood])]}
    if any(max(v)<c['minimum_max_axis_span_fraction'] for v in out['validation_spans'].values()):return reject('insufficient_validation_span')
    grid=np.array([[x*w,y*h] for y in c['grid_fractions'] for x in c['grid_fractions']]);errors=np.linalg.norm(apply(grid,a)-apply(grid,validation),axis=1)
    out['crossfit']=dict(validation_matrix=np.vstack([validation,[0,0,1]]).tolist(),used_to_modify_primary=False,rms_px=float(np.sqrt(np.mean(errors**2))),maximum_px=float(errors.max()),validation_inliers=len(vgood))
    if out['crossfit']['rms_px']>c['maximum_crossfit_grid_rms_px'] or out['crossfit']['maximum_px']>c['maximum_crossfit_grid_error_px']:return reject('crossfit_similarity_disagreement')
    out.update(accepted=True,reason='accepted_frozen_similarity_policy',output_matrix=a.tolist())
    return out

def estimate(reference,current,reference_labels,current_labels,prior,p):
    original_hash=(reference.tobytes(),current.tobytes(),reference_labels.tobytes(),current_labels.tobytes())
    ar,r,dr=support(reference,reference_labels,p);ac,c,dc=support(current,current_labels,p);cfg=p['feature'];lk=p['lk'];margin=cfg['support_margin_px']
    points=cv2.goodFeaturesToTrack(r,maxCorners=cfg['maxCorners'],qualityLevel=cfg['qualityLevel'],minDistance=cfg['minDistance'],mask=(dr>margin+np.sqrt(.5)).astype(np.uint8)*255,blockSize=cfg['blockSize'],useHarrisDetector=False)
    raw=0 if points is None else len(points)
    if points is None:points=np.empty((0,1,2),np.float32)
    if len(points):cv2.cornerSubPix(r,points,tuple(cfg['subpixel_winSize']),(-1,-1),(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,.01))
    points=points.reshape(-1,2);points=points[supported(points,dr,margin)];reference_supported=len(points)
    initial=apply(points,prior);valid=supported(initial,dc,margin);points=points[valid];initial=initial[valid]
    counts=dict(shitomasi_raw=raw,reference_subpixel_supported=reference_supported,prior_endpoint_supported=len(points),forward_status=0,backward_seed_supported=0,backward_status=0,fb_supported=0,patch_ncc_retained=0)
    kept_r=np.empty((0,2));kept_c=np.empty((0,2));diagnostics=[]
    if len(points):
        args=dict(winSize=tuple(lk['winSize']),maxLevel=lk['maxLevel'],criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,lk['maximum_iterations'],lk['epsilon']),flags=cv2.OPTFLOW_USE_INITIAL_FLOW,minEigThreshold=lk['minEigThreshold'])
        forward,status,error=cv2.calcOpticalFlowPyrLK(r,c,points.astype(np.float32).reshape(-1,1,2),initial.astype(np.float32).reshape(-1,1,2),**args)
        forward=forward.reshape(-1,2);good=status.ravel().astype(bool)&np.isfinite(error.ravel())&(error.ravel()<=lk['maximum_mean_patch_l1'])&supported(forward,dc,margin);counts['forward_status']=int(good.sum())
        idx=np.flatnonzero(good)
        if len(idx):
            backinitial=apply(forward[idx],np.linalg.inv(prior));seed_good=supported(backinitial,dr,margin);idx=idx[seed_good];backinitial=backinitial[seed_good];counts['backward_seed_supported']=len(idx)
        if len(idx):
            back,statusb,errorb=cv2.calcOpticalFlowPyrLK(c,r,forward[idx].reshape(-1,1,2),backinitial.astype(np.float32).reshape(-1,1,2),**args)
            back=back.reshape(-1,2);fb=np.linalg.norm(back-points[idx],axis=1);goodb=statusb.ravel().astype(bool)&(errorb.ravel()<=lk['maximum_mean_patch_l1'])&supported(back,dr,margin);counts['backward_status']=int(goodb.sum());goodb&=fb<=lk['maximum_forward_backward_px'];counts['fb_supported']=int(goodb.sum())
            keep=[]
            for j in np.flatnonzero(goodb):
                k=idx[j];pa=cv2.getRectSubPix(r,tuple(lk['winSize']),tuple(map(float,points[k]))).astype(float).ravel();pb=cv2.getRectSubPix(c,tuple(lk['winSize']),tuple(map(float,forward[k]))).astype(float).ravel();pa-=pa.mean();pb-=pb.mean();den=np.linalg.norm(pa)*np.linalg.norm(pb);ncc=float(pa@pb/den) if den>0 else -1.
                if ncc>=lk['minimum_zero_mean_patch_ncc']:keep.append(k);diagnostics.append(dict(reference=points[k].tolist(),current=forward[k].tolist(),fb_px=float(fb[j]),ncc=ncc))
            kept_r=points[keep];kept_c=forward[keep];counts['patch_ncc_retained']=len(keep)
    order=sorted(range(len(kept_r)),key=lambda k:(kept_r[k,1],kept_r[k,0]));unique=[];sep=cfg['endpoint_dedup_min_distance_px'];refbins={};curbins={}
    def nearby(point,points,bins):
        cell=tuple(np.floor(point/sep).astype(int))
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                for j in bins.get((cell[0]+dx,cell[1]+dy),[]):
                    if np.linalg.norm(point-points[j])<sep:return True
        return False
    for k in order:
        if not nearby(kept_r[k],kept_r,refbins) and not nearby(kept_c[k],kept_c,curbins):
            unique.append(k)
            refbins.setdefault(tuple(np.floor(kept_r[k]/sep).astype(int)),[]).append(k)
            curbins.setdefault(tuple(np.floor(kept_c[k]/sep).astype(int)),[]).append(k)
    order=unique;counts['distinct_endpoint_tracks']=len(order);kept_r=kept_r[order];kept_c=kept_c[order]
    out=fit(kept_r,kept_c,reference.shape,p);out.update(counts=counts,track_quality=[diagnostics[k] for k in order],search_prior=np.asarray(prior).tolist())
    assert original_hash==(reference.tobytes(),current.tobytes(),reference_labels.tobytes(),current_labels.tobytes())
    return out
