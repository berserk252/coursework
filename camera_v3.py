"""Development one-pixel geometric budget + postfit source-NONROAD gate."""
import cv2
import numpy as np
from reference_klt_base_v2 import estimate as estimate_klt

def photometric(reference,current,labels,predicted,candidate,p):
 c=p['photometric'];mask=cv2.erode((labels<0).astype(np.uint8),np.ones((7,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool);h,w=reference.shape
 ref=cv2.GaussianBlur(reference,(3,3),0).astype(np.float32);cur=cv2.GaussianBlur(current,(3,3),0).astype(np.float32);common=mask.copy();warps=[]
 for matrix in (predicted,candidate):
  a=np.asarray(matrix,np.float64);warped=cv2.warpAffine(ref,a[:2],(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
  donors=cv2.warpAffine(mask.astype(np.float32),a[:2],(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)>=1-1e-6;common&=donors;warps.append(warped)
 out=dict(accepted=False,reason='insufficient_common_nonroad_support',common_pixels=int(common.sum()),common_fraction=float(common.sum()/max(1,mask.sum())),nonroad_pixels=int(mask.sum()))
 if common.sum()<c['minimum_common_pixels'] or out['common_fraction']<c['minimum_common_fraction']:return out
 losses=[];offsets=[]
 for warped in warps:
  signed=cur-warped;offset=float(np.median(signed[common]));offsets.append(offset);losses.append(np.minimum(np.abs(signed-offset),c['loss_cap']))
 tiles=[];size=c['tile_size']
 for y in range(0,h,size):
  for x in range(0,w,size):
   valid=common[y:y+size,x:x+size]
   if valid.sum()>=c['minimum_tile_pixels']:tiles.append([float(a[y:y+size,x:x+size][valid].mean()) for a in losses])
 out.update(tile_count=len(tiles),offsets_predicted_candidate=offsets)
 if len(tiles)<c['minimum_tiles']:out['reason']='insufficient_tiles';return out
 tile=np.asarray(tiles);before,after=tile.mean(axis=0);win=float((tile[:,1]<tile[:,0]).mean());relative=float((before-after)/before) if before>0 else 0.
 out.update(predicted_loss=float(before),candidate_loss=float(after),absolute_gain=float(before-after),relative_gain=relative,winning_tile_fraction=win,global_pixel_mean_clipped30=[float(a[common].mean()) for a in losses],global_pixel_median=[float(np.median(a[common])) for a in losses],tile_losses_predicted_candidate=tile.tolist(),reason='photometric_gain_failed')
 if relative>=c['minimum_relative_gain'] and before-after>=c['minimum_absolute_gain'] and win>=c['minimum_winning_tile_fraction']:out.update(accepted=True,reason='accepted_geometric_and_photometric_policy')
 return out

def estimate(reference,current,labels,prior,p):
 geom=estimate_klt(reference,current,labels,labels,prior,p['klt']);out=dict(accepted=False,reason='geometry_'+geom['reason'],output_matrix=None,geometry=geom,photometric=None)
 if not geom['accepted']:return out
 check=photometric(reference,current,labels,prior,geom['output_matrix'],p);out['photometric']=check;out['reason']=check['reason']
 if check['accepted']:out.update(accepted=True,output_matrix=geom['output_matrix'])
 return out
