import numpy as np
from scipy import ndimage as ndi
import boundary_reference as mod

def boundary_counts(pred,gt,mask,cl):
    yy=np.zeros(gt.shape,np.uint16);pp=np.zeros(gt.shape,np.uint16)
    for i,c in enumerate(cl,1):yy[gt==c]=i;pp[pred==c]=i
    safe=ndi.binary_erosion(mask&np.isin(gt,cl),structure=np.ones((7,7),bool),border_value=0)
    pb=mod.semantic_boundaries(pp);gb=mod.semantic_boundaries(yy)
    # Exclude boundaries within 3 pixels of invalid GT/test/crop/ownership edges.
    pb=mod.SemanticBoundaries({k:v&safe for k,v in pb.per_class.items()},pb.union&safe)
    gb=mod.SemanticBoundaries({k:v&safe for k,v in gb.per_class.items()},gb.union&safe)
    sc,matches=mod.boundary_scores(pp,yy,pb,gb)
    i=np.array([np.sum(pb.per_class[c]&gb.per_class[c]) for c in range(1,9)],np.int64)
    u=np.array([np.sum(pb.per_class[c]|gb.per_class[c]) for c in range(1,9)],np.int64)
    # CC-F1 is explicitly a proxy on clipped semantic connected components.
    cc_pred=mod.semantic_objects(np.where(mask&np.isin(gt,cl),pp,0))
    cc_gt=mod.semantic_objects(np.where(mask&np.isin(gt,cl),yy,0))
    cc=mod.object_scores(cc_pred,cc_gt)
    return dict(pred_boundary=int(pb.union.sum()),gt_boundary=int(gb.union.sum()),
        pred_spatial=int(matches.pred_spatial.sum()),gt_spatial=int(matches.gt_spatial.sum()),
        pred_semantic=int(matches.pred_semantic.sum()),gt_semantic=int(matches.gt_semantic.sum()),
        intersection=i.tolist(),union=u.tolist(),matched_cc=cc['matched_objects'],pred_cc=cc['pred_objects'],gt_cc=cc['gt_objects'])

def summarize_boundaries(z):
    def ratio(a,b):return a/b if b else 0.
    bf=mod.safe_f1(ratio(z['pred_spatial'],z['pred_boundary']),ratio(z['gt_spatial'],z['gt_boundary']))
    sbf=mod.safe_f1(ratio(z['pred_semantic'],z['pred_boundary']),ratio(z['gt_semantic'],z['gt_boundary']))
    u=np.array(z['union']);i=np.array(z['intersection']);bi=np.divide(i,u,out=np.zeros(8),where=u>0).mean()
    cc=mod.safe_f1(ratio(z['matched_cc'],z['pred_cc']),ratio(z['matched_cc'],z['gt_cc']))
    return dict(BF1=bf,SBF1=sbf,CBIoU=float(bi),CC_F1=cc)
