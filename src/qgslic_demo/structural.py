"""Exact structural descriptor/tree/ISLAND64 functions from the selected experiment.
Only package imports are adapted; no GT or old descriptor cache is read.
"""
import heapq
import numpy as np
import cv2
from scipy import ndimage
from skimage.measure import label
from skimage.segmentation import watershed
from .dispersion import Scores
from .vendor import quadtree_vslic_optimized as vslic
original=vslic.REFERENCE


def descriptors(rgb,support,cfg):
    scores=Scores(rgb,support,cfg);feat=vslic.rgb_to_lab(rgb);nodes=[]
    def visit(box,depth):
        x0,y0,x1,y1=box;i=len(nodes)
        n=dict(id=i,box=list(box),depth=depth,area=(x1-x0)*(y1-y0),LAB=original.block_variance(feat[y0:y1,x0:x1]),**scores.block(box),children=[])
        nodes.append(n)
        if min(x1-x0,y1-y0)//2>=cfg['min_leaf'] and depth<cfg['max_depth']:
            xm=(x0+x1)//2;ym=(y0+y1)//2
            n['children']=[visit(b,depth+1) for b in [(x0,y0,xm,ym),(xm,y0,x1,ym),(x0,ym,xm,y1),(xm,ym,x1,y1)]]
        return i
    visit((0,0,rgb.shape[1],rgb.shape[0]),0)
    refs={key:float(np.median([n[key] for n in nodes if n['box'][2]-n['box'][0]==128 and np.isfinite(n[key])])) for key in ['GPV','LGD','MTD']}
    return dict(nodes=nodes,references=refs)

def priority(node,ref,kind):
    area=np.sqrt(node['area'])
    g=max(0.,node['GPV'])/max(ref['GPV'],1e-12)
    l=np.clip(node['LGD']/max(ref['LGD'],1e-12),0,3)
    t=np.clip(node['MTD']/max(ref['MTD'],1e-12),0,3)
    if kind=='LAB':return area*node['LAB']/25.
    if kind=='GPV_LGD':return area*g*(.2+.8*l)
    if kind=='GPV_MTD':return area*g*(.2+.8*t)
    if kind=='FUSION':return area*np.sqrt(max(0.,node['LAB']/25.*g))*(.25+.375*l+.375*t)
    raise ValueError(kind)

def budget_tree(data,kind,budget):
    nodes=data['nodes'];ref=data['references'];leaves={0};queue=[];trace=[]
    def offer(i):
        if nodes[i]['children']:
            p=float(priority(nodes[i],ref,kind))
            if np.isfinite(p) and p>0:heapq.heappush(queue,(-p,i))
    offer(0)
    while queue and len(leaves)+3<=budget:
        neg,i=heapq.heappop(queue);leaves.remove(i)
        trace.append(dict(step=len(trace),node=i,priority=-neg,leaves_after=len(leaves)+4))
        for c in nodes[i]['children']:leaves.add(c);offer(c)
    selected=sorted([nodes[i] for i in leaves],key=lambda n:(n['box'][1],n['box'][0]))
    return selected,trace

def refine(ids,rgb,mode):
    components=label(ids,background=-1,connectivity=1);areas=np.bincount(components.ravel());objects=ndimage.find_objects(components)
    feat=vslic.rgb_to_lab(rgb);markers=ids.astype(np.int32)+1
    cross=ndimage.generate_binary_structure(2,1)
    if mode.startswith('ISLAND'):
        limit=int(mode[6:])
        for cid,sl in enumerate(objects,1):
            if sl is None or areas[cid]>limit:continue
            y0=max(sl[0].start-1,0);y1=min(sl[0].stop+1,ids.shape[0]);x0=max(sl[1].start-1,0);x1=min(sl[1].stop+1,ids.shape[1])
            mask=components[y0:y1,x0:x1]==cid;long=max(sl[0].stop-sl[0].start,sl[1].stop-sl[1].start)
            if long>=12 and areas[cid]/long<=3:continue
            ring=ndimage.binary_dilation(mask,structure=cross)&~mask
            if not ring.any():continue
            values=feat[y0:y1,x0:x1];contrast=np.linalg.norm(values[mask].mean(0)-np.median(values[ring],axis=0))
            if contrast<=4:markers[y0:y1,x0:x1][mask]=0
    else:
        markers[:]=0
        for cid,sl in enumerate(objects,1):
            if sl is None:continue
            mask=components[sl]==cid
            if mode=='SNAP1_MIN8' and areas[cid]<8:continue
            core=ndimage.binary_erosion(mask,structure=cross,iterations=1,border_value=0)
            if not core.any():core=mask
            markers[sl][core]=ids[sl][core]+1
    smoothed=cv2.GaussianBlur(feat,(0,0),1.)
    dx=cv2.Sobel(smoothed,cv2.CV_32F,1,0,ksize=3);dy=cv2.Sobel(smoothed,cv2.CV_32F,0,1,ksize=3)
    elevation=np.sqrt(np.sum(dx*dx+dy*dy,axis=2))
    result=watershed(elevation,markers,connectivity=1,compactness=0,watershed_line=False).astype(np.int32)-1
    assert result.min()>=0 and set(np.unique(result)).issubset(set(np.unique(ids)))
    _,inv=np.unique(result,return_inverse=True)
    return inv.reshape(ids.shape).astype(np.int32)
