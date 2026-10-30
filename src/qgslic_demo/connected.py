"""Connected local refinement and variable-scale SLIC."""
import time
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.measure import label
from numba import njit

def image_edges(lab, gsd):
    smooth=cv2.GaussianBlur(lab,(0,0),1./gsd)
    dx=cv2.Sobel(smooth,cv2.CV_32F,1,0,ksize=3)/(8*gsd)
    dy=cv2.Sobel(smooth,cv2.CV_32F,0,1,ksize=3)/(8*gsd)
    edge=np.sqrt(np.sum(dx*dx+dy*dy,axis=2))
    threshold=float(np.percentile(edge,85))
    return np.ascontiguousarray(np.clip(edge/max(threshold,1e-6),0,4),dtype=np.float32),threshold


def refine_tree(blocks, lab, edge, gsd, policy, Block):
    """Only split existing leaves; inherited leaves below new physical floor stay.

    Between-quadrant variance rejects fine within-field texture more selectively
    than total pixel variance. All decisions are image-only. The stronger policy
    balances face-adjacent leaves to a maximum 2:1 side ratio after refinement.
    """
    if policy is None:
        return blocks,dict(extra_splits=0,balance_splits=0,original_seeds=len(blocks))
    splits=[];minimum=policy['min_new_side_m']/gsd
    def children(b):
        xm=(b.x0+b.x1)//2;ym=(b.y0+b.y1)//2
        return [Block(*v,max(v[2]-v[0],v[3]-v[1])) for v in [
            (b.x0,b.y0,xm,ym),(xm,b.y0,b.x1,ym),(b.x0,ym,xm,b.y1),(xm,ym,b.x1,b.y1)]]
    def visit(b,depth):
        if depth>=policy['max_extra_depth'] or min(b.x1-b.x0,b.y1-b.y0)//2<minimum:return [b]
        sub=children(b)
        means=np.asarray([lab[c.y0:c.y1,c.x0:c.x1].mean(axis=(0,1)) for c in sub])
        between=float(means.var(axis=0).mean())
        fraction=float(np.mean(edge[b.y0:b.y1,b.x0:b.x1]>=1.))
        # Either visible internal transitions or a substantial edge load.
        if between<policy['between_variance'] and fraction<policy['edge_fraction']:return [b]
        splits.append(dict(box=[b.x0,b.y0,b.x1,b.y1],between_variance=between,edge_fraction=fraction,depth=depth))
        return [c for child in sub for c in visit(child,depth+1)]
    refined=[c for b in blocks for c in visit(b,0)]
    balances=[]
    if policy['balance']:
        while True:
            tree=np.empty(lab.shape[:2],np.int32)
            sides=np.asarray([b.side for b in refined])
            for i,b in enumerate(refined):tree[b.y0:b.y1,b.x0:b.x1]=i
            large=set()
            for a,b in [(tree[:,:-1],tree[:,1:]),(tree[:-1],tree[1:])]:
                change=a!=b;aa=a[change];bb=b[change]
                large.update(np.unique(aa[sides[aa]>2*sides[bb]]).tolist())
                large.update(np.unique(bb[sides[bb]>2*sides[aa]]).tolist())
            if not large:break
            updated=[]
            for i,b in enumerate(refined):
                if i in large:
                    assert min(b.x1-b.x0,b.y1-b.y0)//2>=minimum
                    balances.append([b.x0,b.y0,b.x1,b.y1]);updated.extend(children(b))
                else:updated.append(b)
            refined=updated
    return refined,dict(original_seeds=len(blocks),extra_splits=len(splits),balance_splits=len(balances),
        final_seeds=len(refined),physical_floor_for_new_splits_m=policy['min_new_side_m'],
        inherited_smaller_leaves_preserved=True,split_trace=splits,balance_trace=balances)


@njit(cache=True)
def _less(a,b,cost):
    return cost[a]<cost[b] or (cost[a]==cost[b] and a<b)


@njit(cache=True)
def _offer(pixel, heap, position, cost, size):
    j=position[pixel]
    if j<0:
        j=size;size+=1;heap[j]=pixel;position[pixel]=j
    while j>0:
        parent=(j-1)//2
        if not _less(heap[j],heap[parent],cost):break
        a=heap[j];b=heap[parent];heap[j]=b;heap[parent]=a
        position[a]=parent;position[b]=j;j=parent
    return size


@njit(cache=True)
def _pop(heap,position,cost,size):
    pixel=heap[0];position[pixel]=-2;size-=1
    if size:
        heap[0]=heap[size];position[heap[0]]=0;j=0
        while 2*j+1<size:
            child=2*j+1
            if child+1<size and _less(heap[child+1],heap[child],cost):child+=1
            if not _less(heap[child],heap[j],cost):break
            a=heap[j];b=heap[child];heap[j]=b;heap[child]=a
            position[a]=child;position[b]=j;j=child
    return pixel,size


@njit(cache=True,nogil=True)
def _grow(feat, edge, seed_pixels, centers, m, edge_weight):
    h,w,_=feat.shape;n=h*w
    cost=np.full(n,np.inf,np.float64);pending=np.full(n,-1,np.int32)
    labels=np.full(n,-1,np.int32);position=np.full(n,-1,np.int32);heap=np.empty(n,np.int64);size=0
    for k in range(len(seed_pixels)):
        pixel=seed_pixels[k];cost[pixel]=0.;pending[pixel]=k;size=_offer(pixel,heap,position,cost,size)
    while size:
        pixel,size=_pop(heap,position,cost,size);k=pending[pixel];labels[pixel]=k
        y=pixel//w;x=pixel%w
        for direction in range(4):
            yy=y;xx=x
            if direction==0:yy-=1
            elif direction==1:yy+=1
            elif direction==2:xx-=1
            else:xx+=1
            if yy<0 or yy>=h or xx<0 or xx>=w:continue
            other=yy*w+xx
            if position[other]==-2:continue
            dc0=feat[yy,xx,0]-centers[k,0];dc1=feat[yy,xx,1]-centers[k,1];dc2=feat[yy,xx,2]-centers[k,2]
            dy=yy-centers[k,3];dx=xx-centers[k,4];scale=centers[k,5]
            unary=np.sqrt(dc0*dc0+dc1*dc1+dc2*dc2+(m*m/(scale*scale))*(dy*dy+dx*dx))
            unary+=edge_weight*m*max(edge[y,x],edge[yy,xx])
            # Positive path increment resolves plateaus deterministically.
            candidate=max(cost[pixel],unary)+.001
            if candidate<cost[other]:
                cost[other]=candidate;pending[other]=k;size=_offer(other,heap,position,cost,size)
    return labels.reshape((h,w))


def projected_seeds(ids,clusters):
    h,w=ids.shape;n=len(clusters);yy,xx=np.indices(ids.shape)
    cy=np.asarray([c.y for c in clusters]);cx=np.asarray([c.x for c in clusters])
    distance=(yy-cy[ids])**2+(xx-cx[ids])**2
    minimum=np.full(n,np.inf);np.minimum.at(minimum,ids.ravel(),distance.ravel())
    positions=np.full(n,h*w,np.int64);flat=np.arange(h*w).reshape(h,w)
    eligible=distance==minimum[ids];np.minimum.at(positions,ids[eligible],flat[eligible])
    assert np.all(positions<h*w)
    return positions


def connected_slic(lab,clusters,m,edge,edge_weight,source,iterations=6,log=print):
    h,w=lab.shape[:2];yy,xx=np.indices((h,w),dtype=np.float32)
    seeds=np.asarray([int(c.y)*w+int(c.x) for c in clusters],np.int64)
    assert len(np.unique(seeds))==len(clusters)
    diag=[];previous=None
    for iteration in range(iterations):
        started=time.perf_counter()
        centers=np.asarray([[*c.fx,c.y,c.x,c.S] for c in clusters],np.float64)
        ids=_grow(np.ascontiguousarray(lab),edge,seeds,centers,float(m),float(edge_weight))
        assert ids.min()>=0 and len(np.unique(ids))==len(clusters)
        changed=float(np.mean(ids!=previous)) if previous is not None else 1.
        clusters=source.update_clusters_vectorized(lab,ids,clusters,xx,yy)
        if iteration+1<iterations:seeds=projected_seeds(ids,clusters)
        diag.append(dict(iteration=iteration+1,changed_fraction=changed,seconds=time.perf_counter()-started))
        log(f'connected m={m}, edge={edge_weight}: {iteration+1}/{iterations}, {diag[-1]["seconds"]:.2f}s')
        previous=ids
    cc=label(ids,background=-1,connectivity=1)
    assert len(np.unique(cc))==len(clusters),'Connected growth must give one component per seed'
    return ids,dict(executed_iters=iterations,rounds=diag,strictly_connected=True,
        assignment='new image-edge-weighted minimax growth using QGSLIC unary; no +/-2S search truncation',
        seed_projection='nearest pixel in previous owned region to updated centroid; ensures a live anchor')
