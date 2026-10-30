"""Connected, image-guarded whole-region merges; never reads reference labels."""
import heapq
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import label

POLICIES=[dict(name='none',max_source_m2=0),*[
    dict(name=f'merge{a}',max_source_m2=a,max_lab_distance=8.,max_mean_edge=.75,
        max_strong_edge_fraction=.20,min_contact_fraction=.10,min_contact_m=1.,
        protect_length_m=12.,protect_width_m=3.) for a in [256,512,1024]]]


def merge_regions(ids,lab,edge,gsd,policy):
    if policy['max_source_m2']==0:return ids.copy(),dict(merges=0,removed_boundary_pixels=0,trace=[])
    cc=label(ids,background=-1,connectivity=1).astype(np.int32)-1
    n=int(cc.max())+1;area=np.bincount(cc.ravel(),minlength=n).astype(np.int64)
    sums=np.stack([np.bincount(cc.ravel(),weights=lab[...,c].ravel(),minlength=n) for c in range(3)],1)
    boxes=np.asarray([[sl[1].start,sl[0].start,sl[1].stop,sl[0].stop] for sl in ndi.find_objects(cc+1)],np.int32)
    parent=np.arange(n,dtype=np.int32);version=np.zeros(n,np.int64);adj=[{} for _ in range(n)]
    aa=[];bb=[];ee=[]
    for a,b,ea,eb in [(cc[:,:-1],cc[:,1:],edge[:,:-1],edge[:,1:]),(cc[:-1],cc[1:],edge[:-1],edge[1:])]:
        change=a!=b;x=a[change];y=b[change]
        aa.append(np.minimum(x,y));bb.append(np.maximum(x,y));ee.append(np.maximum(ea[change],eb[change]))
    a=np.concatenate(aa);b=np.concatenate(bb);e=np.concatenate(ee)
    code=a.astype(np.int64)*n+b;unique,inverse=np.unique(code,return_inverse=True)
    count=np.bincount(inverse);esum=np.bincount(inverse,weights=e);strong=np.bincount(inverse,weights=e>=1.)
    for key,c,s,t in zip(unique,count,esum,strong):
        u,v=divmod(int(key),n);data=(int(c),float(s),int(t));adj[u][v]=data;adj[v][u]=data
    heap=[];trace=[];reasons={};limit=policy['max_source_m2']/(gsd*gsd)
    def protect(u):
        box=boxes[u];long=max(box[2]-box[0],box[3]-box[1])*gsd
        return long>=policy['protect_length_m'] and area[u]*gsd*gsd/max(long,1e-9)<=policy['protect_width_m']
    def push(u):
        version[u]+=1
        if parent[u]==u and area[u]<limit:heapq.heappush(heap,(int(area[u]),u,int(version[u])))
    for u in range(n):push(u)
    while heap:
        _,u,revision=heapq.heappop(heap)
        if parent[u]!=u or version[u]!=revision or area[u]>=limit:continue
        if protect(u):reasons['thin_source']=reasons.get('thin_source',0)+1;continue
        perimeter=sum(x[0] for x in adj[u].values());choices=[]
        for v,data in adj[u].items():
            assert parent[v]==v
            if protect(v):continue
            contact,energy,strong=data;mean_edge=energy/contact;fraction=strong/contact
            contrast=float(np.linalg.norm(sums[u]/area[u]-sums[v]/area[v]))
            if contact*gsd<policy['min_contact_m'] or contact/max(perimeter,1)<policy['min_contact_fraction']:continue
            if contrast>policy['max_lab_distance'] or mean_edge>policy['max_mean_edge'] or fraction>policy['max_strong_edge_fraction']:continue
            score=contrast+4*mean_edge-contact/max(perimeter,1)
            choices.append((score,v,contrast,mean_edge,fraction,contact))
        if not choices:reasons['no_safe_neighbor']=reasons.get('no_safe_neighbor',0)+1;continue
        _,v,contrast,mean_edge,strong_fraction,contact=min(choices)
        trace.append(dict(source=u,target=v,source_area_m2=float(area[u]*gsd*gsd),target_area_m2=float(area[v]*gsd*gsd),
            lab_distance=contrast,mean_edge=mean_edge,strong_edge_fraction=strong_fraction,shared_contact_m=contact*gsd))
        for w,data in list(adj[u].items()):
            adj[w].pop(u)
            if w==v:continue
            old=adj[v].get(w,(0,0.,0));updated=tuple(x+y for x,y in zip(old,data))
            adj[v][w]=updated;adj[w][v]=updated
        adj[u]={};parent[u]=v;area[v]+=area[u];sums[v]+=sums[u]
        boxes[v,:2]=np.minimum(boxes[v,:2],boxes[u,:2]);boxes[v,2:]=np.maximum(boxes[v,2:],boxes[u,2:])
        push(v)
        for w in adj[v]:push(w)
    for u in range(n):
        root=u
        while parent[root]!=root:root=int(parent[root])
        parent[u]=root
    _,mapping=np.unique(parent,return_inverse=True);result=mapping[cc].astype(np.int32)
    assert len(np.unique(result))==n-len(trace)
    def boundaries(a):
        out=np.zeros(a.shape,bool);out[1:]|=a[1:]!=a[:-1];out[:,1:]|=a[:,1:]!=a[:,:-1];return out
    before=boundaries(ids);after=boundaries(result)
    assert not np.any(after&~before),'Whole adjacent-region merges must not create boundaries'
    assert len(np.unique(label(result,background=-1,connectivity=1)))==int(result.max())+1
    return result,dict(merges=len(trace),connected_components_at_start=n,
        input_object_ids=len(np.unique(ids)),input_disconnected_extra_components=n-len(np.unique(ids)),
        removed_boundary_pixels=int(np.count_nonzero(before&~after)),
        added_boundary_pixels=0,blocked_checks=reasons,trace=trace)
