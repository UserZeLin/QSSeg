"""Operational GPV/LGD/MTD definitions; all extra conventions live in config.json."""
from dataclasses import dataclass
import numpy as np

ETA_G=2.0/(12*255**2)

def gpv(rgb):
    values=np.asarray(rgb,dtype=np.float64).reshape(-1,3)
    if not len(values): return float('nan')
    return float(np.clip(values.var(axis=0,ddof=0).sum()/0.75,0,1))

def mean_js_to_pool(histograms):
    """Pooled raw mass; arithmetic mean base-2 JS, never square root."""
    h=np.asarray(histograms,dtype=np.float64)
    if h.ndim!=2 or len(h)<4 or np.any(h.sum(1)<=0):return float('nan')
    p=h/h.sum(1,keepdims=True)
    pooled=h.sum(0); pooled/=pooled.sum()
    m=(p+pooled)/2
    a=np.zeros_like(p);b=np.zeros_like(m)
    np.log2(np.divide(p,m,out=np.ones_like(p),where=(p>0)&(m>0)),out=a)
    np.log2(np.divide(pooled,m,out=np.ones_like(m),where=(pooled>0)&(m>0)),out=b)
    return float(np.clip(np.mean(.5*np.sum(p*a,axis=1)+.5*np.sum(pooled*b,axis=1)),0,1))

def lgd_components(energy,hist):
    energy=np.asarray(energy,dtype=np.float64)
    if len(energy)<4:return float('nan'),float('nan'),float('nan')
    mean=float(energy.mean());variance=float(energy.var(ddof=0))
    dispersion=variance/(mean*mean+variance+ETA_G)
    js=mean_js_to_pool(hist)
    return (dispersion+js)/2,dispersion,js

def forward_gradient_hist(patches,flat_threshold):
    # Both derivatives are supported inside the same window, on (W-1)^2 sites.
    gx=patches[:,:-1,1:]-patches[:,:-1,:-1]
    gy=patches[:,1:,:-1]-patches[:,:-1,:-1]
    magnitude=np.hypot(gx,gy)
    energy=np.mean(gx*gx+gy*gy,axis=(1,2))
    direction=np.mod(np.arctan2(gy,gx),2*np.pi)
    bins=np.minimum((direction/(2*np.pi)*8).astype('int32'),7)
    flat=magnitude<=flat_threshold
    bins[flat]=8
    weights=np.where(flat,flat_threshold,magnitude)
    index=np.arange(len(patches),dtype='int32')[:,None,None]*9+bins
    hist=np.bincount(index.ravel(),weights=weights.ravel(),minlength=len(patches)*9).reshape(-1,9)
    return energy,hist

def frequency_hist(patches,flat_energy,radial_edges):
    """DC excluded; Hann after unweighted window demeaning; axial directions."""
    w=patches.shape[-1]
    hann=np.outer(np.hanning(w),np.hanning(w))
    windowed=(patches-patches.mean(axis=(1,2),keepdims=True))*hann
    power=np.abs(np.fft.fft2(windowed,axes=(-2,-1)))**2
    power[:,0,0]=0.
    # Parseval normalization to mean-square window energy.
    power/=w*w*np.sum(hann*hann)
    freq=np.fft.fftfreq(w);fy,fx=np.meshgrid(freq,freq,indexing='ij')
    angle=np.mod(np.arctan2(fy,fx),np.pi)
    orientation=np.minimum((angle/np.pi*8).astype('int32'),7)
    radius=np.hypot(fx,fy)/np.sqrt(.5)
    radial=np.clip(np.searchsorted(radial_edges,radius,side='right')-1,0,3)
    bins=orientation*4+radial
    index=np.arange(len(patches),dtype='int32')[:,None,None]*33+bins
    hist=np.bincount(index.ravel(),weights=power.ravel(),minlength=len(patches)*33).reshape(-1,33)
    flat=power.sum(axis=(1,2))<=flat_energy
    hist[flat]=0.;hist[flat,32]=flat_energy
    return hist

@dataclass
class WindowBank:
    width:int
    cx:np.ndarray
    cy:np.ndarray
    valid:np.ndarray
    energy:np.ndarray
    gradient_hist:np.ndarray
    frequency_hist:np.ndarray

    def select(self,box):
        x0,y0,x1,y1=box
        a,b=np.searchsorted(self.cx,[x0,x1],side='left')
        c,d=np.searchsorted(self.cy,[y0,y1],side='left')
        good=self.valid[c:d,a:b]
        return self.energy[c:d,a:b][good],self.gradient_hist[c:d,a:b][good],self.frequency_hist[c:d,a:b][good]

def build_bank(gray,support,w,config):
    stride=config['window_stride']
    yy=np.arange(0,gray.shape[0]-w+1,stride);xx=np.arange(0,gray.shape[1]-w+1,stride)
    rows,cols=np.meshgrid(yy,xx,indexing='ij');rows=rows.ravel();cols=cols.ravel()
    integral=np.pad(np.cumsum(np.cumsum((~support).astype('int32'),axis=0),axis=1),((1,0),(1,0)))
    good=(integral[rows+w,cols+w]-integral[rows,cols+w]-integral[rows+w,cols]+integral[rows,cols])==0
    energy=np.zeros(len(rows));gradient=np.zeros((len(rows),9));frequency=np.zeros((len(rows),33))
    view=np.lib.stride_tricks.sliding_window_view(gray,(w,w))
    indices=np.flatnonzero(good)
    for start in range(0,len(indices),512):
        batch=indices[start:start+512]
        patches=view[rows[batch],cols[batch]]
        energy[batch],gradient[batch]=forward_gradient_hist(patches,config['gradient_flat_threshold'])
        frequency[batch]=frequency_hist(patches,config['fft_flat_energy'],np.asarray(config['fft_radial_edges']))
    shape=(len(yy),len(xx))
    return WindowBank(w,xx+(w-1)/2,yy+(w-1)/2,good.reshape(shape),energy.reshape(shape),gradient.reshape(*shape,9),frequency.reshape(*shape,33))

class Scores:
    def __init__(self,rgb,support,config):
        self.rgb=rgb.astype('float64')/255.;self.support=support;self.cache={}
        self.gray=np.sum(self.rgb*np.asarray(config['luminance_weights'])[None,None,:],axis=2)
        self.banks={w:build_bank(self.gray,support,w,config) for w in [20,40]}

    def block(self,box):
        box=tuple(box)
        if box in self.cache:return self.cache[box]
        x0,y0,x1,y1=box;patch=self.rgb[y0:y1,x0:x1];mask=self.support[y0:y1,x0:x1]
        scores={'GPV':gpv(patch[mask]),'valid_pixels':int(mask.sum())}
        for w,bank in self.banks.items():
            energy,grad,freq=bank.select(box)
            score,en,js=lgd_components(energy,grad)
            scores.update({f'LGD{w}':score,f'energy_dispersion{w}':en,f'gradient_JS{w}':js,
                           f'LFSD{w}':mean_js_to_pool(freq),f'windows{w}':len(energy)})
        scores['LGD']=scores['LGD20']
        components=[scores[k] for k in ['LGD20','LFSD20','LGD40','LFSD40']]
        scores['MTD']=float(np.mean(components)) if np.isfinite(components).all() else float('nan')
        self.cache[box]=scores
        return scores

def make_tree(scores,metric,mode,config):
    h,w=scores.support.shape;side=config['initial_grid'];minimum=config['min_leaf'];alpha=config['threshold_multiplier']
    roots=[(x,y,min(x+side,w),min(y+side,h)) for y in range(0,h,side) for x in range(0,w,side)]
    references=[scores.block(b)[metric] for b in roots] if metric else [float('nan')]*len(roots)
    finite=np.asarray(references)[np.isfinite(references)]
    global_ref=float(finite.mean()) if len(finite) else float('nan')
    leaves=[];nodes=[]
    def visit(box,root,depth):
        x0,y0,x1,y1=box;values=scores.block(box)
        value=values[metric] if metric else float('nan')
        threshold=alpha*(global_ref if mode=='GLOBAL' else references[root]) if metric else float('nan')
        can_split=(x1-x0)//2>=minimum and (y1-y0)//2>=minimum and depth<config['max_depth']
        split=metric is not None and can_split and np.isfinite(value) and np.isfinite(threshold) and value>threshold
        reason='split' if split else 'uniform' if metric is None else 'size_or_depth' if not can_split else 'NA_stop' if not np.isfinite(value) or not np.isfinite(threshold) else 'below_threshold'
        row=dict(x0=x0,y0=y0,x1=x1,y1=y1,root=root,depth=depth,threshold=threshold,decision=reason,**values)
        nodes.append(row)
        if split:
            xm=(x0+x1)//2;ym=(y0+y1)//2
            for child in [(x0,y0,xm,ym),(xm,y0,x1,ym),(x0,ym,xm,y1),(xm,ym,x1,y1)]:visit(child,root,depth+1)
        else:leaves.append(row)
    for i,root in enumerate(roots):visit(root,i,0)
    return leaves,nodes,dict(global_reference=global_ref,root_reference=references,threshold_multiplier=alpha)
