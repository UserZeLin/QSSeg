"""Single-image stage figures and multi-image comparisons for the README."""
import io
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from rasterio.windows import Window
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch,Rectangle

from .pipeline import crop,NODATA

USA_COLORS={0:(235,210,60),4:(230,135,50),5:(80,180,70),24:(190,135,50),61:(175,160,130),
            121:(140,140,140),176:(65,145,75),236:(190,115,195)}
ROI_COLORS={1:(255,160,50),2:(235,210,60),3:(80,180,70),4:(190,135,50),5:(60,135,220),
            6:(30,100,50),7:(220,115,200),8:(165,165,155)}
USA_NAMES={0:'corn',4:'sorghum',5:'soybeans',24:'winter wheat',61:'fallow / idle',121:'developed',176:'grass / pasture',236:'double crop'}
ROI_NAMES={1:'pineapple',2:'sugarcane',3:'banana',4:'wheat',5:'water',6:'forest',7:'plastic',8:'overland bg.'}


def color_classes(scene,values):
    colors=ROI_COLORS if scene['config']['others_code']==9 else USA_COLORS
    image=np.full((*values.shape,3),245,dtype=np.uint8)
    for code,rgb in colors.items():image[values==code]=rgb
    return image


def boundaries(labels):
    result=np.zeros(labels.shape,bool)
    result[1:]|=labels[1:]!=labels[:-1];result[:,1:]|=labels[:,1:]!=labels[:,:-1]
    return result


def ae_preview(scene,region):
    with rasterio.open(scene['folder']/scene['config']['alphaearth']) as f:
        cube=f.read([1,2,3]).astype(np.float32)
        source_transform=f.transform;source_crs=f.crs
    low=np.percentile(cube,[2],axis=(1,2))[0][:,None,None]
    high=np.percentile(cube,[98],axis=(1,2))[0][:,None,None]
    native=np.clip((cube-low)/np.maximum(high-low,1e-8)*255,0,255).astype(np.uint8)
    out=np.zeros((3,2048,2048),np.uint8)
    transform=rasterio.windows.transform(Window(region['col'],region['row'],2048,2048),scene['profile']['transform'])
    for band in range(3):
        reproject(native[band],out[band],src_transform=source_transform,src_crs=source_crs,
            dst_transform=transform,dst_crs=scene['profile']['crs'],resampling=Resampling.nearest)
    return np.moveaxis(out,0,-1)


def stage_figure(scenes,regions,stage,output_root=None):
    count=len(regions)
    if not count:raise ValueError('Select at least one image to display.')
    size=(8,8.9 if stage=='final' else 8.3) if count==1 else (5*count,6.1 if stage=='final' else 5.4)
    fig,axes=plt.subplots(1,count,figsize=size,constrained_layout=True)
    axes=np.atleast_1d(axes)
    titles=dict(rgb='1. RGB inputs: fixed 2048 x 2048 display windows',
        tree='2. GPV+MTD full-root budget tree: 481 seeds per 2048 crop',
        superpixels='3. Structural QGSLIC + ISLAND64, computed inside each crop',
        graph='5. Crop-local object graph; cross-split edges removed',
        ae='4. AlphaEarth 64D inputs: first three bands for visualization only',
        probability='6. GCN others scores: ROI2 threshold 0.8; USA threshold 0.25',
        mask='7. GCN filter: RGB retained / red removed',
        centers='8. Predicted class carried by a real pixel inside the object core',
        final='9. Center classes filled by object ID; white = GCN removed')
    if count==1:
        scene=scenes[regions[0]['scene']]
        titles['rgb']='1. RGB input: one 2048 x 2048 image'
        titles['probability']=f"6. GCN others scores: threshold {scene['config']['threshold']}"
    for ax,region in zip(axes,regions):
        scene=scenes[region['scene']];rgb=crop(scene,region,scene['rgb'])
        ax.set_title(region['name'],fontsize=12);ax.set_axis_off()
        if stage=='rgb':ax.imshow(rgb)
        elif stage=='ae':ax.imshow(ae_preview(scene,region))
        elif stage=='tree':
            ax.imshow(rgb)
            for x0,y0,x1,y1 in scene['tree_blocks']:
                if x1<region['col'] or x0>=region['col']+2048 or y1<region['row'] or y0>=region['row']+2048:continue
                ax.add_patch(Rectangle((x0-region['col'],y0-region['row']),x1-x0,y1-y0,fill=False,edgecolor='cyan',linewidth=.35))
            pts=scene['initial_centers'];inside=(pts[:,0]>=region['row'])&(pts[:,0]<region['row']+2048)&(pts[:,1]>=region['col'])&(pts[:,1]<region['col']+2048)
            ax.scatter(pts[inside,1]-region['col'],pts[inside,0]-region['row'],s=1,c='yellow')
        else:
            ids=crop(scene,region,scene['objects'])
            if stage=='superpixels':
                image=rgb.copy();image[boundaries(ids)]=[255,60,40];ax.imshow(image)
            elif stage=='graph':
                ax.imshow(rgb)
                inside=np.zeros(len(scene['area']),bool);inside[np.unique(ids)]=True
                edge=scene['safe_edge'];use=inside[edge[0]]&inside[edge[1]]
                edge=edge[:,use];edge=edge[:,::max(1,edge.shape[1]//1500)]
                positions=np.column_stack([scene['centroid_x']-region['col'],scene['centroid_y']-region['row']])
                ax.add_collection(LineCollection(positions[edge.T],colors='cyan',linewidths=.25,alpha=.7))
            elif stage=='probability':
                im=ax.imshow(scene['probabilities'][ids],vmin=0,vmax=1,cmap='magma')
                fig.colorbar(im,ax=ax,fraction=.04,pad=.02)
            elif stage=='mask':
                ax.imshow(rgb);removed=~scene['keep'][ids]
                overlay=np.zeros((*ids.shape,4));overlay[removed]=[1.,0.,0.,.65];ax.imshow(overlay)
            elif stage=='centers':
                ax.imshow(rgb)
                yy=scene['center_y']-region['row'];xx=scene['center_x']-region['col']
                selected=scene['keep']&(yy>=0)&(yy<2048)&(xx>=0)&(xx<2048)
                colors=ROI_COLORS if scene['config']['others_code']==9 else USA_COLORS
                for code,rgb_code in colors.items():
                    match=selected&(scene['node_prediction']==code)
                    ax.scatter(xx[match],yy[match],s=4,color=np.array(rgb_code)/255)
            elif stage=='final':
                ax.imshow(color_classes(scene,crop(scene,region,scene['final'])))
                colors=ROI_COLORS if scene['config']['others_code']==9 else USA_COLORS
                names=ROI_NAMES if scene['config']['others_code']==9 else USA_NAMES
                handles=[Patch(color=np.array(colors[k])/255,label=names[k]) for k in scene['config']['semantic_classes']]
                ax.legend(handles=handles,ncol=3,fontsize=6,loc='upper center',bbox_to_anchor=(.5,-.02),frameon=False)
        ax.set_xlim(-.5,2047.5);ax.set_ylim(2047.5,-.5)
    fig.suptitle(titles[stage]+'\nDisplay crops may contain training and validation pixels; not an independent benchmark',fontsize=12)
    if output_root:
        folder=Path(output_root);folder.mkdir(parents=True,exist_ok=True)
        fig.savefig(folder/(stage+'.png'),dpi=110,bbox_inches='tight',pad_inches=.15)
    return fig


def workflow_figure(output_root=None):
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(14,3.3));ax.set_xlim(0,14);ax.set_ylim(0,3);ax.axis('off')
    boxes=[('RGB + native AE64',.1,1.7),('GPV+MTD tree + QGSLIC',2.45,1.7),('Core VHR21 + AE64',4.8,1.7),
           ('Graph + binary GCN',7.15,1.7),('Remove others',9.5,1.7),('MLP on retained nodes',9.5,.3),
           ('In-core center + class',7.15,.3),('Fill by superpixel ID',4.8,.3),('GeoTIFF / PNG / points',2.45,.3)]
    for text,x,y in boxes:
        ax.add_patch(FancyBboxPatch((x,y),2.1,.7,boxstyle='round,pad=.04',facecolor='#e8f1f7',edgecolor='#2f6582'))
        ax.text(x+1.05,y+.35,text,ha='center',va='center',fontsize=9)
    for a,b in [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8)]:
        _,x0,y0=boxes[a];_,x1,y1=boxes[b]
        if y0==y1:
            if x1>x0:start=(x0+2.15,y0+.35);end=(x1-.05,y1+.35)
            else:start=(x0-.05,y0+.35);end=(x1+2.15,y1+.35)
        else:start=(x0+1.05,y0-.05);end=(x1+1.05,y1+.75)
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',lw=1.5,color='#2f6582'))
    fig.tight_layout()
    if output_root:
        Path(output_root).mkdir(exist_ok=True,parents=True)
        fig.savefig(Path(output_root)/'workflow.png',dpi=140)
        fig.savefig(Path(output_root)/'workflow.svg')
    return fig
