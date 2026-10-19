"""Recompute USA_A seeds/superpixels and render reference-label majority fill.

The last panel uses ground-truth labels directly. It is a GT-assisted
structural illustration, not classifier output or independent accuracy.
"""
from pathlib import Path
import sys,json,csv,hashlib,argparse,shutil
import numpy as np
import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from qgslic_demo import pipeline as p
from qgslic_demo.visualize import USA_COLORS,USA_NAMES,boundaries

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--update-readme-image',action='store_true',help='Explicitly replace the static README illustration')
    args=parser.parse_args()
    cfg=json.loads((ROOT/'config/scenes.json').read_text(encoding='utf-8'))['USA_A']
    folder=ROOT/cfg['data_dir'];out=ROOT/'demo_outputs/USA_A_reference_demo';out.mkdir(parents=True,exist_ok=True)
    scene=p.load_scene(ROOT,'USA_A',cfg)
    p.quadtree(scene)
    p.segment(scene,recompute=True)
    seeds=scene['initial_centers']
    ids=scene['objects'];profile=scene['profile'].copy()
    with rasterio.open(folder/cfg['reference']) as f:
        gt=f.read(1);nodata=f.nodata
        assert f.crs==profile['crs'] and f.transform.almost_equals(profile['transform']) and f.shape==ids.shape
    assert ids.shape==(2048,2048) and len(seeds)==481
    assert np.array_equal(np.unique(ids),np.arange(481))
    valid=np.isfinite(gt)
    if nodata is not None:valid&=gt!=nodata
    codes=np.unique(gt[valid]);n=int(ids.max())+1
    votes=np.stack([np.bincount(ids[valid&(gt==c)],minlength=n) for c in codes],axis=1)
    support=votes.sum(1);node=codes[votes.argmax(1)].astype(np.uint16);node[support==0]=65535
    filled=node[ids]
    assert set(np.unique(filled))<=set(int(c) for c in codes)|{65535}
    assert 0 in codes and 1 in codes,'Corn and others remain valid reference labels'
    p.write_raster(out/'reference_majority_fill.tif',filled,profile,65535)
    with (out/'object_reference_labels.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['object_id','reference_majority_class','valid_reference_pixels','majority_reference_pixels'])
        for i in range(n):writer.writerow([i,int(node[i]),int(support[i]),int(votes[i].max())])
    with (out/'initial_seeds.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['seed','row','col'])
        for i,(y,x) in enumerate(seeds):writer.writerow([i,float(y),float(x)])
    rgb=scene['rgb'];overlay=rgb.copy();overlay[boundaries(ids)]=[255,60,40]
    colors=dict(USA_COLORS);colors[1]=(205,205,205);names=dict(USA_NAMES);names[1]='others (reference)'
    color=np.full((*filled.shape,3),245,np.uint8)
    for code,value in colors.items():color[filled==code]=value
    titles=['Seed points (481)','Structural QGSLIC superpixels','Reference-label majority fill']
    def draw(ax,index):
        ax.imshow(rgb if index==0 else overlay if index==1 else color)
        if index==0:ax.scatter(seeds[:,1],seeds[:,0],s=7,c='#ffdf42',edgecolors='black',linewidths=.25)
        ax.set_title(titles[index],fontsize=12,pad=9);ax.axis('off')
    for i,name in enumerate(['seeds.png','superpixels.png','reference_fill.png']):
        fig,ax=plt.subplots(figsize=(7,7.3));draw(ax,i);fig.tight_layout()
        fig.savefig(out/name,dpi=200);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,5.6))
    for i,ax in enumerate(axes):draw(ax,i)
    fig.subplots_adjust(left=.008,right=.992,bottom=.15,top=.90,wspace=.025)
    present=[int(c) for c in np.unique(filled) if c!=65535]
    handles=[Patch(facecolor=np.array(colors[c])/255,label=names[c]) for c in present]
    if np.any(filled==65535):handles.append(Patch(facecolor=(245/255,)*3,label='No valid reference'))
    fig.legend(handles=handles,loc='lower center',ncol=4,frameon=False,fontsize=9,bbox_to_anchor=(.5,.015))
    fig.suptitle('USA_A | 2048 x 2048 | GT-assisted structural illustration',fontsize=14,y=.98)
    figure=out/'overview.png';fig.savefig(figure,dpi=150);plt.close(fig)
    if args.update_readme_image:shutil.copy2(figure,ROOT/'assets/usa_a_reference_demo.png')
    sources=[folder/cfg['rgb'],folder/cfg['reference'],ROOT/'config/scenes.json']
    record=dict(scene='USA_A',shape=list(ids.shape),seed_count=len(seeds),object_count=n,
        fill_method='Majority valid original reference label per complete object ID; fill that original ID',
        valid_reference_pixels=int(valid.sum()),excluded_reference_nodata=nodata,
        reference_classes=[int(c) for c in codes],others_included=True,corn_zero_included=True,
        tie_policy='Smallest numeric reference code among tied majority counts',objects_without_valid_reference=int((support==0).sum()),
        ground_truth_assisted=True,classifier_predictions=False,accuracy_claim=False,
        output_raster='demo_outputs/USA_A_reference_demo/reference_majority_fill.tif',
        figure='demo_outputs/USA_A_reference_demo/overview.png',
        sources=[dict(path=str(s.relative_to(ROOT)).replace('\\','/'),sha256=digest(s)) for s in sources])
    (out/'provenance.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print('PASS: USA_A seeds, freshly computed superpixels and GT-majority label fill exported')

if __name__=='__main__':main()
