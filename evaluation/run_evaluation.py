"""Compute fresh metrics from input RGB, GT, masks and frozen model weights.

No predictions, partitions, expected scores or old run reports are required.
"""
from pathlib import Path
import argparse,copy,csv,json,sys,time
sys.dont_write_bytecode=True
import numpy as np
import rasterio
import torch
from scipy import ndimage as ndi

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from qgslic_demo import pipeline as p
from metric_definitions import evaluate,summarize
from boundary_definitions import boundary_counts,summarize_boundaries

CLASSES={'ROI2':list(range(1,9)),'USA':[0,4,5,24,61,121,176,236]}

def read(path):
    with rasterio.open(path) as f:return f.read(1)
def save(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')
def table(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def features_for_kernel(scene,kernel):
    if kernel==7:return scene['features']
    ids=scene['objects'];n=len(scene['area'])
    core=np.ones(ids.shape,bool) if kernel==0 else ((ndi.minimum_filter(ids,size=kernel,mode='constant',cval=-1)==ids)&(ndi.maximum_filter(ids,size=kernel,mode='constant',cval=n)==ids))
    cy,cx=scene['centroid_y'],scene['centroid_x'];geom,names=p.features.compute_geometry(ids,scene['area'],cy,cx)
    frame=scene['config']['source_window'];geom[:,-2]=(cx+frame['col'])/frame['parent_width'];geom[:,-1]=(cy+frame['row'])/frame['parent_height']
    _,vhr,_,_=p.features.compute_uav_features(scene['rgb'],ids,core,geom,names)
    _,ae,_,_=p.features.aggregate_alphaearth(scene['folder']/scene['config']['alphaearth'],ids,core,scene['profile']['transform'],scene['profile']['crs'],cy,cx)
    return np.column_stack([vhr,ae]).astype(np.float32)

def main():
    windows=json.loads((ROOT/'evaluation/windows.json').read_text(encoding='utf-8'))
    ap=argparse.ArgumentParser()
    ap.add_argument('--resegment',action='store_true',default=True,help='Fresh RGB segmentation is always the default')
    ap.add_argument('--window',choices=[w['name'] for w in windows],help='Evaluate one window; default: all five')
    args=ap.parse_args();torch.set_num_threads(4)
    if args.window:windows=[w for w in windows if w['name']==args.window]
    out=ROOT/'demo_outputs/evaluation';out.mkdir(parents=True,exist_ok=True)
    pooled={};boundary_pool={};kernel_pool={};binary={};runs=[]
    for item in windows:
        started=time.perf_counter();name=item['name'];family=item['family'];classes=CLASSES[family]
        cfg=copy.deepcopy(item['config']);scene=p.load_scene(ROOT,name,cfg)
        p.quadtree(scene);p.segment(scene,recompute=True)
        p.extract_features(scene);p.gcn_filter(scene);p.classify(scene);p.extract_centers(scene);p.fill_from_centers(scene)
        final=scene['final'].copy();gt=read(scene['folder']/cfg['reference']);mask=read(scene['folder']/'fixed_test_mask.tif').astype(bool)
        gated=evaluate(gt,final,mask,classes)
        features=scene['features'];keep=scene['keep'].copy()
        scene['keep']=np.ones(len(keep),bool);p.classify(scene)
        ungated=evaluate(gt,scene['node_prediction'][scene['objects']],mask,classes);scene['keep']=keep
        for variant,value in [('with_gate',gated),('without_gate',ungated)]:
            key=family+'/'+variant
            pooled[key]=pooled.get(key,np.zeros((8,9),np.int64))+np.array(value['confusion_matrix'])
        for kernel in [0,3,5,7]:
            scene['features']=features if kernel==7 else features_for_kernel(scene,kernel)
            p.classify(scene);value=evaluate(gt,scene['node_prediction'][scene['objects']],mask,classes)
            key=(family,kernel);kernel_pool[key]=kernel_pool.get(key,np.zeros((8,9),np.int64))+np.array(value['confusion_matrix'])
        scene['features']=features
        z=boundary_counts(final,gt,mask,classes)
        if family not in boundary_pool:boundary_pool[family]=z
        else:
            for key,value in z.items():boundary_pool[family][key]=(np.array(boundary_pool[family][key])+value).tolist() if isinstance(value,list) else boundary_pool[family][key]+value
        valid=mask&np.isin(gt,classes+[cfg['others_code']]);yy=gt[valid]==cfg['others_code'];pp=~keep[scene['objects']][valid]
        binary[family]=binary.get(family,np.zeros((2,2),np.int64))+np.bincount(yy.astype(int)*2+pp.astype(int),minlength=4).reshape(2,2)
        local=out/name;local.mkdir(exist_ok=True)
        p.write_raster(local/'final_classes.tif',final,scene['profile'],65535)
        save(local/'metrics.json',gated)
        runs.append(dict(window=name,n=gated['n'],seconds=time.perf_counter()-started,recomputed_from_RGB=True))
        print('GENERATED',name,'valid scored pixels',gated['n'],flush=True)
    aggregates={key:summarize(cm,CLASSES[key.split('/')[0]]) for key,cm in pooled.items()}
    save(out/'aggregate_metrics.json',aggregates)
    kernel_rows=[]
    for (family,kernel),cm in kernel_pool.items():
        value=summarize(cm,CLASSES[family]);kernel_rows.append(dict(region=family,kernel=kernel,**{k:value[k] for k in ['n','OA_percent','AA_percent','Kappa','mIoU_percent','Macro_F1']}))
    table(out/'kernel_sensitivity.csv',kernel_rows)
    table(out/'boundary_metrics.csv',[dict(region=family,**summarize_boundaries(value)) for family,value in boundary_pool.items()])
    save(out/'gate_confusions.json',{family:value.tolist() for family,value in binary.items()})
    save(out/'run_record.json',dict(status='PASS',runs=runs,expected_predictions_used=False,expected_metrics_used=False,
        protocol='Original fixed eight-class non-others test mask; rejected valid GT remains an error; archived regional weights, not an independent geographic test'))
    print('PASS: fresh evaluation exported to',out.relative_to(ROOT),flush=True)

if __name__=='__main__':main()
