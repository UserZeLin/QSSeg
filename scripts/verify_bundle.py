"""Verify runtime files and optionally generated inference exports."""
from pathlib import Path
import argparse, csv, hashlib, json, sys
import numpy as np
import rasterio
import torch

ROOT=Path(__file__).resolve().parents[1]

def load(path):return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(2**20),b''):h.update(part)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outputs',action='store_true')
    parser.add_argument('--output-root',type=Path,default=ROOT/'demo_outputs/coarsened')
    args=parser.parse_args()
    manifest=load(ROOT/'manifest.json')
    assert manifest['release_type']=='clean_deployment'
    for entry in manifest['files']:
        path=ROOT/entry['path']
        assert path.is_file() and sha(path)==entry['sha256'],entry['path']
    sys.path.insert(0,str(ROOT/'src'))
    from qgslic_demo.pipeline import configuration
    configs,_=configuration(ROOT)
    assert set(load(ROOT/'config/profiles.json'))=={'coarsened','proposed'}
    for name,cfg in configs.items():
        with rasterio.open(ROOT/cfg['data_dir']/cfg['rgb']) as f:
            assert f.shape==(2048,2048) and f.count>=3 and f.dtypes[0]=='uint8'
            shape,crs,transform=f.shape,f.crs,f.transform
        with rasterio.open(ROOT/cfg['data_dir']/cfg['split']) as f:
            assert f.shape==shape and f.crs==crs and f.transform.almost_equals(transform,precision=.001*abs(transform.a))
            assert np.isin(f.read(1),[0,1,2,255]).all()
        with rasterio.open(ROOT/cfg['data_dir']/cfg['alphaearth']) as f:assert f.count>=64 and f.crs==crs
        for key in ['gcn','mlp']:
            ck=torch.load(ROOT/cfg[key],map_location='cpu',weights_only=True)
            assert ck['in_dim']==85 and len(ck['scaler_mean'])==85
            assert not {'validation','best_epoch','seed'}&set(ck)
            if key=='mlp':assert ck['classes']==cfg['semantic_classes']
        assert cfg['segmentation']['compactness']==20 and cfg['segmentation']['iterations']==6
    proposed,_=configuration(ROOT,'proposed')
    assert set(proposed)=={'ROI2'}
    cfg=proposed['ROI2']
    assert cfg['core_radius_pixels']==2 and cfg['gate_kind']=='two_stage_vhr'
    total=7815
    from qgslic_demo.models import QuadtreeGCN
    for dim,name in zip([21,33],cfg['gate_checkpoints']):
        ck=torch.load(ROOT/name,map_location='cpu',weights_only=True)
        assert ck['in_dim']==dim and ck['scaler_mean'].shape==(dim,) and (ck['scaler_scale']>0).all()
        model=QuadtreeGCN(dim,64,.35);model.load_state_dict(ck['state_dict'])
        assert 0<ck['threshold']<1
        total+=sum(p.numel() for p in model.parameters())
    assert total==19979
    verified=[]
    if args.outputs:
        for summary_path in sorted(args.output_root.rglob('summary.json')):
            folder=summary_path.parent;summary=load(summary_path)
            with rasterio.open(folder/'final_classes.tif') as f:
                final=f.read(1);assert f.shape==(2048,2048) and f.nodata==65535
                crs,transform=f.crs,f.transform
            arrays={}
            keys=['superpixel_ids','retained_mask','center_classes']
            keys+=['gate_score','others_probability_stage1','others_probability_stage2'] if summary.get('gate_kind')=='two_stage_vhr' else ['others_probability']
            for key in keys:
                with rasterio.open(folder/(key+'.tif')) as f:
                    assert f.shape==final.shape and f.crs==crs and f.transform.almost_equals(transform)
                    arrays[key]=f.read(1)
            ids=arrays['superpixel_ids'];keep=arrays['retained_mask'].astype(bool)
            if summary.get('gate_kind')=='two_stage_vhr':
                assert np.array_equal(keep,arrays['gate_score']<1.)
                t1,t2=summary['gate_thresholds']
                assert np.array_equal(keep,(arrays['others_probability_stage1']<t1)&(arrays['others_probability_stage2']<t2))
            else:
                assert np.array_equal(keep,arrays['others_probability']<summary['threshold'])
            assert np.array_equal(final!=65535,keep)
            assert set(np.unique(final))<=set(summary['classes'])|{65535}
            lookup=np.full(int(ids.max())+1,65535,np.uint16)
            with (folder/'centers.csv').open(encoding='utf-8-sig',newline='') as f:
                for point in csv.DictReader(f):
                    node=int(point['object_id']);lookup[node]=int(point['class_code'])
                    y,x=int(point['window_row']),int(point['window_col'])
                    assert ids[y,x]==node and arrays['center_classes'][y,x]==int(point['class_code'])
            assert np.array_equal(final,lookup[ids])
            verified.append(str(folder))
        assert verified,'No inference summaries found in --output-root'
    print(json.dumps(dict(status='PASS',manifest_files=len(manifest['files']),verified_outputs=verified),indent=2))

if __name__=='__main__':main()
