"""Verify a clean source release, or validate outputs generated after deployment."""
from pathlib import Path
import argparse,csv,hashlib,json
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
    ap=argparse.ArgumentParser()
    ap.add_argument('--outputs',action='store_true',help='Validate generated inference exports instead of requiring an empty output tree')
    args=ap.parse_args()
    manifest=load(ROOT/'manifest.json');assert manifest['release_type']=='clean_deployment'
    forbidden={'demo_outputs','outputs','cache','expected'}
    for row in manifest['files']:
        relative=Path(row['path']);assert not(set(relative.parts)&forbidden),row['path']
        assert relative.name not in ['objects_frozen.tif','quadtree_labels.tif','final_classes.tif','unet_archived_prediction.tif','deeplabv3_archived_prediction.tif']
        path=ROOT/relative;assert path.is_file(),row['path']
        if not(args.outputs and relative.suffix=='.ipynb'):
            assert sha(path)==row['sha256'],'File changed: '+row['path']
    configs=load(ROOT/'config/scenes.json')
    for name,cfg in configs.items():
        assert cfg['frozen_objects'] is None
        with rasterio.open(ROOT/cfg['data_dir']/cfg['rgb']) as f:
            assert f.shape==(2048,2048) and f.count>=3 and f.dtypes[0]=='uint8'
            shape,crs,transform=f.shape,f.crs,f.transform
        for key in ['reference','split']:
            with rasterio.open(ROOT/cfg['data_dir']/cfg[key]) as f:
                # ROI2 reference headers round origins by <0.001 native pixel.
                tolerance=1e-3*min(abs(transform.a),abs(transform.e))
                assert f.shape==shape and f.crs==crs and f.transform.almost_equals(transform,precision=tolerance),(name,key)
        with rasterio.open(ROOT/cfg['data_dir']/cfg['alphaearth']) as f:assert f.count==64 and f.crs==crs
        for key in ['gcn','mlp']:
            ck=torch.load(ROOT/cfg[key],map_location='cpu',weights_only=True)
            assert ck['in_dim']==85 and len(ck['scaler_mean'])==85
            if key=='mlp':assert ck['classes']==cfg['semantic_classes']
    notebooks=[]
    for path in sorted((ROOT/'notebooks').glob('*.ipynb')):
        book=load(path);code=[c for c in book['cells'] if c['cell_type']=='code']
        assert code
        if not args.outputs:
            assert all(c.get('execution_count') is None and c.get('outputs',[])==[] for c in code),path.name
        else:assert all(o['output_type']!='error' for c in code for o in c.get('outputs',[])),path.name
        notebooks.append(path.name)
    assert {p.name for p in (ROOT/'assets').iterdir() if p.is_file()}=={'framework6.jpg','usa_a_reference_demo.png'}
    if not args.outputs:
        for directory in ['demo_outputs','outputs','evaluation/expected']:
            assert not any(p.is_file() for p in (ROOT/directory).rglob('*')),'Generated outputs must not ship: '+directory
        print(json.dumps(dict(status='PASS',mode='clean_deployment',manifest_files=len(manifest['files']),
            notebooks_cleared=notebooks,packaged_predictions=0,readme_static_images=2),indent=2))
        return
    verified=[]
    for summary_path in sorted((ROOT/'demo_outputs').rglob('summary.json')):
        folder=summary_path.parent;summary=load(summary_path)
        with rasterio.open(folder/'final_classes.tif') as f:
            final=f.read(1);assert f.shape==(2048,2048) and f.nodata==65535
            crs,transform=f.crs,f.transform
        arrays={}
        for key in ['superpixel_ids','others_probability','retained_mask','center_classes']:
            with rasterio.open(folder/(key+'.tif')) as f:
                assert f.shape==final.shape and f.crs==crs and f.transform.almost_equals(transform)
                arrays[key]=f.read(1)
        keep=arrays['retained_mask'].astype(bool);ids=arrays['superpixel_ids']
        assert np.array_equal(keep,arrays['others_probability']<summary['threshold'])
        assert np.array_equal(final!=65535,keep)
        assert set(np.unique(final))<=set(summary['classes'])|{65535}
        with (folder/'centers.csv').open(encoding='utf-8-sig',newline='') as f:points=list(csv.DictReader(f))
        lookup=np.full(int(ids.max())+1,65535,np.uint16)
        for point in points:
            node=int(point['object_id']);lookup[node]=int(point['class_code'])
            y,x=int(point['window_row']),int(point['window_col'])
            assert ids[y,x]==node
            assert arrays['center_classes'][y,x]==int(point['class_code'])
        assert np.array_equal(final,lookup[ids])
        verified.append(str(folder.relative_to(ROOT)))
    assert verified,'Run the notebook or scripts/run_demo.py first; no inference exports found.'
    print(json.dumps(dict(status='PASS',mode='generated_outputs',verified=verified),indent=2))

if __name__=='__main__':main()
