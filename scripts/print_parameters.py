"""Print effective scene parameters used by the selected inference profile."""
from pathlib import Path
import argparse,json,sys
import rasterio

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from qgslic_demo import pipeline as p

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=['coarsened'],default='coarsened')
    parser.add_argument('--scene',choices=['all','ROI2','USA_A','USA_B'],default='all')
    parser.add_argument('--backend',choices=['auto','cpu','cuda'],default='auto')
    args=parser.parse_args();configs,_=p.configuration(ROOT,args.profile);result={}
    for name,cfg in configs.items():
        if args.scene not in ['all',name]:continue
        with rasterio.open(ROOT/cfg['data_dir']/cfg['rgb']) as f:
            gsd=abs(f.transform.a)
        result[name]=dict(profile=args.profile,resolution_m=gsd,segmentation=cfg['segmentation'],
                         gcn=cfg['gcn'],gcn_others_threshold=cfg['threshold'],semantic_mlp=cfg['mlp'])
    descriptor=json.loads((ROOT/'config/structural.json').read_text(encoding='utf-8'))
    from qgslic_demo.acceleration import resolve_backend
    print(json.dumps(dict(backend=resolve_backend(args.backend),quadtree_descriptor_settings=descriptor,scenes=result),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
