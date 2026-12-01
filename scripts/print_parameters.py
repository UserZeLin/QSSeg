"""Print effective scene parameters used by the selected inference profile."""
from pathlib import Path
import argparse,json,sys
import rasterio
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from qgslic_demo import pipeline as p

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=['coarsened','proposed'],default='proposed')
    parser.add_argument('--scene',choices=['all','ROI1','ROI2','ROI3'],default='all')
    parser.add_argument('--backend',choices=['auto','cpu','cuda'],default='auto')
    args=parser.parse_args();configs,_=p.configuration(ROOT,args.profile);result={}
    for name,cfg in configs.items():
        if args.scene not in ['all',name]:continue
        with rasterio.open(ROOT/cfg['data_dir']/cfg['rgb']) as f:
            gsd=abs(f.transform.a)
        result[name]=dict(profile=args.profile,resolution_m=gsd,segmentation=cfg['segmentation'],
                         gcn=cfg.get('gate_checkpoints',[cfg['gcn']]),gate_kind=cfg.get('gate_kind','single_binary85'),
                         gate_thresholds=[float(torch.load(ROOT/v,map_location='cpu',weights_only=True)['threshold']) for v in cfg['gate_checkpoints']] if cfg.get('gate_kind') else cfg['threshold'],
                         total_neural_parameters=19979 if cfg.get('gate_kind') else 17609,
                         semantic_core_kernel=2*cfg.get('core_radius_pixels',3)+1,semantic_mlp=cfg['mlp'])
    if not result:parser.error('Selected scene is not supported by this profile')
    descriptor=json.loads((ROOT/'config/structural.json').read_text(encoding='utf-8'))
    from qgslic_demo.acceleration import resolve_backend
    print(json.dumps(dict(backend=resolve_backend(args.backend),quadtree_descriptor_settings=descriptor,scenes=result),ensure_ascii=False,indent=2))

if __name__=='__main__':main()
