"""Run the same stages as the Notebook, with optional crop-native structural resegmentation."""
from pathlib import Path
import argparse
import json
import sys
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from qgslic_demo import pipeline as p
from qgslic_demo import visualize as v


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--resegment',action='store_true',default=True,
        help='Recompute from RGB (the default; no precomputed partitions are distributed)')
    parser.add_argument('--scene',choices=['all','ROI2','USA_A','USA_B'],default='all')
    args=parser.parse_args();torch.set_num_threads(6);start=time.monotonic()
    configs,regions=p.configuration(ROOT);scenes={};records=[]
    for name,cfg in configs.items():
        if args.scene!='all' and name!=args.scene:continue
        context=p.load_scene(ROOT,name,cfg);scenes[name]=context
        for function,kwargs in [(p.quadtree,{}),(p.segment,{'recompute':args.resegment}),(p.extract_features,{}),
            (p.gcn_filter,{}),(p.classify,{}),(p.extract_centers,{}),(p.fill_from_centers,{})]:
            row=function(context,**kwargs);records.append(dict(stage=function.__name__,**row))
            print(json.dumps(records[-1]),flush=True)
    shown=[r for r in regions if r['scene'] in scenes]
    summaries=[p.export_region(scenes[r['scene']],r,ROOT/'demo_outputs') for r in shown]
    if len(shown)==3:
        for stage in ['rgb','tree','superpixels','graph','ae','probability','mask','centers','final']:
            fig=v.stage_figure(scenes,shown,stage,ROOT/'demo_outputs/gallery_figures');plt.close(fig)
        fig=v.workflow_figure(ROOT/'demo_outputs/gallery_figures');plt.close(fig)
    result=dict(status='PASS',stages=records,regions=summaries,seconds=time.monotonic()-start,
        interpretation='Display-only windows, not independent test metrics.')
    (ROOT/'demo_outputs/run_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='PASS',seconds=result['seconds'],regions=summaries)),flush=True)


if __name__=='__main__':main()
