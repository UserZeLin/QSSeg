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
    parser.add_argument('--scene',choices=['all','ROI1','ROI2','ROI3'],default='all')
    parser.add_argument('--profile',choices=['coarsened','proposed'],default='proposed')
    parser.add_argument('--backend',choices=['auto','cpu','cuda'],default='auto')
    parser.add_argument('--workers',type=int,choices=range(1,7),default=1)
    args=parser.parse_args();torch.set_num_threads(4);start=time.monotonic()
    from qgslic_demo.execution import warmup,ordered_map
    if args.workers>1:
        import cv2
        cv2.setNumThreads(1)
        warmup(args.backend)
    configs,regions=p.configuration(ROOT,args.profile);scenes={};records=[]
    selected=[(name,cfg) for name,cfg in configs.items() if args.scene in ['all',name]]
    if not selected:parser.error('Selected scene is not supported by this profile')
    def run_scene(item):
        name,cfg=item;context=p.load_scene(ROOT,name,cfg);context['backend']=args.backend;stages=[]
        for function,kwargs in [(p.quadtree,{}),(p.segment,{'recompute':args.resegment}),(p.extract_features,{}),
            (p.gcn_filter,{}),(p.classify,{}),(p.extract_centers,{}),(p.fill_from_centers,{})]:
            row=function(context,**kwargs);stages.append(dict(stage=function.__name__,**row))
            print(json.dumps(stages[-1]),flush=True)
        return name,context,stages
    for name,context,stages in ordered_map(run_scene,selected,args.workers):
        scenes[name]=context;records.extend(stages)
    shown=[r for r in regions if r['scene'] in scenes]
    output=ROOT/'demo_outputs'/args.profile;output.mkdir(parents=True,exist_ok=True)
    summaries=[p.export_region(scenes[r['scene']],r,output) for r in shown]
    if len(shown)==3:
        for stage in ['rgb','tree','superpixels','graph','ae','probability','mask','centers','final']:
            fig=v.stage_figure(scenes,shown,stage,output/'gallery_figures');plt.close(fig)
        fig=v.workflow_figure(output/'gallery_figures');plt.close(fig)
    result=dict(status='PASS',stages=records,regions=summaries,seconds=time.monotonic()-start,workers=args.workers)
    (output/'run_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(status='PASS',seconds=result['seconds'],regions=summaries)),flush=True)


if __name__=='__main__':main()
