"""Run frozen models on a complete native RGB scene using independent2048 tiles."""
from pathlib import Path
import argparse,json,sys
import torch,cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from qgslic_demo.fullscene import predict

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rgb',type=Path,required=True);ap.add_argument('--alphaearth',type=Path,required=True)
    ap.add_argument('--model-region',choices=['ROI1','ROI2','ROI3'],required=True)
    ap.add_argument('--split',type=Path,help='Optional spatial fold metadata0/1/2/255 on the RGB grid; never semantic class labels')
    ap.add_argument('--profile',choices=['coarsened','proposed'],default=None)
    ap.add_argument('--backend',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--workers',type=int,choices=range(1,7),default=3)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--superpixels',type=Path)
    args=ap.parse_args();args.profile=args.profile or ('proposed' if args.model_region=='ROI2' else 'coarsened');torch.set_num_threads(4);cv2.setNumThreads(1)
    result=predict(ROOT,args.rgb,args.alphaearth,args.model_region,args.output,args.split,args.backend,args.workers,args.profile,args.superpixels)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
