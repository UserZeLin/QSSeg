"""Run the current pipeline on a georeferenced 2048 square or crop a larger RGB."""
from pathlib import Path
import argparse,sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import rasterio
from rasterio.windows import Window,from_bounds
import numpy as np
import torch
from qgslic_demo import pipeline as p

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rgb',required=True,type=Path);ap.add_argument('--alphaearth',required=True,type=Path)
    ap.add_argument('--model-region',choices=['ROI1','ROI2','ROI3'],required=True)
    ap.add_argument('--profile',choices=['coarsened','proposed'],default=None)
    ap.add_argument('--backend',choices=['auto','cpu','cuda'],default='auto')
    ap.add_argument('--row',type=int);ap.add_argument('--col',type=int)
    ap.add_argument('--output',type=Path,default=ROOT/'demo_outputs/new_image')
    args=ap.parse_args();args.profile=args.profile or ('proposed' if args.model_region=='ROI2' else 'coarsened');torch.set_num_threads(4);rgb=args.rgb.resolve();ae=args.alphaearth.resolve()
    args.output=args.output.expanduser().resolve()
    if any(args.output.is_relative_to(ROOT/k) for k in ['data','weights','src','config','scripts','docs','notebooks','assets']):
        ap.error('Write generated files outside repository inputs and sources')
    if args.output==rgb or args.output==ae:ap.error('Output directory must not overwrite an input')
    if (args.row is None)!=(args.col is None):ap.error('Supply --row and --col together (zero-based pixels)')
    with rasterio.open(rgb) as f:
        if args.row is None and f.shape!=(2048,2048):ap.error('Large RGB requires explicit --row and --col')
        if args.row is not None:
            if min(args.row,args.col)<0 or args.row+2048>f.height or args.col+2048>f.width:ap.error('Crop is outside RGB bounds')
            window=Window(args.col,args.row,2048,2048)
            if not np.all(f.read_masks([1,2,3],window=window)>0):ap.error('Crop contains invalid RGB pixels')
            cube=f.read([1,2,3],window=window);profile=f.profile.copy()
            profile.update(count=3,height=2048,width=2048,transform=f.window_transform(window),compress='deflate')
            input_dir=args.output/'inputs';input_dir.mkdir(parents=True,exist_ok=True)
            rgb=input_dir/'rgb.tif'
            with rasterio.open(rgb,'w',**profile) as dst:dst.write(cube)
    # Crop AE to a covering native grid, avoiding loading a full-scene64-band cube.
    with rasterio.open(rgb) as f:bounds=f.bounds;crs=f.crs
    with rasterio.open(ae) as f:
        if f.count<64 or f.crs!=crs:ap.error('AE requires64bands and matching CRS')
        if f.bounds.left>bounds.left or f.bounds.right<bounds.right or f.bounds.bottom>bounds.bottom or f.bounds.top<bounds.top:ap.error('AE must cover the complete crop')
        w=from_bounds(*bounds,f.transform);r0=max(0,int(np.floor(w.row_off))-1);c0=max(0,int(np.floor(w.col_off))-1)
        r1=min(f.height,int(np.ceil(w.row_off+w.height))+1);c1=min(f.width,int(np.ceil(w.col_off+w.width))+1)
        window=Window(c0,r0,c1-c0,r1-r0);cube=f.read(list(range(1,65)),window=window)
        profile=f.profile.copy();profile.update(count=64,height=cube.shape[1],width=cube.shape[2],transform=f.window_transform(window),compress='deflate')
        input_dir=args.output/'inputs';input_dir.mkdir(parents=True,exist_ok=True);ae=input_dir/'alphaearth64.tif'
        with rasterio.open(ae,'w',**profile) as dst:dst.write(cube)
    scene,region=p.input_figure(ROOT,rgb,args.model_region,ae,segmentation_profile=args.profile)
    scene['backend']=args.backend
    for func,kw in [(p.quadtree,{}),(p.segment,{'recompute':True}),(p.extract_features,{}),(p.gcn_filter,{}),
        (p.classify,{}),(p.extract_centers,{}),(p.fill_from_centers,{})]:print(func.__name__,func(scene,**kw),flush=True)
    summary=p.export_region(scene,region,args.output)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
