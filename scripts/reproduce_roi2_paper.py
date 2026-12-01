"""Recompute the original ROI2 paper prediction and evaluate its fixed test set.

Uses only bundled inputs and frozen weights. Segmentation and inference always
run afresh; saved reference predictions are read only after inference, for checks.
"""
from pathlib import Path
import argparse,hashlib,importlib.util,json,sys,time
import numpy as np
import rasterio
from rasterio.windows import Window
import torch,cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from qgslic_demo.fullscene import predict
from qgslic_demo.pipeline import write_raster


def load(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def emit(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def reproduce(output_root,backend='cpu',workers=1,profile='proposed'):
    started=time.perf_counter();parent=ROOT/'data/ROI2_paper';test=parent/'evaluation'
    dataset=load(parent/'dataset.json')
    proposed_reference=load(parent/'proposed_reference.json') if profile=='proposed' else None
    output_root=output_root.resolve()
    for protected in ['data','weights','src','config','scripts','notebooks','docs','assets']:
        base=ROOT/protected
        if output_root==base or base in output_root.parents:
            raise ValueError('Write generated results outside repository input/source directories')
    output_root.mkdir(parents=True,exist_ok=True)
    for name,entry in dataset['files'].items():
        if sha(parent/name)!=entry['sha256']:raise ValueError(f'Input checksum mismatch: {name}')
    for name,digest in dataset['runtime_identity_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError(f'Paper model/config differs: {name}')
    # No semantic GT, scoring masks or saved class predictions have been read here.
    print('Recomputing RGB segmentation, core features, GCN and MLP on six native2048 tiles.',flush=True)
    output=output_root/'parent_prediction.tif'
    inference=predict(ROOT,parent/'rgb.tif',parent/'alphaearth64.tif','ROI2',output,
        parent/'spatial_split.tif',backend,workers,profile,output_root/'parent_superpixels.tif')
    if inference['tile_count']!=6:raise ValueError('Unexpected original tile count')
    regions=load(test/'dataset.json')['regions'];pixel_checks={}
    for region in regions:
        name=region['name'];w=region['parent_window'];window=Window(w['col'],w['row'],w['width'],w['height'])
        with rasterio.open(output) as f:
            prediction=f.read(1,window=window);crop_profile=f.profile.copy()
            crop_profile.update(height=w['height'],width=w['width'],transform=f.window_transform(window))
        dest=output_root/name;dest.mkdir(parents=True,exist_ok=True)
        write_raster(dest/'prediction.tif',prediction,crop_profile,65535)
        # Reference data are used for verification only, after the new prediction exists.
        with rasterio.open(test/name/'prediction.tif') as f:reference=f.read(1)
        pixel_checks[name]=dict(all_crop_pixels=int(prediction.size),
            changed_from_saved_reference=int(np.count_nonzero(prediction!=reference)))
    spec=importlib.util.spec_from_file_location('roi2_test_evaluator',test/'evaluate.py')
    evaluator=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluator)
    metrics=evaluator.evaluate(output_root)
    expected=proposed_reference['expected'] if proposed_reference else load(test/'reference_metrics.json')['pooled']
    metrics['reference_confusion_exact']=metrics['pooled']['confusion_matrix']==expected['confusion_matrix']
    metrics['prediction_origin']='Fresh RGB/AE64/fold inference; no cached segmentation,features or class predictions used'
    emit(output_root/'metrics.json',metrics)
    with rasterio.open(output) as f:full=f.read(1)
    full_sha=hashlib.sha256(np.ascontiguousarray(full).tobytes()).hexdigest()
    checks=dict(reference_confusion_exact=metrics['reference_confusion_exact'],
        full_prediction_array_sha256=full_sha,
        full_prediction_exact_reference=full_sha==(proposed_reference['full_prediction_array_sha256'] if proposed_reference else dataset['expected_full_prediction_array_sha256']),
        test_extracts=pixel_checks,
        metrics_order=['OA_percent','AA_percent','Kappa','mIoU_percent','Macro_F1'],
        rounded_paper_row=[f"{metrics['pooled']['OA_percent']:.2f}",f"{metrics['pooled']['AA_percent']:.2f}",
            f"{metrics['pooled']['Kappa']:.4f}",f"{metrics['pooled']['mIoU_percent']:.2f}",f"{metrics['pooled']['Macro_F1']:.4f}"],
        profile=profile,reference_extracts='legacy core7 (differences expected)' if proposed_reference else 'legacy core7',backend=inference['backend'],workers=workers,python=sys.version.split()[0],
        numpy=np.__version__,torch=str(torch.__version__),rasterio=rasterio.__version__,
        training=False,new_inference=True,total_wall_seconds=time.perf_counter()-started)
    passed=checks['reference_confusion_exact'] and checks['full_prediction_exact_reference'] and (proposed_reference is not None or all(
        x['changed_from_saved_reference']==0 for x in pixel_checks.values()))
    checks['status']='PASS' if passed else 'REFERENCE_MISMATCH'
    emit(output_root/'reproduction_check.json',checks)
    print(json.dumps(checks,ensure_ascii=False,indent=2),flush=True)
    if not passed:
        raise RuntimeError('New prediction differs from the reference. Inspect generated metrics and backend; no saved result has been substituted.')
    print('OA | AA | Kappa | mIoU | Macro-F1',flush=True)
    print(' | '.join(checks['rounded_paper_row']),flush=True)
    return checks


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-root',type=Path,default=None)
    ap.add_argument('--backend',choices=['cpu','cuda'],default='cpu',help='CPU is the reference backend for the reported row')
    ap.add_argument('--workers',type=int,choices=range(1,7),default=1)
    ap.add_argument('--profile',choices=['proposed','coarsened'],default='proposed')
    args=ap.parse_args();torch.set_num_threads(4);cv2.setNumThreads(1)
    reproduce(args.output_root or ROOT/'outputs'/('proposed_roi2' if args.profile=='proposed' else 'paper_roi2'),args.backend,args.workers,args.profile)

if __name__=='__main__':main()
