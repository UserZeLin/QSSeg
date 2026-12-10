"""Independent native2048 tiles, deterministic first-owner mosaics, frozen models."""
from pathlib import Path
import copy,json,time
import numpy as np
import rasterio
from rasterio.windows import Window
from affine import Affine
from . import pipeline as p
from .segmentation import partition
from .execution import ordered_map,warmup

def tile_starts(size):
    if size<2048:raise ValueError('Both full-scene dimensions must be at least2048 pixels')
    return sorted(set(range(0,size-2048+1,2048))|{size-2048})

def predict(root,rgb_path,ae_path,model_region,output,backend='auto',workers=3,
            profile='proposed'):
    started=time.perf_counter();root=Path(root).resolve();rgb_path=Path(rgb_path).resolve();ae_path=Path(ae_path).resolve()
    output=Path(output).resolve()
    reserved={rgb_path,ae_path}
    for target in [output]:
        if target in reserved:raise ValueError('Output must not overwrite an input raster')
        if any(target.is_relative_to(root/folder) for folder in ['src','config','weights','data','scripts','docs']):
            raise ValueError('Write generated rasters outside repository inputs and sources')
    configs=p.configuration(root,profile)
    if model_region != 'ROI2':raise ValueError('This reproduction uses the ROI2 model')
    template='ROI2'
    if template not in configs:raise ValueError('The selected profile must define ROI2')
    base=copy.deepcopy(configs[template]);frame=base['source_window']
    with rasterio.open(rgb_path) as f:
        if f.count<3 or f.dtypes[0]!='uint8' or f.crs is None:raise ValueError('RGB must be a georeferenced uint8 raster with3 bands')
        if abs(f.transform.b)>1e-12 or abs(f.transform.d)>1e-12:raise ValueError('Reproject rotated RGB to a north-up grid')
        shape=f.shape;rgb_profile=f.profile.copy();bounds=f.bounds
    with rasterio.open(ae_path) as f:
        if f.count<64 or f.crs!=rgb_profile['crs']:raise ValueError('AE requires64 bands and the RGB CRS')
        gaps=dict(left=max(0.,f.bounds.left-bounds.left),right=max(0.,bounds.right-f.bounds.right),
            bottom=max(0.,f.bounds.bottom-bounds.bottom),top=max(0.,bounds.top-f.bounds.top))
        edge_tolerance=max(abs(f.transform.a),abs(f.transform.e))
        if max(gaps.values())>edge_tolerance:
            raise ValueError('AE must cover RGB apart from at most one native AE pixel at its outer edges')
    training_frame=base['training_frame']
    training_transform=Affine(*training_frame['transform'])*Affine.translation(-frame['col'],-frame['row'])
    training_crs=training_frame['crs']
    jobs=[(row,col) for row in tile_starts(shape[0]) for col in tile_starts(shape[1])]
    effective=warmup(backend);setup_seconds=time.perf_counter()-started
    def infer(job):
        row,col=job;cfg=copy.deepcopy(base);window=Window(col,row,2048,2048)
        with rasterio.open(rgb_path) as f:
            if not np.all(f.read_masks([1,2,3],window=window)>0):raise ValueError('RGB contains masked pixels; select a complete valid image extent')
            rgb=np.moveaxis(f.read([1,2,3],window=window),0,-1);local_profile=f.profile.copy()
            local_profile.update(height=2048,width=2048,transform=f.window_transform(window))
        if training_crs==rgb_profile['crs'].to_string():
            x,y=(~training_transform)*(local_profile['transform'].c,local_profile['transform'].f)
            x=int(round(x)) if abs(x-round(x))<1e-3 else float(x)
            y=int(round(y)) if abs(y-round(y))<1e-3 else float(y)
            source_frame=dict(row=y,col=x,parent_height=frame['parent_height'],parent_width=frame['parent_width'])
        else:source_frame=dict(row=row,col=col,parent_height=shape[0],parent_width=shape[1])
        cfg.update(alphaearth=str(ae_path),source_window=source_frame)
        scene=dict(root=root,name=f'{model_region}_r{row}_c{col}',config=cfg,
            folder=root/cfg.get('data_dir','data/test/region_1'),rgb=rgb,
            profile=local_profile,height=2048,width=2048,backend=effective)
        start=time.perf_counter();p.quadtree(scene);ids,diagnostics=partition(scene,log=lambda _:None)
        scene.update(objects=ids,original_ids=np.unique(ids),partition_exact=None,segmentation_diagnostics=diagnostics)
        for fn in [p.extract_features,p.gcn_filter,p.classify,p.extract_centers,p.fill_from_centers]:fn(scene)
        record=dict(row=row,col=col,nodes=int(ids.max())+1,initial_seeds=len(scene['clusters']),
            source_frame=source_frame,gate_kind=cfg.get('gate_kind','single_binary85'),
            gate_thresholds=scene.get('gate_thresholds',[cfg['threshold']]),semantic_core_kernel=2*cfg.get('core_radius_pixels',3)+1,worker_stage_seconds=time.perf_counter()-start,
            window_preparation_backend=scene['window_preparation_backend'])
        return scene['final'],ids,record
    compute_start=time.perf_counter();results=ordered_map(infer,jobs,workers);compute_wall=time.perf_counter()-compute_start
    final=np.full(shape,p.NODATA,np.uint16);owner=np.zeros(shape,bool)
    records=[]
    for (row,col),(local,ids,record) in zip(jobs,results):
        sl=np.s_[row:row+2048,col:col+2048];take=~owner[sl]
        final[sl][take]=local[take]
        owner[sl]=True;records.append(record)
    assert owner.all();output.parent.mkdir(parents=True,exist_ok=True)
    p.write_raster(output,final,rgb_profile,p.NODATA)
    def recorded_path(path):
        try:return path.relative_to(root).as_posix()
        except ValueError:return str(path)
    result=dict(status='COMPLETED',rgb=recorded_path(rgb_path),alphaearth=recorded_path(ae_path),model_region=model_region,
        output=recorded_path(output),profile=profile,backend=effective,workers=workers,shape=list(shape),tile_count=len(jobs),
        setup_seconds=setup_seconds,compute_wall_seconds=compute_wall,total_wall_seconds=time.perf_counter()-started,
        ownership='row-major first owner; same original2048 starts and overlaps',
        ae_edge_gaps_in_crs_units=gaps,ae_edge_tolerance_in_crs_units=edge_tolerance,
        graph_policy='one graph per tile',
        segmentation_parameters=base['segmentation'],
        threshold=None if base.get('gate_kind')=='two_stage_vhr' else base['threshold'],
        gate_score_reject_threshold=1.0 if base.get('gate_kind')=='two_stage_vhr' else None,
        gate_kind=base.get('gate_kind','single_binary85'),gate_thresholds=records[0]['gate_thresholds'],
        semantic_core_kernel=2*base.get('core_radius_pixels',3)+1,
        tiles=records)
    output.with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return result
