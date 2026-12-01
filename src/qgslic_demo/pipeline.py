"""Independent native-2048 structural QGSLIC, then transferred GCN/MLP inference.

RGB descriptors, segmentation, feature aggregation and graph construction are
all restricted to each crop. Existing weights and their scalers stay unchanged.
Reference semantic labels are never read by inference.
"""
from pathlib import Path
import copy
import csv
import json

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy import ndimage as ndi
import torch

from . import features
from .models import ObjectMLP,QuadtreeGCN,normalized_adjacency

NODATA=65535


def configuration(root,profile='coarsened'):
    root=Path(root)
    scenes=json.loads((root/'config/scenes.json').read_text(encoding='utf-8'))
    profile=profile or 'coarsened'
    profiles=json.loads((root/'config/profiles.json').read_text(encoding='utf-8'))
    if profile not in profiles:raise ValueError('Available profiles: '+', '.join(sorted(profiles)))
    scenes={name:cfg for name,cfg in scenes.items() if name in profiles[profile]}
    for name,cfg in scenes.items():cfg.update(copy.deepcopy(profiles[profile][name]))
    return scenes,json.loads((root/'config/regions.json').read_text(encoding='utf-8'))


def load_scene(root,name,config):
    folder=Path(root)/config['data_dir']
    with rasterio.open(folder/config['rgb']) as f:rgb=np.moveaxis(f.read([1,2,3]),0,-1);profile=f.profile.copy()
    return dict(root=Path(root),name=name,config=config,folder=folder,rgb=rgb,profile=profile,
                height=rgb.shape[0],width=rgb.shape[1])


def input_figure(root,figure_path,model_region='auto',alphaearth_path=None,segmentation_profile=None):
    """Resolve one input path, recognizing bundled examples by pixels and grid.

    An exact PNG copy of a bundled RGB can inherit its known georeferencing.
    A new image requires a georeferenced RGB GeoTIFF, an explicit model family
    and a covering AE64 raster; no unrelated split or reference is reused.
    """
    root=Path(root).resolve();path=Path(figure_path).expanduser()
    if not path.is_absolute():path=root/path
    path=path.resolve()
    if not path.is_file():raise FileNotFoundError(f'RGB input not found: {path}')
    with rasterio.open(path) as f:
        if f.count<3 or f.shape!=(2048,2048) or f.dtypes[0]!='uint8':
            raise ValueError('Input must have three uint8 RGB bands and size 2048x2048.')
        rgb=np.moveaxis(f.read([1,2,3]),0,-1);profile=f.profile.copy()
        if not np.all(f.read_masks([1,2,3])>0):raise ValueError('Input RGB contains invalid pixels.')
    configs,_=configuration(root,segmentation_profile);matched=None
    for name,candidate in configs.items():
        with rasterio.open(root/candidate['data_dir']/candidate['rgb']) as f:
            same_grid=profile['crs'] is None or (profile['crs']==f.crs and profile['transform'].almost_equals(f.transform))
            if same_grid and np.array_equal(np.moveaxis(f.read([1,2,3]),0,-1),rgb):
                matched=name;break
    if segmentation_profile=='proposed' and model_region in ['ROI1','ROI3']:raise ValueError('Proposed is validated only for ROI2')
    if model_region not in ['auto','ROI1','ROI2','ROI3']:raise ValueError('MODEL_REGION must be auto, ROI1, ROI2 or ROI3.')
    if matched:
        cfg=copy.deepcopy(configs[matched]);families=['auto','ROI2'] if cfg['others_code']==9 else ['auto','ROI1','ROI3']
        if model_region not in families:raise ValueError('Chosen model family conflicts with the recognized example.')
        scene=load_scene(root,matched,cfg)
        scene['rgb']=rgb
        if profile['crs'] is not None:scene['profile']=profile
    else:
        if model_region=='auto':raise ValueError('For a new image, set MODEL_REGION to ROI1, ROI2 or ROI3 and supply ALPHAEARTH_PATH.')
        if profile['crs'] is None:raise ValueError('A new image must be a georeferenced GeoTIFF. PNG can only reuse a recognized bundled image.')
        if alphaearth_path is None:raise ValueError('A new image requires its corresponding ALPHAEARTH_PATH (64 bands).')
        template_name=model_region
        cfg=copy.deepcopy(configs[template_name])
        # Keep the exact coordinate semantics learned by the existing weights.
        # For a different CRS, retain the old repository's explicit local-frame fallback.
        template=load_scene(root,template_name,configs[template_name])
        old=template['config']['source_window'];frame=dict(row=0,col=0,parent_height=2048,parent_width=2048)
        coordinate_description='new-image normalized coordinates; different-CRS transfer, unvalidated'
        if profile['crs']==template['profile']['crs']:
            base=template['profile']['transform']
            from affine import Affine
            parent=base*Affine.translation(-old['col'],-old['row'])
            col,row=(~parent)*(profile['transform'].c,profile['transform'].f)
            frame=dict(row=float(row),col=float(col),parent_height=old['parent_height'],parent_width=old['parent_width'])
            coordinate_description='original training-parent normalized coordinates; may be outside0..1'
        cfg.update(rgb=str(path),split=None,
            source_window=frame,coordinate_features=coordinate_description)
        scene=dict(root=root,name=path.stem,config=cfg,folder=root/cfg['data_dir'],
                   rgb=rgb,profile=profile,height=2048,width=2048)
    cfg=scene['config']
    if alphaearth_path is not None:
        ae=Path(alphaearth_path).expanduser()
        cfg['alphaearth']=str((root/ae).resolve() if not ae.is_absolute() else ae.resolve())
    with rasterio.open(scene['folder']/cfg['alphaearth']) as f:
        if f.count<64 or f.crs!=scene['profile']['crs']:
            raise ValueError('AE needs 64 bands and the same CRS as RGB.')
        left,bottom,right,top=rasterio.transform.array_bounds(2048,2048,scene['profile']['transform'])
        if f.bounds.left>left or f.bounds.right<right or f.bounds.bottom>bottom or f.bounds.top<top:
            raise ValueError('AE raster must cover the entire RGB image.')
    scene['input_path']=path
    region=dict(name=scene['name'],scene=scene['name'],row=0,col=0,height=2048,width=2048)
    return scene,region


def quadtree(scene):
    """Build the RGB-guided adaptive tree and initial seeds."""
    from .segmentation import build_tree
    cfg=scene['config']['segmentation']
    descriptor_config=json.loads((scene['root']/'config/structural.json').read_text(encoding='utf-8'))
    assert scene['rgb'].shape==(2048,2048,3) and scene['rgb'].dtype==np.uint8
    gsd=abs(float(scene['profile']['transform'].a))
    scene.update(build_tree(scene['rgb'],gsd,cfg,descriptor_config,backend=scene.get('backend','auto')))
    return dict(scene=scene['name'],method=cfg['method'],working_shape=[2048,2048],
        leaves=len(scene['clusters']),initial_centers=len(scene['clusters']),no_K_budget=True,
        descriptor_references=scene['descriptor_references'],backend=scene['acceleration_backend'],
        window_preparation_backend=scene['window_preparation_backend'])


def segment(scene,recompute=True):
    """Compute the current RGB partition; keep recompute for notebook compatibility."""
    from .segmentation import partition
    labels,diagnostics=partition(scene)
    unique,inverse=np.unique(labels,return_inverse=True)
    ids=inverse.reshape(labels.shape).astype(np.int32)
    scene.update(objects=ids,original_ids=unique,partition_exact=None,
                 segmentation_diagnostics=diagnostics)
    return dict(scene=scene['name'],nodes=len(unique),recomputed=True,
                method=scene['config']['segmentation']['method'],processing_shape=list(ids.shape))


def extract_features(scene):
    if scene['config'].get('gate_kind')=='two_stage_vhr':
        from . import proposed
        return proposed.extract_features(scene)
    ids=scene['objects'];n=int(ids.max())+1
    area=np.bincount(ids.ravel(),minlength=n)
    cy,cx=features.compute_centroids(ids,area)
    geometry,names=features.compute_geometry(ids,area,cy,cx)
    # The old checkpoint learned parent-frame coordinates. Preserve that input
    # convention while all pixel statistics, object geometry and graph are local.
    frame=scene['config']['source_window']
    geometry[:,-2]=(cx+frame['col'])/frame['parent_width']
    geometry[:,-1]=(cy+frame['row'])/frame['parent_height']
    low=ndi.minimum_filter(ids,size=7,mode='constant',cval=-1)
    high=ndi.maximum_filter(ids,size=7,mode='constant',cval=n)
    core=(low==ids)&(high==ids);del low,high
    full,core_vhr,names,core_stats=features.compute_uav_features(scene['rgb'],ids,core,geometry,names)
    ae,core_ae,ae_names,ae_stats=features.aggregate_alphaearth(scene['folder']/scene['config']['alphaearth'],ids,core,
        scene['profile']['transform'],scene['profile']['crs'],cy,cx)
    fusion=np.column_stack([core_vhr,core_ae]).astype(np.float32)
    edge=features.build_edges(ids,8)
    if 'split_map_override' in scene:
        split_map=np.asarray(scene['split_map_override'])
        if split_map.shape!=ids.shape or not np.isin(split_map,[0,1,2,255]).all():
            raise ValueError('Spatial split must match the crop and contain0/1/2 or invalid255')
    elif scene['config'].get('split'):
        with rasterio.open(scene['folder']/scene['config']['split']) as f:split_map=f.read(1)
    else:split_map=np.zeros(ids.shape,np.uint8)
    yy=np.clip(np.rint(cy).astype(int),0,scene['height']-1);xx=np.clip(np.rint(cx).astype(int),0,scene['width']-1)
    centroid_split=split_map[yy,xx]
    fold_counts=np.stack([np.bincount(ids[split_map==k],minlength=n) for k in range(3)],1)
    split=fold_counts.argmax(1).astype(np.int8)
    split[fold_counts.max(1)!=area]=-1
    safe=(split[edge[0]]>=0)&(split[edge[0]]==split[edge[1]])
    scene.update(area=area,centroid_y=cy,centroid_x=cx,core=core,features=fusion,full_vhr=full,ae=ae,
        edge=edge,safe_edge=edge[:,safe],split=split,centroid_split=centroid_split,split_map=split_map,feature_names=names+ae_names,
        feature_stats={**core_stats,**ae_stats})
    return dict(scene=scene['name'],shape=list(fusion.shape),directed_edges=edge.shape[1],
        safe_edges=int(safe.sum()),removed_cross_split_edges=int((~safe).sum()),
        graph_policy='same-partition edges; mixed-partition nodes self-only',**scene['feature_stats'])


def gcn_filter(scene,device='cpu'):
    if scene['config'].get('gate_kind')=='two_stage_vhr':
        from . import proposed
        return proposed.filter_nodes(scene,device)
    ck=torch.load(scene['root']/scene['config']['gcn'],map_location='cpu',weights_only=True)
    model=QuadtreeGCN(ck['in_dim'],ck['hidden'],ck['dropout']).to(device)
    model.load_state_dict(ck['state_dict']);model.eval()
    x=scene['features'].copy();x-=ck['scaler_mean'].numpy();x/=ck['scaler_scale'].numpy()
    adj=normalized_adjacency(scene['safe_edge'],len(x),device)
    with torch.inference_mode():p=model(torch.tensor(x,device=device),adj).softmax(1)[:,1].cpu().numpy()
    keep=p<scene['config']['threshold']
    scene.update(probabilities=p,keep=keep)
    return dict(scene=scene['name'],threshold=scene['config']['threshold'],retained_nodes=int(keep.sum()),
        removed_nodes=int((~keep).sum()),retained_pixel_fraction=float(np.sum(scene['area'][keep])/np.sum(scene['area'])))


def classify(scene):
    if scene['config'].get('gate_kind')=='two_stage_vhr':
        from . import proposed
        return proposed.classify(scene)
    """The 85D model classifies objects; this is NOT a 64D AE pixel classifier."""
    ck=torch.load(scene['root']/scene['config']['mlp'],map_location='cpu',weights_only=True)
    model=ObjectMLP(ck['in_dim'],ck['num_classes'],ck['hidden1'],ck['hidden2'],ck['dropout'])
    model.load_state_dict(ck['state_dict']);model.eval()
    selected=np.flatnonzero(scene['keep']);x=scene['features'][selected].copy()
    x-=ck['scaler_mean'].numpy();x/=ck['scaler_scale'].numpy()
    prediction=np.full(len(scene['keep']),NODATA,dtype=np.uint16)
    if len(selected):
        with torch.inference_mode():prediction[selected]=np.array(ck['classes'])[model(torch.tensor(x)).argmax(1).numpy()]
    assert not np.any(prediction==scene['config']['others_code'])
    scene['node_prediction']=prediction
    return dict(scene=scene['name'],input_dimensions=ck['in_dim'],output_classes=ck['classes'],
        classifier_nodes=len(selected),removed_objects_never_enter_mlp=True)


def extract_centers(scene):
    """Choose a real pixel inside each object's core, nearest to its centroid."""
    ids=scene['objects'];n=len(scene['area']);width=scene['width']
    has_core=np.bincount(ids[scene['core']],minlength=n)>0
    minimum=np.full(n,np.inf);positions=np.full(n,np.iinfo(np.int64).max,dtype=np.int64)
    cols=np.arange(width)[None,:]
    for select_positions in [False,True]:
        for y0 in range(0,scene['height'],256):
            block=ids[y0:y0+256];rows=np.arange(y0,y0+block.shape[0])[:,None]
            eligible=scene['core'][y0:y0+block.shape[0]]|~has_core[block]
            distance=(rows-scene['centroid_y'][block])**2+(cols-scene['centroid_x'][block])**2
            if select_positions:
                selected=eligible&(distance==minimum[block])
                flat=np.broadcast_to(rows*width+cols,block.shape)[selected]
                np.minimum.at(positions,block[selected],flat)
            else:np.minimum.at(minimum,block[eligible],distance[eligible])
    cy,cx=np.divmod(positions,width)
    assert np.array_equal(ids[cy,cx],np.arange(n))
    assert np.all(scene['core'][cy[has_core],cx[has_core]])
    scene.update(center_y=cy,center_x=cx,center_uses_core=has_core)
    return dict(scene=scene['name'],centers=n,core_centers=int(has_core.sum()),fallback_centers=int((~has_core).sum()))


def fill_from_centers(scene):
    # Bind each center's predicted class to its original object ID. This is
    # NOT nearest-center/Voronoi filling, which would change the boundaries.
    ids=scene['objects'];node_id=ids[scene['center_y'],scene['center_x']]
    lookup=np.full(len(scene['area']),NODATA,dtype=np.uint16)
    lookup[node_id]=scene['node_prediction']
    result=lookup[ids]
    assert np.all(result[~scene['keep'][ids]]==NODATA)
    scene['final']=result
    return dict(scene=scene['name'],filled_pixels=result.size,nodata=int(np.sum(result==NODATA)),
        center_to_object_lookup_exact=True)


def crop(scene,region,array):
    return array[region['row']:region['row']+region['height'],region['col']:region['col']+region['width']]


def write_raster(path,array,profile,nodata):
    profile=profile.copy();profile.update(count=1,dtype=str(array.dtype),nodata=nodata,compress='deflate',
        predictor=3 if array.dtype.kind=='f' else 2,tiled=True,blockxsize=256,blockysize=256)
    with rasterio.open(path,'w',**profile) as f:f.write(array,1)


def export_region(scene,region,output_root):
    out=Path(output_root)/region['name'];out.mkdir(parents=True,exist_ok=True)
    window=Window(region['col'],region['row'],region['width'],region['height'])
    profile=scene['profile'].copy();profile.update(height=region['height'],width=region['width'],
        transform=rasterio.windows.transform(window,profile['transform']))
    ids=crop(scene,region,scene['objects']);final=crop(scene,region,scene['final'])
    write_raster(out/'final_classes.tif',final,profile,NODATA)
    write_raster(out/'superpixel_ids.tif',ids.astype(np.int32),profile,None)
    if 'stage_probabilities' in scene:
        for number,prob in enumerate(scene['stage_probabilities'],1):
            write_raster(out/f'others_probability_stage{number}.tif',prob[ids].astype(np.float32),profile,-9999.)
        write_raster(out/'gate_score.tif',scene['gate_score'][ids].astype(np.float32),profile,-9999.)
    else:
        write_raster(out/'others_probability.tif',scene['probabilities'][ids].astype(np.float32),profile,-9999.)
    write_raster(out/'retained_mask.tif',scene['keep'][ids].astype(np.uint8),profile,255)
    from PIL import Image
    from .visualize import color_classes
    Image.fromarray(crop(scene,region,scene['rgb'])).save(out/'input_rgb_2048.png')
    Image.fromarray(color_classes(scene,final)).save(out/'final_classes_2048.png')
    sparse=np.full((2048,2048),NODATA,dtype=np.uint16)
    yy=scene['center_y']-region['row'];xx=scene['center_x']-region['col']
    inside=scene['keep']&(yy>=0)&(yy<2048)&(xx>=0)&(xx<2048)
    sparse[yy[inside],xx[inside]]=scene['node_prediction'][inside]
    write_raster(out/'center_classes.tif',sparse,profile,NODATA)
    visible=np.unique(ids);points=[]
    for node in visible:
        row=int(scene['center_y'][node]);col=int(scene['center_x'][node])
        x,y=rasterio.transform.xy(scene['profile']['transform'],row,col)
        points.append(dict(object_id=int(node),row=row,col=col,window_row=row-region['row'],window_col=col-region['col'],
            source_row=row+scene['config']['source_window']['row'],source_col=col+scene['config']['source_window']['col'],
            x=float(x),y=float(y),retained=bool(scene['keep'][node]),class_code=int(scene['node_prediction'][node]),
            p_others=float(scene['probabilities'][node]) if 'gate_score' not in scene else None,
            gate_score=float(scene['gate_score'][node]) if 'gate_score' in scene else None,core_center=bool(scene['center_uses_core'][node]),
            center_inside_window=bool(region['row']<=row<region['row']+2048 and region['col']<=col<region['col']+2048)))
    with (out/'centers.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    fc=dict(type='FeatureCollection',name=region['name'],crs=dict(type='name',properties=dict(name=str(profile['crs']))),
        features=[dict(type='Feature',geometry=dict(type='Point',coordinates=[p['x'],p['y']]),properties=p) for p in points])
    (out/'centers.geojson').write_text(json.dumps(fc,ensure_ascii=False),encoding='utf-8')
    summary=dict(region=region['name'],scene=scene['name'],shape=list(final.shape),
        window=dict(row=region['row'],col=region['col']),visible_objects=len(visible),
        retained_objects=int(scene['keep'][visible].sum()),
        threshold=None if scene['config'].get('gate_kind')=='two_stage_vhr' else scene['config']['threshold'],
        gate_score_reject_threshold=1.0 if scene['config'].get('gate_kind')=='two_stage_vhr' else None,
        classes=scene['config']['semantic_classes'],initial_seeds=len(scene['initial_centers']),
        segmentation_parameters=scene['config']['segmentation'],
        source_window=scene['config']['source_window'],
        gate_kind=scene['config'].get('gate_kind','single_binary85'),
        gate_thresholds=scene.get('gate_thresholds'),semantic_core_kernel=2*scene['config'].get('core_radius_pixels',3)+1)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary
