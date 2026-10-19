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
from .vendor import quadtree_vslic_optimized as qgslic

NODATA=65535


def configuration(root):
    root=Path(root)
    return json.loads((root/'config/scenes.json').read_text(encoding='utf-8')),json.loads((root/'config/regions.json').read_text(encoding='utf-8'))


def load_scene(root,name,config):
    folder=Path(root)/config['data_dir']
    with rasterio.open(folder/config['rgb']) as f:rgb=np.moveaxis(f.read([1,2,3]),0,-1);profile=f.profile.copy()
    return dict(root=Path(root),name=name,config=config,folder=folder,rgb=rgb,profile=profile,
                height=rgb.shape[0],width=rgb.shape[1])


def input_figure(root,figure_path,model_region='auto',alphaearth_path=None):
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
    configs,_=configuration(root);matched=None
    for name,candidate in configs.items():
        with rasterio.open(root/candidate['data_dir']/candidate['rgb']) as f:
            same_grid=profile['crs'] is None or (profile['crs']==f.crs and profile['transform'].almost_equals(f.transform))
            if same_grid and np.array_equal(np.moveaxis(f.read([1,2,3]),0,-1),rgb):
                matched=name;break
    if model_region not in ['auto','ROI2','USA']:raise ValueError('MODEL_REGION must be auto, ROI2 or USA.')
    if matched:
        cfg=copy.deepcopy(configs[matched]);family='ROI2' if cfg['others_code']==9 else 'USA'
        if model_region not in ['auto',family]:raise ValueError('Chosen model family conflicts with the recognized example.')
        scene=load_scene(root,matched,cfg)
        scene['rgb']=rgb
        if profile['crs'] is not None:scene['profile']=profile
    else:
        if model_region=='auto':raise ValueError('For a new image, set MODEL_REGION to ROI2 or USA and supply ALPHAEARTH_PATH.')
        if profile['crs'] is None:raise ValueError('A new image must be a georeferenced GeoTIFF. PNG can only reuse a recognized bundled image.')
        if alphaearth_path is None:raise ValueError('A new image requires its corresponding ALPHAEARTH_PATH (64 bands).')
        cfg=copy.deepcopy(configs['ROI2' if model_region=='ROI2' else 'USA_A'])
        cfg.update(rgb=str(path),split=None,frozen_objects=None,
            segmentation_reference_kind='new_input_no_reference',split_role='new_image_inference',
            source_window=dict(row=0,col=0,parent_height=2048,parent_width=2048),
            coordinate_features='new-image normalized coordinates; transferred weights')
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
    """RGB-only GPV+MTD budget tree, rooted at this native 2048 square."""
    from . import structural
    cfg=scene['config']['segmentation']
    descriptor_config=json.loads((scene['root']/'config/structural.json').read_text(encoding='utf-8'))
    assert scene['rgb'].shape==(2048,2048,3) and scene['rgb'].dtype==np.uint8
    data=structural.descriptors(scene['rgb'],np.ones((2048,2048),bool),descriptor_config)
    leaves,trace=structural.budget_tree(data,cfg['kind'],cfg['budget'])
    tree=np.full((2048,2048),-1,np.int32);blocks=[]
    for index,node in enumerate(leaves):
        x0,y0,x1,y1=node['box'];tree[y0:y1,x0:x1]=index
        blocks.append(qgslic.Block(x0,y0,x1,y1,max(x1-x0,y1-y0)))
    lab=qgslic.rgb_to_lab(scene['rgb'])
    clusters=qgslic.init_clusters(lab,blocks,qgslic.compute_grad_mag(lab[...,0]),
        cfg['scale_min'],cfg['scale_max'],seed_avoid_r=cfg['seed_avoid_radius'])
    assert np.all(tree>=0) and len(leaves)==cfg['budget']
    scene.update(tree_blocks=np.array([n['box'] for n in leaves]),
        initial_centers=np.array([[c.y,c.x] for c in clusters]),tree_map=tree,
        structural_leaves=leaves,split_trace=trace,descriptor_references=data['references'],
        lab=lab,clusters=clusters)
    return dict(scene=scene['name'],method='GPV_MTD_K481_ISLAND64',working_shape=[2048,2048],
        leaves=len(leaves),initial_centers=len(clusters),root=[0,0,2048,2048],
        descriptor_references=data['references'])


def segment(scene,recompute=False):
    """Structural vSLIC + ISLAND64 on this crop, without neighboring pixels."""
    from . import structural
    cfg=scene['config']['segmentation']
    frozen_name=scene['config'].get('frozen_objects')
    frozen_path=scene['folder']/frozen_name if frozen_name else None
    frozen=None
    if frozen_path is not None and frozen_path.exists():
        with rasterio.open(frozen_path) as f:frozen=f.read(1)
    if recompute:
        labels,_,diagnostics=qgslic.slic_variable_scale_optimized(scene['lab'],scene['clusters'],
            m=cfg['compactness'],max_iters=cfg['iterations'],min_iters=2,label_change_tolerance=0.)
        labels=qgslic.enforce_connectivity(labels,scene['lab'],min_comp_size=cfg['min_component_size'])
        _,inverse=np.unique(labels,return_inverse=True);labels=inverse.reshape((2048,2048)).astype(np.int32)
        labels=structural.refine(labels,scene['rgb'],cfg['postprocess'])
    else:
        if frozen is None:raise FileNotFoundError('No structural reference partition; run with --resegment first.')
        labels=frozen;diagnostics={'mode':'saved structural partition, computed independently on this 2048 crop'}
    unique,inverse=np.unique(labels,return_inverse=True);ids=inverse.reshape(labels.shape).astype(np.int32)
    exact=None if frozen is None else bool(np.array_equal(ids,frozen))
    if scene['config']['segmentation_reference_kind']=='user_specified_existing_result':
        assert exact is True,'Structural partition differs from the user-specified reference result.'
        with rasterio.open(scene['folder']/'quadtree_labels.tif') as f:
            assert np.array_equal(scene['tree_map'],f.read(1)),'Budget tree differs from specified reference.'
    scene.update(objects=ids,original_ids=unique,partition_exact=exact,segmentation_diagnostics=diagnostics)
    cache=scene['root']/'cache'/scene['name'];cache.mkdir(parents=True,exist_ok=True)
    write_raster(cache/'objects_structural.tif',ids,scene['profile'],None)
    write_raster(cache/'quadtree_structural.tif',scene['tree_map'],scene['profile'],None)
    with (cache/'initial_seeds.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f);writer.writerow(['seed','x','y','scale'])
        writer.writerows((i,c.x,c.y,c.S) for i,c in enumerate(scene['clusters']))
    (cache/'split_order.json').write_text(json.dumps(scene['split_trace'],indent=2),encoding='utf-8')
    return dict(scene=scene['name'],nodes=len(unique),partition_exact=exact,
        reference_kind=scene['config']['segmentation_reference_kind'],recomputed=recompute,
        method='QGSLIC_STRUCTURAL',postprocess=cfg['postprocess'],processing_shape=[2048,2048])


def extract_features(scene):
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
    if scene['config'].get('split'):
        with rasterio.open(scene['folder']/scene['config']['split']) as f:split_map=f.read(1)
    else:split_map=np.zeros(ids.shape,np.uint8)
    yy=np.clip(np.rint(cy).astype(int),0,scene['height']-1);xx=np.clip(np.rint(cx).astype(int),0,scene['width']-1)
    split=split_map[yy,xx]
    safe=split[edge[0]]==split[edge[1]]
    scene.update(area=area,centroid_y=cy,centroid_x=cx,core=core,features=fusion,full_vhr=full,ae=ae,
        edge=edge,safe_edge=edge[:,safe],split=split,split_map=split_map,feature_names=names+ae_names,
        feature_stats={**core_stats,**ae_stats})
    return dict(scene=scene['name'],shape=list(fusion.shape),directed_edges=edge.shape[1],
        safe_edges=int(safe.sum()),removed_cross_split_edges=int((~safe).sum()),
        exact_training_features=False,model_use='unchanged weights transferred to new structural objects',**scene['feature_stats'])


def gcn_filter(scene,device='cpu'):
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
            p_others=float(scene['probabilities'][node]),core_center=bool(scene['center_uses_core'][node]),
            center_inside_window=bool(region['row']<=row<region['row']+2048 and region['col']<=col<region['col']+2048)))
    with (out/'centers.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    fc=dict(type='FeatureCollection',name=region['name'],crs=dict(type='name',properties=dict(name=str(profile['crs']))),
        features=[dict(type='Feature',geometry=dict(type='Point',coordinates=[p['x'],p['y']]),properties=p) for p in points])
    (out/'centers.geojson').write_text(json.dumps(fc,ensure_ascii=False),encoding='utf-8')
    fractions={label:float(np.mean(scene['split'][ids]==value)) for value,label in [(0,'train'),(1,'validation'),(2,'test')]}
    if scene['config'].get('split_role')=='new_image_inference':fractions={'inference':1.0}
    summary=dict(region=region['name'],scene=scene['name'],shape=list(final.shape),window=dict(row=region['row'],col=region['col']),
        visible_objects=len(visible),retained_objects=int(scene['keep'][visible].sum()),
        output_coverage=float(np.mean(final!=NODATA)),split_pixel_fractions=fractions,
        threshold=scene['config']['threshold'],classes=scene['config']['semantic_classes'],
        segmentation_method='GPV_MTD_K481_ISLAND64',processing_extent='independent native 2048x2048 crop',
        source_window=scene['config']['source_window'],matches_structural_reference=scene['partition_exact'],
        inference='Transferred existing 85D GCN/MLP weights; new features and graph; no old accuracy reuse',
        interpretation=('New-image transferred inference; no accuracy reported.' if scene['config'].get('split_role')=='new_image_inference'
                        else 'Previously selected display crop; includes training/validation; not independent test accuracy.'))
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    return summary
