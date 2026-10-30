"""Quadtree-guided adaptive superpixels with connected assignment."""
import time
import numpy as np
from . import structural
from .dispersion import make_tree
from .connected import image_edges,refine_tree,connected_slic
from .region_merge import merge_regions
from .vendor import quadtree_vslic_optimized as source

class NaturalScores:
    def __init__(self,full,shape):
        self.support=np.ones(shape,bool)
        self.values={tuple(node['box']):dict(node) for node in full['nodes']}
        for node in self.values.values():
            node['GPV_MTD']=structural.priority(node,full['references'],'GPV_MTD')/np.sqrt(node['area'])

    def block(self,box):
        return {key:value for key,value in self.values[tuple(box)].items()
                if key not in ['id','box','depth','children','area']}

def build_tree(rgb,gsd,settings,descriptor_settings,backend='auto'):
    from .acceleration import resolve_backend,lazy_tree_scores
    backend=resolve_backend(backend);started=time.perf_counter()
    cfg=dict(descriptor_settings,min_leaf=settings['min_leaf'],max_depth=settings['max_depth'])
    if backend=='reference':
        full=structural.descriptors(rgb,np.ones(rgb.shape[:2],bool),cfg)
        scores=NaturalScores(full,rgb.shape[:2]);descriptor_references=full['references']
    else:scores,descriptor_references=lazy_tree_scores(rgb,cfg,backend)
    leaves,trace,references=make_tree(scores,'GPV_MTD','GLOBAL',cfg)
    blocks=[source.Block(n['x0'],n['y0'],n['x1'],n['y1'],max(n['x1']-n['x0'],n['y1']-n['y0'])) for n in leaves]
    lab=source.rgb_to_lab(rgb);edge,edge_threshold=image_edges(lab,gsd)
    blocks,refinement=refine_tree(blocks,lab,edge,gsd,settings['tree_policy'],source.Block)
    tree=np.full(rgb.shape[:2],-1,np.int32)
    for i,b in enumerate(blocks):tree[b.y0:b.y1,b.x0:b.x1]=i
    assert np.all(tree>=0)
    clusters=source.init_clusters(lab,blocks,source.compute_grad_mag(lab[...,0]),
        settings['scale_min'],settings['scale_max'],seed_avoid_r=settings['seed_avoid_radius'])
    from .cuda_windows import implementation
    return dict(tree_map=tree,tree_blocks=np.array([[b.x0,b.y0,b.x1,b.y1] for b in blocks]),
        initial_centers=np.array([[cluster.y,cluster.x] for cluster in clusters]),
        structural_leaves=leaves,split_trace=trace,descriptor_references=descriptor_references,
        natural_tree_references=references,tree_refinement=refinement,lab=lab,
        image_edges=edge,image_edge_threshold=edge_threshold,clusters=clusters,
        acceleration_backend=backend,window_preparation_backend=implementation() if backend=='cuda' else 'numpy_cpu',
        tree_seconds=time.perf_counter()-started)

def partition(scene,log=print):
    from .acceleration import compiled_cleanup,resolve_backend
    cfg=scene['config']['segmentation'];gsd=abs(float(scene['profile']['transform'].a))
    backend=scene.get('acceleration_backend',resolve_backend(scene.get('backend','auto')))
    raw,diagnostics=connected_slic(scene['lab'],scene['clusters'],cfg['compactness'],
        scene['image_edges'],cfg['edge_weight'],source,iterations=cfg['iterations'],log=log)
    started=time.perf_counter()
    labels=(source.enforce_connectivity(raw.copy(),scene['lab'],min_comp_size=cfg['min_component_size'])
            if backend=='reference' else compiled_cleanup(raw,scene['lab'],cfg['min_component_size']))
    cleanup_seconds=time.perf_counter()-started
    _,inverse=np.unique(labels,return_inverse=True)
    ids=structural.refine(inverse.reshape(raw.shape).astype(np.int32),scene['rgb'],cfg['postprocess'],accelerated=backend!='reference')
    policy=cfg.get('merge_policy')
    merge_record=dict(merges=0)
    if policy is not None:
        ids,merge_record=merge_regions(ids,scene['lab'],scene['image_edges'],gsd,policy)
    return ids,dict(**diagnostics,merge=merge_record,profile=scene['config']['profile'],
        backend=backend,cleanup_seconds=cleanup_seconds)
