"""Current ROI2 VHR-only two-stage gate and core5 semantic sampling.

No reference predictions, class labels, test masks or workspace result paths
are used by these runtime functions.
"""
import numpy as np
import rasterio
import torch
from scipy import ndimage as ndi
from . import features as f
from .models import QuadtreeGCN


def interior(ids, width):
    if width < 1 or width % 2 != 1:
        raise ValueError('Core width must be a positive odd native-pixel count')
    n = int(ids.max()) + 1
    return ((ndi.minimum_filter(ids, size=width, mode='constant', cval=-1) == ids)
            & (ndi.maximum_filter(ids, size=width, mode='constant', cval=n) == ids))


def extract_features(scene):
    ids = scene['objects']
    n = int(ids.max()) + 1
    area = np.bincount(ids.ravel(), minlength=n)
    if (area == 0).any():
        raise ValueError('Consecutive nonempty superpixel IDs are required')
    cy, cx = f.compute_centroids(ids, area)
    geometry, names = f.compute_geometry(ids, area, cy, cx)
    frame = scene['config']['source_window']
    geometry[:, -2] = (cx + frame['col']) / frame['parent_width']
    geometry[:, -1] = (cy + frame['row']) / frame['parent_height']
    # Gate features retain their trained core7 convention. The independent
    # semantic sampling kernel is core5, not a change in superpixel boundaries.
    full, gate_core, names, _ = f.compute_uav_features(
        scene['rgb'], ids, interior(ids, 7), geometry, names)
    core = interior(ids, 5)
    _, semantic_vhr, _, stats = f.compute_uav_features(scene['rgb'], ids, core, geometry, names)
    gate_inputs = [gate_core, np.column_stack((full[:, :19], full[:, :14] - gate_core[:, :14]))]
    gate_inputs = [x.astype(np.float32) for x in gate_inputs]
    edges = f.build_edges(ids, 8)
    if 'split_map_override' in scene:
        split_map = np.asarray(scene['split_map_override'])
    elif scene['config'].get('split'):
        with rasterio.open(scene['folder'] / scene['config']['split']) as src:
            split_map = src.read(1)
    else:
        split_map = np.zeros(ids.shape, np.uint8)
    if split_map.shape != ids.shape or not np.isin(split_map, [0, 1, 2, 255]).all():
        raise ValueError('Graph groups must match RGB and contain only 0/1/2/255, never semantic class labels')
    counts = np.stack([np.bincount(ids[split_map == k], minlength=n) for k in range(3)], axis=1)
    split = counts.argmax(1).astype(np.int8)
    split[counts.max(1) != area] = -1
    safe = (split[edges[0]] >= 0) & (split[edges[0]] == split[edges[1]])
    scene.update(area=area, centroid_y=cy, centroid_x=cx, core=core,
                 full_vhr=full, semantic_vhr=semantic_vhr, gate_inputs=gate_inputs,
                 edge=edges, safe_edge=edges[:, safe], split=split,
                 split_map=split_map, feature_stats=stats, feature_names=names)
    return dict(scene=scene['name'], gate_dimensions=[21, 33], semantic_dimensions=85,
                gate_reads_alphaearth=False, safe_edges=int(safe.sum()), core_kernel=5)


def filter_nodes(scene, device='cpu'):
    from .models import normalized_adjacency
    cfg = scene['config']
    paths = cfg['gate_checkpoints']
    if len(paths) != 2:
        raise ValueError('The Proposed gate requires exactly two checkpoints')
    adjacency = normalized_adjacency(scene['safe_edge'], len(scene['area'])).to_sparse_csr().to(device)
    scores, thresholds, counts = [], [], []
    for path, x in zip(paths, scene['gate_inputs']):
        ck = torch.load(scene['root'] / path, map_location='cpu', weights_only=True)
        if ck['in_dim'] != x.shape[1] or ck['in_dim'] not in (21, 33):
            raise ValueError('Gate feature dimension disagrees with checkpoint')
        if (ck['scaler_mean'].shape != (x.shape[1],) or ck['scaler_scale'].shape != (x.shape[1],)
                or not torch.isfinite(ck['scaler_mean']).all() or not torch.isfinite(ck['scaler_scale']).all()
                or (ck['scaler_scale'] <= 0).any()):
            raise ValueError('Invalid gate standardization statistics')
        normalized = np.clip((x - ck['scaler_mean'].numpy()) / ck['scaler_scale'].numpy(), -8, 8).astype(np.float32)
        if not np.isfinite(normalized).all() or not 0 < float(ck['threshold']) < 1:
            raise ValueError('Invalid gate inputs or probability threshold')
        model = QuadtreeGCN(ck['in_dim'], ck['hidden'], ck['dropout']).to(device).eval()
        model.load_state_dict(ck['state_dict'])
        with torch.inference_mode():
            p = model(torch.from_numpy(normalized).to(device), adjacency).softmax(1)[:, 1].cpu().numpy()
        scores.append(p)
        thresholds.append(float(ck['threshold']))
        counts.append(sum(v.numel() for v in model.parameters()))
    reject = (scores[0] >= thresholds[0]) | (scores[1] >= thresholds[1])
    scene.update(keep=~reject, stage_probabilities=scores, gate_thresholds=thresholds,
                 gate_score=np.maximum(scores[0] / thresholds[0], scores[1] / thresholds[1]),
                 probabilities=np.maximum(scores[0], scores[1]))
    return dict(scene=scene['name'], gate='two_binary_GCN_union', thresholds=thresholds,
                gate_parameters=sum(counts), retained_nodes=int((~reject).sum()),
                removed_nodes=int(reject.sum()),
                retained_pixel_fraction=float(scene['area'][~reject].sum() / scene['area'].sum()))


def classify(scene):
    from .models import ObjectMLP
    cfg = scene['config']
    ck = torch.load(scene['root'] / cfg['mlp'], map_location='cpu', weights_only=True)
    _, ae, names, stats = f.aggregate_alphaearth(
        scene['folder'] / cfg['alphaearth'], scene['objects'], scene['core'],
        scene['profile']['transform'], scene['profile']['crs'],
        scene['centroid_y'], scene['centroid_x'])
    x = np.column_stack((scene['semantic_vhr'], ae)).astype(np.float32)
    scene.update(features=x, ae=ae, feature_names=scene['feature_names'] + names,
                 feature_stats={**scene['feature_stats'], **stats})
    selected = np.flatnonzero(scene['keep'])
    # Out-of-place float64 scaling matches the frozen experiment exactly.
    mean, scale = ck['scaler_mean'].numpy(), ck['scaler_scale'].numpy()
    normalized = ((x[selected] - mean) / scale).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError('Semantic descriptors contain invalid values; provide complete valid AE coverage')
    model = ObjectMLP(ck['in_dim'], ck['num_classes'], ck['hidden1'], ck['hidden2'], ck['dropout']).eval()
    model.load_state_dict(ck['state_dict'])
    prediction = np.full(len(scene['area']), 65535, np.uint16)
    if len(selected):
        with torch.inference_mode():
            prediction[selected] = np.asarray(ck['classes'])[model(torch.from_numpy(normalized)).argmax(1).numpy()]
    scene['node_prediction'] = prediction
    return dict(scene=scene['name'], classifier_parameters=sum(p.numel() for p in model.parameters()),
                classifier_nodes=len(selected), input_dimensions=85, core_kernel=5,
                removed_objects_never_enter_mlp=True)
