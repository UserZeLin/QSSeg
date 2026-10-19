from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from scipy import ndimage as ndi
CLASS_VALUES=tuple(range(1,9))
BOUNDARY_TOLERANCE_PX=3
PARCEL_IOU_THRESHOLD=.5
CONNECTIVITY=np.ones((3,3),np.uint8)

@dataclass
class SemanticBoundaries:
    per_class: Dict[int, np.ndarray]
    union: np.ndarray

@dataclass
class SemanticObjects:
    ids: np.ndarray
    classes: np.ndarray
    count: int

@dataclass
class BoundaryMatches:
    pred_spatial: np.ndarray
    gt_spatial: np.ndarray
    pred_semantic: np.ndarray
    gt_semantic: np.ndarray

def disk_structure(radius: int) -> np.ndarray:
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return (yy * yy + xx * xx) <= radius * radius

def inner_boundary(mask: np.ndarray) -> np.ndarray:
    mask = mask.astype(bool, copy=False)
    if not np.any(mask):
        return np.zeros(mask.shape, dtype=bool)
    eroded = ndi.binary_erosion(mask, structure=CONNECTIVITY, border_value=1)
    return mask & ~eroded

def semantic_boundaries(label_map: np.ndarray) -> SemanticBoundaries:
    per_class = {class_id: inner_boundary(label_map == class_id) for class_id in CLASS_VALUES}
    union = np.zeros(label_map.shape, dtype=bool)
    for class_boundary in per_class.values():
        union |= class_boundary
    return SemanticBoundaries(per_class=per_class, union=union)

def nearest_boundary(
    target_boundary: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.any(target_boundary):
        shape = target_boundary.shape
        return (
            np.full(shape, np.inf, dtype=np.float64),
            np.zeros(shape, dtype=np.int32),
            np.zeros(shape, dtype=np.int32),
        )
    distances, indices = ndi.distance_transform_edt(
        ~target_boundary,
        return_distances=True,
        return_indices=True,
    )
    return distances, indices[0], indices[1]

def safe_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))

def boundary_scores(
    pred_map: np.ndarray,
    gt_map: np.ndarray,
    pred: SemanticBoundaries,
    gt: SemanticBoundaries,
) -> Tuple[Dict[str, float], BoundaryMatches]:
    pred_count = int(pred.union.sum())
    gt_count = int(gt.union.sum())

    if pred_count == 0 and gt_count == 0:
        empty = np.zeros(pred_map.shape, dtype=bool)
        matches = BoundaryMatches(empty, empty, empty, empty)
        return {
            "BF1": 1.0,
            "Boundary_Precision": 1.0,
            "Boundary_Recall": 1.0,
            "Semantic_BF1": 1.0,
            "Semantic_Precision": 1.0,
            "Semantic_Recall": 1.0,
        }, matches

    gt_dist, gt_y, gt_x = nearest_boundary(gt.union)
    pred_dist, pred_y, pred_x = nearest_boundary(pred.union)

    pred_spatial = pred.union & (gt_dist <= BOUNDARY_TOLERANCE_PX)
    gt_spatial = gt.union & (pred_dist <= BOUNDARY_TOLERANCE_PX)

    nearest_gt_labels = gt_map[gt_y, gt_x]
    nearest_pred_labels = pred_map[pred_y, pred_x]
    pred_semantic = pred_spatial & (pred_map == nearest_gt_labels)
    gt_semantic = gt_spatial & (gt_map == nearest_pred_labels)

    boundary_precision = 0.0 if pred_count == 0 else float(pred_spatial.sum() / pred_count)
    boundary_recall = 0.0 if gt_count == 0 else float(gt_spatial.sum() / gt_count)
    semantic_precision = 0.0 if pred_count == 0 else float(pred_semantic.sum() / pred_count)
    semantic_recall = 0.0 if gt_count == 0 else float(gt_semantic.sum() / gt_count)

    scores = {
        "BF1": safe_f1(boundary_precision, boundary_recall),
        "Boundary_Precision": boundary_precision,
        "Boundary_Recall": boundary_recall,
        "Semantic_BF1": safe_f1(semantic_precision, semantic_recall),
        "Semantic_Precision": semantic_precision,
        "Semantic_Recall": semantic_recall,
    }
    matches = BoundaryMatches(pred_spatial, gt_spatial, pred_semantic, gt_semantic)
    return scores, matches

def semantic_objects(label_map: np.ndarray) -> SemanticObjects:
    object_ids = np.zeros(label_map.shape, dtype=np.int32)
    object_classes: List[int] = [0]
    offset = 0
    for class_id in CLASS_VALUES:
        local_ids, local_count = ndi.label(label_map == class_id, structure=CONNECTIVITY)
        if local_count == 0:
            continue
        pixels = local_ids > 0
        object_ids[pixels] = local_ids[pixels] + offset
        object_classes.extend([class_id] * int(local_count))
        offset += int(local_count)
    return SemanticObjects(
        ids=object_ids,
        classes=np.asarray(object_classes, dtype=np.int16),
        count=offset,
    )

def overlap_pairs(
    pred: SemanticObjects,
    gt: SemanticObjects,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = (pred.ids > 0) & (gt.ids > 0)
    if not np.any(valid):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty
    base = gt.count + 1
    codes = pred.ids[valid].astype(np.int64) * base + gt.ids[valid].astype(np.int64)
    unique_codes, intersections = np.unique(codes, return_counts=True)
    pred_ids = unique_codes // base
    gt_ids = unique_codes % base
    return pred_ids, gt_ids, intersections.astype(np.int64)

def object_scores(
    pred: SemanticObjects,
    gt: SemanticObjects,
) -> Dict[str, float]:
    pred_ids, gt_ids, intersections = overlap_pairs(pred, gt)
    pred_areas = np.bincount(pred.ids.ravel(), minlength=pred.count + 1)
    gt_areas = np.bincount(gt.ids.ravel(), minlength=gt.count + 1)

    matched = 0
    if intersections.size:
        unions = pred_areas[pred_ids] + gt_areas[gt_ids] - intersections
        ious = intersections / unions
        same_class = pred.classes[pred_ids] == gt.classes[gt_ids]
        candidate_indices = np.flatnonzero(
            same_class & (ious > PARCEL_IOU_THRESHOLD)
        )

        used_pred = set()
        used_gt = set()
        for index in candidate_indices[np.argsort(ious[candidate_indices])[::-1]]:
            pred_id = int(pred_ids[index])
            gt_id = int(gt_ids[index])
            if pred_id in used_pred or gt_id in used_gt:
                continue
            used_pred.add(pred_id)
            used_gt.add(gt_id)
            matched += 1

    if pred.count == 0 and gt.count == 0:
        object_precision = object_recall = object_f1 = 1.0
    else:
        object_precision = 0.0 if pred.count == 0 else matched / pred.count
        object_recall = 0.0 if gt.count == 0 else matched / gt.count
        object_f1 = safe_f1(object_precision, object_recall)

    pred_per_gt = np.bincount(gt_ids, minlength=gt.count + 1)
    gt_per_pred = np.bincount(pred_ids, minlength=pred.count + 1)
    split_gt = int(np.count_nonzero(pred_per_gt[1:] > 1))
    merged_pred = int(np.count_nonzero(gt_per_pred[1:] > 1))
    ose = 0.0 if gt.count == 0 else split_gt / gt.count * 100.0
    use = 0.0 if pred.count == 0 else merged_pred / pred.count * 100.0

    return {
        "Parcel_F1": float(object_f1),
        "Object_Precision": float(object_precision),
        "Object_Recall": float(object_recall),
        "OSE": float(ose),
        "USE": float(use),
        "matched_objects": int(matched),
        "gt_objects": int(gt.count),
        "pred_objects": int(pred.count),
        "split_gt_objects": int(split_gt),
        "merged_pred_objects": int(merged_pred),
    }
