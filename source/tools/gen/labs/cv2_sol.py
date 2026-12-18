import numpy as np

def box_iou(A, B):
    A = np.asarray(A, float).reshape(-1, 4); B = np.asarray(B, float).reshape(-1, 4)
    x1 = np.maximum(A[:, None, 0], B[None, :, 0]); y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2]); y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda Z: (Z[:, 2] - Z[:, 0]) * (Z[:, 3] - Z[:, 1])
    return inter / (area(A)[:, None] + area(B)[None, :] - inter)

def nms(boxes, scores, thr):
    order = list(np.argsort(-np.asarray(scores), kind="stable"))
    keep = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        if order:
            ious = box_iou(boxes[i], boxes[order])[0]
            order = [j for j, o in zip(order, ious) if o <= thr]
    return keep

def match_detections(pred, scores, gt, thr):
    order = np.argsort(-np.asarray(scores), kind="stable")
    used = np.zeros(len(gt), bool)
    tp = np.zeros(len(pred), bool)
    if len(gt) == 0:
        return tp
    ious = box_iou(pred, gt)
    for i in order:
        cand = np.where(~used, ious[i], -1)
        j = int(np.argmax(cand))
        if cand[j] >= thr:
            used[j] = True
            tp[i] = True
    return tp

def average_precision(scores, is_tp, n_gt):
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(is_tp, float)[order]
    ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / (ctp + cfp)
    mrec = np.r_[0, rec, 1]
    mpre = np.r_[0, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

def hungarian(C):
    C = np.asarray(C, float)
    n = C.shape[0]
    INF = float("inf")
    u = np.zeros(n + 1); v = np.zeros(n + 1)
    p = np.zeros(n + 1, int); way = np.zeros(n + 1, int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, INF)
        used = np.zeros(n + 1, bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = C[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta; v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    assign = np.zeros(n, int)
    for j in range(1, n + 1):
        assign[p[j] - 1] = j - 1
    return assign

def encode_boxes(boxes, anchors):
    def cwh(b): return (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    x, y, w, h = cwh(np.asarray(boxes, float)); xa, ya, wa, ha = cwh(np.asarray(anchors, float))
    return np.stack([(x - xa) / wa, (y - ya) / ha, np.log(w / wa), np.log(h / ha)], axis=1)

def decode_boxes(deltas, anchors):
    a = np.asarray(anchors, float)
    xa, ya, wa, ha = (a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2, a[:, 2] - a[:, 0], a[:, 3] - a[:, 1]
    x = deltas[:, 0] * wa + xa; y = deltas[:, 1] * ha + ya
    w = np.exp(deltas[:, 2]) * wa; h = np.exp(deltas[:, 3]) * ha
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)
