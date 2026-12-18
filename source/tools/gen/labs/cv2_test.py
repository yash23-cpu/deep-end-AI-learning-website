import numpy as np
from itertools import permutations
assert abs(box_iou([0, 0, 2, 2], [1, 1, 3, 3])[0, 0] - 1 / 7) < 1e-12, "overlap 1, union 7"
assert box_iou([0, 0, 1, 1], [2, 2, 3, 3])[0, 0] == 0
rng = np.random.default_rng(0)
P = np.c_[rng.random((5, 2)) * 10, np.zeros((5, 2))]; P[:, 2:] = P[:, :2] + 1 + rng.random((5, 2)) * 5
Q = np.c_[rng.random((3, 2)) * 10, np.zeros((3, 2))]; Q[:, 2:] = Q[:, :2] + 1 + rng.random((3, 2)) * 5
M = box_iou(P, Q)
assert M.shape == (5, 3) and np.allclose(M, box_iou(Q, P).T) and np.all((M >= 0) & (M <= 1))
boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30], [0.5, 0, 10.5, 10], [21, 21, 31, 31]], float)
scores = np.array([0.9, 0.8, 0.7, 0.95, 0.3])
assert nms(boxes, scores, 0.5) == [3, 2], "keep the best box in each cluster, in order of score"
assert nms(boxes, scores, 0.99) == [3, 0, 1, 2, 4]
gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
tp = match_detections(boxes, scores, gt, 0.5)
assert tp.tolist() == [False, False, True, True, False], "each ground-truth box can be matched once, by the highest-scoring detection"
assert abs(average_precision([0.9, 0.8, 0.7, 0.6], [1, 0, 1, 0], 2) - (0.5 * 1 + 0.5 * 2 / 3)) < 1e-12, "all-point interpolated AP"
assert abs(average_precision([0.9, 0.8], [1, 1], 4) - 0.5) < 1e-12, "missed ground truths cap recall"
for s in range(5):
    C = np.random.default_rng(s).random((6, 6))
    a = hungarian(C)
    best = min(sum(C[i, p[i]] for i in range(6)) for p in permutations(range(6)))
    assert sorted(a.tolist()) == list(range(6)) and abs(C[np.arange(6), a].sum() - best) < 1e-12, "Hungarian must find the minimum-cost assignment"
C = np.random.default_rng(9).random((40, 40))
a = hungarian(C)
assert sorted(a.tolist()) == list(range(40)), "a 40x40 problem should run quickly (O(n^3))"
anchors = np.array([[0, 0, 10, 20], [5, 5, 15, 9]], float); bx = np.array([[1, 2, 12, 18], [4, 6, 20, 10]], float)
d = encode_boxes(bx, anchors)
assert np.allclose(decode_boxes(d, anchors), bx), "decode must invert encode"
assert np.allclose(encode_boxes(anchors, anchors), 0)
print("all good")
