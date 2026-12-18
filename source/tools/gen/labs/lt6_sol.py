import numpy as np

Z, WZ = np.polynomial.hermite_e.hermegauss(80)
WZ = WZ / WZ.sum()


def gauss_expect(f):
    return float(np.sum(WZ * f(Z)))


def variance_map(q, phi, sw2, sb2):
    return sw2 * gauss_expect(lambda z: phi(np.sqrt(q) * z) ** 2) + sb2


def fixed_point_q(phi, sw2, sb2, q0=1.0, iters=500):
    q = q0
    for _ in range(iters):
        q = variance_map(q, phi, sw2, sb2)
    return q


def chi1(q, dphi, sw2):
    return sw2 * gauss_expect(lambda z: dphi(np.sqrt(q) * z) ** 2)


def corr_map(c, q, phi, sw2, sb2):
    z1, z2 = Z[:, None], Z[None, :]
    w = WZ[:, None] * WZ[None, :]
    u1 = np.sqrt(q) * z1
    u2 = np.sqrt(q) * (c * z1 + np.sqrt(max(1 - c * c, 0.0)) * z2)
    return float((sw2 * np.sum(w * phi(u1) * phi(u2)) + sb2) / q)


def deep_corr(c0, depth, q, phi, sw2, sb2):
    cs = [c0]
    for _ in range(depth):
        cs.append(corr_map(cs[-1], q, phi, sw2, sb2))
    return cs


def simulate_pair(x1, x2, depth, width, phi, sw2, sb2, rng):
    h = np.stack([x1, x2])
    qs, cs = [], []
    for _ in range(depth):
        W = rng.standard_normal((h.shape[1], width)) * np.sqrt(sw2 / h.shape[1])
        b = rng.standard_normal(width) * np.sqrt(sb2)
        pre = (phi(h) if len(qs) else h) @ W + b
        qs.append(float(np.mean(pre[0] ** 2)))
        cs.append(float(np.mean(pre[0] * pre[1]) / np.sqrt(np.mean(pre[0] ** 2) * np.mean(pre[1] ** 2))))
        h = pre
    return qs, cs


def edge_of_chaos_sw2(phi, dphi, sb2, lo=0.5, hi=5.0, iters=60):
    for _ in range(iters):
        mid = (lo + hi) / 2
        if chi1(fixed_point_q(phi, mid, sb2), dphi, mid) < 1:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
