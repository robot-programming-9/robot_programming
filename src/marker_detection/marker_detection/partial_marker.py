"""Find an ArUco marker whose corners or edge are cut off by the image border.

Normal ArUco detection needs the whole black square. When part of the marker is outside
the image, the visible dark region is still a 4-sided (two corners cut) or 5-sided (one
corner cut) convex shape touching the image edge. For each such shape the full square is
rebuilt (5-sided: the missing corner is where the two cut edges meet; 4-sided: the width
is searched along the two cut edges) and the visible 6x6 cells are compared with the
expected marker. A match is accepted only if
  - every visible cell agrees with the marker, with enough inner cells visible,
  - only one orientation fits, and
  - no other id of the dictionary fits the visible part about as cleanly.
"""
import cv2, numpy as np
D = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)  # same dictionary as the detector node
CELL = 12

def template(marker_id):
    return (cv2.aruco.drawMarker(D, marker_id, 6) > 127).astype(np.uint8)    # 6x6 cells incl. black border, 1 = white

N_IDS = 50
OTHER_TEMPLATES = {}
T_ID = [0]
def others(marker_id):
    if marker_id not in OTHER_TEMPLATES:
        OTHER_TEMPLATES[marker_id] = np.stack([f(np.rot90(template(i), k)) for i in range(N_IDS) if i != marker_id
                                               for k in range(4) for f in (lambda a: a, np.fliplr)])
    return OTHER_TEMPLATES[marker_id]

def _line_intersect(p1, p2, p3, p4):
    d1 = p2 - p1; d2 = p4 - p3
    den = d1[0]*d2[1] - d1[1]*d2[0]
    if abs(den) < 1e-6: return None
    t = ((p3[0]-p1[0])*d2[1] - (p3[1]-p1[1])*d2[0]) / den
    return p1 + t * d1

def candidates(gray, pad=10, min_area=1500):
    """Dark convex shapes cut by the image edge.
    Returns (kind, pts): ('quad', q0..q3) with q0,q1 on the edge, q2,q3 real corners (two corners cut),
    or ('full', 4 corners) when one corner was cut and rebuilt from the two cut edges."""
    H, W = gray.shape
    pg = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    out = []
    for win in (23, 43):
        th = cv2.adaptiveThreshold(pg, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, win, 7)
        cs, _ = cv2.findContours(th, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            if cv2.contourArea(c) < min_area: continue
            hull = cv2.convexHull(c)          # white cells opened by the cut make the raw outline concave
            if cv2.contourArea(hull) > 1.6 * cv2.contourArea(c) + 1: continue   # mostly hollow -> not a marker
            ap = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2).astype(np.float32) - pad
            n = len(ap)
            if n not in (4, 5) or not cv2.isContourConvex(ap.reshape(-1, 1, 2).astype(np.int32)): continue
            on = [(x < 2.5) or (x > W - 3.5) or (y < 2.5) or (y > H - 3.5) for x, y in ap]
            if sum(on) != 2: continue
            for k in range(n):
                if on[k] and on[(k + 1) % n]:
                    q = np.roll(ap, -k, axis=0)
                    if n == 4:
                        out.append(('quad', q))
                    else:      # q0,q1 on edge; q2,q3,q4 real; missing corner = q2->q1 meets q4->q0
                        x = _line_intersect(q[2], q[1], q[4], q[0])
                        if x is not None and (x[0] < 0 or x[0] >= W or x[1] < 0 or x[1] >= H):
                            out.append(('full', np.array([q[2], q[3], q[4], x], np.float32)))
    # the two threshold windows often find the same shape: keep one
    unique = []
    for kind, q in out:
        if not any(k == kind and np.abs(np.sort(q, axis=0) - np.sort(u, axis=0)).max() < 6 for k, u in unique):
            unique.append((kind, q))
    return unique

def match(gray, cand, marker_id=0, min_inner_visible=8):
    H, W = gray.shape
    T = template(marker_id); T_ID[0] = marker_id; others(marker_id)
    kind, q = cand
    if kind == 'full':
        return _check(gray, [q], T, min_inner_visible)
    quads = []
    real_a, real_b = q[3], q[2]                         # real corners (adjacent side q3->q0 and q2->q1 are true edges)
    u1 = (q[0] - q[3]); u1 /= np.linalg.norm(u1)
    u2 = (q[1] - q[2]); u2 /= np.linalg.norm(u2)
    L = np.linalg.norm(real_a - real_b)
    for r in np.linspace(0.8, 1.25, 31):      # square marker: width close to the visible edge length
        A = real_a + r * L * u1; B = real_b + r * L * u2
        if np.linalg.norm(A - real_a) <= np.linalg.norm(q[0] - real_a) + 1: continue   # must extend past the cut
        quads.append(np.array([real_a, A, B, real_b], np.float32))
    # width is searched here, so demand more evidence than for a rebuilt full quad
    return _check(gray, quads, T, max(min_inner_visible, 9))

# sample points: 3x3 per cell, inside the middle half of each cell, in grid units (x=col, y=row)
_g = np.array([0.3, 0.5, 0.7])
_SAMPLES = np.array([[j + a, i + b] for i in range(6) for j in range(6) for b in _g for a in _g], np.float32)
_UNIT = np.float32([[0, 0], [6, 0], [6, 6], [0, 6]])
_TRANSFORMS = [(k, flip) for flip in (False, True) for k in range(4)]

def _tf(a, k, flip):
    a = np.rot90(a, k)
    return np.fliplr(a) if flip else a

def _check(gray, quads, T, min_inner_visible):
    H, W = gray.shape
    others = OTHER_TEMPLATES[T_ID[0]]
    best = None; zero_orient = set(); other_margin = 0.0
    labels = np.array([[0, 1], [3, 2]])          # quad corner index at grid TL, TR / BL, BR
    for quad in quads:
        M = cv2.getPerspectiveTransform(_UNIT, quad.astype(np.float32))
        pts = cv2.perspectiveTransform(_SAMPLES.reshape(-1, 1, 2), M).reshape(-1, 2)
        inside = (pts[:, 0] >= 0) & (pts[:, 0] <= W - 1) & (pts[:, 1] >= 0) & (pts[:, 1] <= H - 1)
        xi = np.clip(np.rint(pts[:, 0]).astype(int), 0, W - 1); yi = np.clip(np.rint(pts[:, 1]).astype(int), 0, H - 1)
        smp = gray[yi, xi].astype(np.float32).reshape(6, 6, 9); ins = inside.reshape(6, 6, 9)
        vis0 = ins.all(axis=2)
        if vis0[1:5, 1:5].sum() < min_inner_visible: continue
        val0 = smp.mean(axis=2)
        v = val0[vis0]
        if v.max() - v.min() < 40: continue
        thr = (v.max() + v.min()) / 2
        bits0 = (val0 > thr).astype(np.uint8)
        margin = float(np.abs(v - thr).mean())
        # 'others' already holds every rotation/flip of the other ids, so one comparison per width is enough
        if not (((bits0[None] != others) & vis0[None]).any(axis=(1, 2))).all():
            other_margin = max(other_margin, margin)
        for k, flip in _TRANSFORMS:
            bits = _tf(bits0, k, flip); vis = _tf(vis0, k, flip)
            wrong = int(((bits != T) & vis).sum())
            if wrong == 0: zero_orient.add((k, flip))
            score = (wrong, -margin)
            if best is None or score < best[0]:
                lab = _tf(labels, k, flip)
                order = [lab[0, 0], lab[0, 1], lab[1, 1], lab[1, 0]]
                best = (score, quad[order].astype(np.float32), int(vis.sum()), int(vis[1:5, 1:5].sum()), 0.0)
    if best is None or best[0][0] > 0: return None, best
    if len(zero_orient) > 1: return None, best       # visible part fits more than one orientation -> ambiguous
    if other_margin >= 0.85 * (-best[0][1]): return None, best   # another id fits about as cleanly
    return best[1], best


def find_clipped_marker(gray, marker_id=0):
    """Return the 4 corners (TL, TR, BR, BL in marker orientation, may lie outside the image) or None."""
    for cand in candidates(gray):
        corners, _ = match(gray, cand, marker_id)
        if corners is not None:
            return corners
    return None
