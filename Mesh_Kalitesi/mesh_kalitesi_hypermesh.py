import gmsh
import math
import sys
from statistics import mean

# ============================================================
# Mesh quality report (Gmsh .msh) with HyperMesh-like metrics
# ============================================================
#
# Adds:
#   - Minimal Normalized Height (MNH) based min-length (HyperMesh)
#   - Aspect Ratio based on maxEdge / minLength (minLength = shortest edge or MNH)
#   - Jacobian Ratio = min(detJ)/max(detJ) at Gauss points or corner nodes (HyperMesh)
#   - Scaled Jacobian (common companion metric; optional but helpful)
#
# Notes:
#   - For TRIA3/TRIA6 (linear geometry), detJ is constant -> Jacobian ratio is 1
#     for non-inverted elements (this matches how the "ratio" definition behaves).
#   - For QUAD4 (bilinear), detJ varies with (xi,eta), so ratio can drop < 1.
#   - QUAD8/QUAD9 are treated here using the corner nodes only (first 4 nodes),
#     which is a practical approximation. If you need exact quadratic Jacobians,
#     tell me and we can extend shape functions accordingly.
#
# Usage:
#   python mesh_kalitesi_hypermesh.py <model.msh>
#   (The script prints both your original metrics and HyperMesh-like variants.)
#

# --------- küçük yardımcılar ----------
def vec_sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def vec_add(a, b):
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2])

def vec_mul(a, s):
    return (a[0]*s, a[1]*s, a[2]*s)

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1],
            a[2]*b[0]-a[0]*b[2],
            a[0]*b[1]-a[1]*b[0])

def norm(a):
    return math.sqrt(dot(a, a))

def clamp(x, lo=-1.0, hi=1.0):
    return max(lo, min(hi, x))

def angle_deg(u, v):
    nu = norm(u); nv = norm(v)
    if nu == 0 or nv == 0:
        return float("nan")
    c = clamp(dot(u, v) / (nu * nv))
    return math.degrees(math.acos(c))

def dist_point_to_line(p, a, b):
    """Perpendicular distance from point p to the infinite line through a-b."""
    ab = vec_sub(b, a)
    lab = norm(ab)
    if lab == 0:
        return float("inf")
    ap = vec_sub(p, a)
    return norm(cross(ab, ap)) / lab

def signed_area2_from_triangle(p1, p2, p3):
    """Signed 2*Area using cross. Sign is inferred from dominant component."""
    v1 = vec_sub(p2, p1)
    v2 = vec_sub(p3, p1)
    c = cross(v1, v2)
    two_area = norm(c)
    # sign inference using dominant component (robust enough for 2D/3D shells)
    dom = max((abs(c[0]), c[0]), (abs(c[1]), c[1]), (abs(c[2]), c[2]), key=lambda t: t[0])[1]
    sign = -1.0 if dom < 0 else 1.0
    return sign * two_area, c

# --------- HyperMesh-like: Minimal Normalized Height (MNH) ----------
def tri_mnh(p1, p2, p3):
    # HyperMesh: for each corner node i, closest distance to ray containing opposite leg -> h(i)
    # MNH = min(h(i)) * 2/sqrt(3)   (scaling makes equilateral -> min side length)
    h1 = dist_point_to_line(p1, p2, p3)
    h2 = dist_point_to_line(p2, p3, p1)
    h3 = dist_point_to_line(p3, p1, p2)
    return min(h1, h2, h3) * (2.0 / math.sqrt(3.0))

def quad_mnh(p1, p2, p3, p4):
    # HyperMesh: for each corner node, distance to rays containing legs that do NOT include that node.
    # Take min of 8 such distances + 4 edge lengths = min of 12 lengths.
    e12 = norm(vec_sub(p2, p1))
    e23 = norm(vec_sub(p3, p2))
    e34 = norm(vec_sub(p4, p3))
    e41 = norm(vec_sub(p1, p4))
    candidates = [e12, e23, e34, e41]

    # 8 distances (2 per corner node)
    # Node1: edges (2-3) and (3-4)
    candidates.append(dist_point_to_line(p1, p2, p3))
    candidates.append(dist_point_to_line(p1, p3, p4))
    # Node2: edges (3-4) and (4-1)
    candidates.append(dist_point_to_line(p2, p3, p4))
    candidates.append(dist_point_to_line(p2, p4, p1))
    # Node3: edges (4-1) and (1-2)
    candidates.append(dist_point_to_line(p3, p4, p1))
    candidates.append(dist_point_to_line(p3, p1, p2))
    # Node4: edges (1-2) and (2-3)
    candidates.append(dist_point_to_line(p4, p1, p2))
    candidates.append(dist_point_to_line(p4, p2, p3))

    return min(candidates)

# --------- HyperMesh-like: Jacobian ratio at Gauss / corners ----------
def quad_shape_derivs(xi, eta):
    """
    Bilinear QUAD4 shape function derivatives.
    Node ordering: (1) (-1,-1), (2) ( 1,-1), (3) ( 1, 1), (4) (-1, 1)
    """
    dN_dxi = (
        -0.25 * (1 - eta),   # N1
         0.25 * (1 - eta),   # N2
         0.25 * (1 + eta),   # N3
        -0.25 * (1 + eta),   # N4
    )
    dN_deta = (
        -0.25 * (1 - xi),    # N1
        -0.25 * (1 + xi),    # N2
         0.25 * (1 + xi),    # N3
         0.25 * (1 - xi),    # N4
    )
    return dN_dxi, dN_deta

def quad_detJ_and_scaledJ(p1, p2, p3, p4, xi, eta, nref):
    dN_dxi, dN_deta = quad_shape_derivs(xi, eta)
    pts = (p1, p2, p3, p4)

    dx_dxi = (0.0, 0.0, 0.0)
    dx_deta = (0.0, 0.0, 0.0)
    for i in range(4):
        dx_dxi  = vec_add(dx_dxi,  vec_mul(pts[i], dN_dxi[i]))
        dx_deta = vec_add(dx_deta, vec_mul(pts[i], dN_deta[i]))

    jvec = cross(dx_dxi, dx_deta)
    # signed scalar detJ for shell-like mapping: project onto reference normal
    nref_n = norm(nref)
    if nref_n == 0:
        detJ = norm(jvec)  # fallback
    else:
        detJ = dot(jvec, vec_mul(nref, 1.0 / nref_n))

    # scaled Jacobian: detJ / (||dx_dxi||*||dx_deta||)  -> [-1, 1]
    denom = norm(dx_dxi) * norm(dx_deta)
    scaled = float("nan") if denom == 0 else (detJ / denom)
    return detJ, scaled

def jacobian_ratio_from_samples(detJs):
    if not detJs:
        return float("nan")
    jmin = min(detJs)
    jmax = max(detJs)
    if jmax == 0:
        return 0.0
    return jmin / jmax

# --------- metrikler ----------
def tri_metrics(p1, p2, p3):
    # Kenar uzunlukları
    e12 = norm(vec_sub(p2, p1))
    e23 = norm(vec_sub(p3, p2))
    e31 = norm(vec_sub(p1, p3))
    min_edge = min(e12, e23, e31)
    max_edge = max(e12, e23, e31)

    # Signed "2*area" ~ detJ for linear TRIA mapping
    signed_two_area, c = signed_area2_from_triangle(p1, p2, p3)

    # Your original aspect ratio (practical): AR = Lmax^2 / (2A)
    two_area = abs(signed_two_area)
    ar_simple = float("inf") if two_area == 0 else (max_edge * max_edge) / (two_area)

    # HyperMesh-like min length options
    mnh = tri_mnh(p1, p2, p3)
    ar_hm_shortest = float("inf") if min_edge == 0 else (max_edge / min_edge)
    ar_hm_mnh = float("inf") if mnh == 0 else (max_edge / mnh)

    # Jacobian ratio per definition (min/max of detJ samples). For TRIA3 linear, detJ is constant -> ratio=1 if ok.
    if signed_two_area > 0:
        jac_ratio = 1.0
    elif signed_two_area < 0:
        jac_ratio = -1.0
    else:
        jac_ratio = 0.0

    # Scaled Jacobian for triangle: detJ / (||v1||*||v2||)  (range [-1,1])
    v1 = vec_sub(p2, p1)
    v2 = vec_sub(p3, p1)
    denom = norm(v1) * norm(v2)
    scaled = float("nan") if denom == 0 else (signed_two_area / denom)

    return {
        "signed_two_area": signed_two_area,
        "jac_ratio": jac_ratio,
        "scaled_jac": scaled,
        "ar_simple": ar_simple,
        "ar_hm_shortest": ar_hm_shortest,
        "ar_hm_mnh": ar_hm_mnh,
        "mnh": mnh,
    }

def quad_metrics(p1, p2, p3, p4):
    # Kenarlar
    e12 = norm(vec_sub(p2, p1))
    e23 = norm(vec_sub(p3, p2))
    e34 = norm(vec_sub(p4, p3))
    e41 = norm(vec_sub(p1, p4))
    min_edge = min(e12, e23, e34, e41)
    max_edge = max(e12, e23, e34, e41)

    # Your original aspect ratio (edge ratio)
    ar_edge = float("inf") if min_edge == 0 else (max_edge / min_edge)

    # HyperMesh-like MNH-based aspect ratio
    mnh = quad_mnh(p1, p2, p3, p4)
    ar_hm_mnh = float("inf") if mnh == 0 else (max_edge / mnh)

    # Skewness (your current): max(|angle-90|)/90
    a1 = angle_deg(vec_sub(p2, p1), vec_sub(p4, p1))
    a2 = angle_deg(vec_sub(p3, p2), vec_sub(p1, p2))
    a3 = angle_deg(vec_sub(p4, p3), vec_sub(p2, p3))
    a4 = angle_deg(vec_sub(p1, p4), vec_sub(p3, p4))
    angles = [a1, a2, a3, a4]
    devs = [abs(a - 90.0) for a in angles if not math.isnan(a)]
    skew = float("nan") if not devs else (max(devs) / 90.0)

    # Reference normal for sign
    nref = cross(vec_sub(p2, p1), vec_sub(p3, p1))

    # Jacobian @ center (your current)
    detJ_center, scaled_center = quad_detJ_and_scaledJ(p1, p2, p3, p4, 0.0, 0.0, nref)

    # HyperMesh-like Jacobian ratio:
    # - Corner nodes: evaluate at (±1,±1)
    corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    detJ_corner = []
    scaled_corner = []
    for xi, eta in corners:
        dj, sj = quad_detJ_and_scaledJ(p1, p2, p3, p4, xi, eta, nref)
        detJ_corner.append(dj)
        scaled_corner.append(sj)
    jac_ratio_corner = jacobian_ratio_from_samples(detJ_corner)
    scaled_min_corner = min([x for x in scaled_corner if not math.isnan(x)], default=float("nan"))

    # - Gauss points: xi,eta = ±1/sqrt(3)
    g = 1.0 / math.sqrt(3.0)
    gauss = [(-g, -g), (g, -g), (g, g), (-g, g)]
    detJ_gauss = []
    scaled_gauss = []
    for xi, eta in gauss:
        dj, sj = quad_detJ_and_scaledJ(p1, p2, p3, p4, xi, eta, nref)
        detJ_gauss.append(dj)
        scaled_gauss.append(sj)
    jac_ratio_gauss = jacobian_ratio_from_samples(detJ_gauss)
    scaled_min_gauss = min([x for x in scaled_gauss if not math.isnan(x)], default=float("nan"))

    # Inverted flag (any sample <= 0)
    inverted_gauss = any(d <= 0 for d in detJ_gauss)
    inverted_corner = any(d <= 0 for d in detJ_corner)

    return {
        "detJ_center": detJ_center,
        "jac_ratio_gauss": jac_ratio_gauss,
        "jac_ratio_corner": jac_ratio_corner,
        "scaled_min_gauss": scaled_min_gauss,
        "scaled_min_corner": scaled_min_corner,
        "ar_edge": ar_edge,
        "ar_hm_mnh": ar_hm_mnh,
        "mnh": mnh,
        "skew": skew,
        "inverted_gauss": inverted_gauss,
        "inverted_corner": inverted_corner,
    }

# --------- ana rapor ----------
def report(msh_path: str):
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.open(msh_path)

    # node coords
    node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
    coords = node_coords  # flat [x1,y1,z1,x2,y2,z2,...]
    tag_to_xyz = {}
    for i, t in enumerate(node_tags):
        tag_to_xyz[int(t)] = (coords[3*i], coords[3*i+1], coords[3*i+2])

    elem_types, elem_tags, elem_node_tags = gmsh.model.mesh.getElements(dim=2)

    tri_types = {2, 9}        # tri3, tri6
    quad_types = {3, 10, 16}  # quad4, quad9, quad8

    n_tri = 0
    n_quad = 0

    tri_signed2A = []
    tri_jratio = []
    tri_sjac = []
    tri_ar_simple = []
    tri_ar_hm_short = []
    tri_ar_hm_mnh = []
    tri_neg = 0

    quad_det_center = []
    quad_jratio_gauss = []
    quad_jratio_corner = []
    quad_sjac_min_gauss = []
    quad_sjac_min_corner = []
    quad_ar_edge = []
    quad_ar_hm_mnh = []
    quad_sk = []
    quad_neg_center = 0
    quad_inverted_gauss = 0
    quad_inverted_corner = 0

    for et, tags, ntags_flat in zip(elem_types, elem_tags, elem_node_tags):
        et = int(et)
        num_elems = len(tags)
        if num_elems == 0:
            continue

        nodes_per_elem = len(ntags_flat) // num_elems

        if et in tri_types:
            n_tri += num_elems
            for k in range(num_elems):
                base = k * nodes_per_elem
                n1 = int(ntags_flat[base + 0])
                n2 = int(ntags_flat[base + 1])
                n3 = int(ntags_flat[base + 2])
                p1 = tag_to_xyz[n1]; p2 = tag_to_xyz[n2]; p3 = tag_to_xyz[n3]

                m = tri_metrics(p1, p2, p3)
                tri_signed2A.append(m["signed_two_area"])
                tri_jratio.append(m["jac_ratio"])
                tri_sjac.append(m["scaled_jac"])
                tri_ar_simple.append(m["ar_simple"])
                tri_ar_hm_short.append(m["ar_hm_shortest"])
                tri_ar_hm_mnh.append(m["ar_hm_mnh"])
                if m["signed_two_area"] < 0:
                    tri_neg += 1

        elif et in quad_types:
            n_quad += num_elems
            for k in range(num_elems):
                base = k * nodes_per_elem
                n1 = int(ntags_flat[base + 0])
                n2 = int(ntags_flat[base + 1])
                n3 = int(ntags_flat[base + 2])
                n4 = int(ntags_flat[base + 3])
                p1 = tag_to_xyz[n1]; p2 = tag_to_xyz[n2]; p3 = tag_to_xyz[n3]; p4 = tag_to_xyz[n4]

                m = quad_metrics(p1, p2, p3, p4)
                quad_det_center.append(m["detJ_center"])
                quad_jratio_gauss.append(m["jac_ratio_gauss"])
                quad_jratio_corner.append(m["jac_ratio_corner"])
                quad_sjac_min_gauss.append(m["scaled_min_gauss"])
                quad_sjac_min_corner.append(m["scaled_min_corner"])
                quad_ar_edge.append(m["ar_edge"])
                quad_ar_hm_mnh.append(m["ar_hm_mnh"])
                quad_sk.append(m["skew"])

                if m["detJ_center"] < 0:
                    quad_neg_center += 1
                if m["inverted_gauss"]:
                    quad_inverted_gauss += 1
                if m["inverted_corner"]:
                    quad_inverted_corner += 1

    gmsh.finalize()

    # ---- çıktılar ----
    print("\n=== ELEMENT SAYILARI (2D) ===")
    print(f"Triangles   : {n_tri}")
    print(f"Quadrangles : {n_quad}")
    print(f"Toplam 2D   : {n_tri + n_quad}")

    def stats(name, arr):
        if not arr:
            print(f"{name}: (yok)")
            return
        # filter nan
        arr2 = [x for x in arr if not (isinstance(x, float) and math.isnan(x))]
        if not arr2:
            print(f"{name}: (hepsi NaN)")
            return
        amin = min(arr2); amax = max(arr2); amean = mean(arr2)
        print(f"{name}: min={amin:.6g}  mean={amean:.6g}  max={amax:.6g}")

    print("\n=== TRIANGLE METRİKLERİ ===")
    stats("Signed 2*Area  (proxy detJ)", tri_signed2A)
    stats("Jacobian Ratio (HyperMesh-like; TRIA linear -> 1)", tri_jratio)
    stats("Scaled Jacobian (tri)", tri_sjac)
    stats("Aspect ratio (senin: Lmax^2/(2A))", tri_ar_simple)
    stats("Aspect ratio (HM-shortest: maxEdge/minEdge)", tri_ar_hm_short)
    stats("Aspect ratio (HM-MNH: maxEdge/MNH)", tri_ar_hm_mnh)
    if n_tri:
        print(f"Negatif (inverted) tri adedi: {tri_neg}")

    print("\n=== QUAD METRİKLERİ ===")
    stats("detJ @ center (senin)", quad_det_center)
    stats("Jacobian ratio @ Gauss (HyperMesh-like)", quad_jratio_gauss)
    stats("Jacobian ratio @ Corners (HyperMesh-like)", quad_jratio_corner)
    stats("Scaled Jacobian min @ Gauss", quad_sjac_min_gauss)
    stats("Scaled Jacobian min @ Corners", quad_sjac_min_corner)
    stats("Aspect ratio (senin: maxEdge/minEdge)", quad_ar_edge)
    stats("Aspect ratio (HM-MNH: maxEdge/MNH)", quad_ar_hm_mnh)
    quad_sk_clean = [x for x in quad_sk if not math.isnan(x)]
    stats("Skewness (max(|angle-90|)/90)", quad_sk_clean)

    if n_quad:
        print(f"Negatif detJ@center quad adedi: {quad_neg_center}")
        print(f"Inverted @ Gauss (any detJ<=0) quad adedi: {quad_inverted_gauss}")
        print(f"Inverted @ Corners (any detJ<=0) quad adedi: {quad_inverted_corner}")

    print("\nNotlar (HyperMesh'e yaklaştırma):")
    print("- HyperMesh 'Length(min)' için iki seçenek kullanır: shortest edge veya MNH. Bu seçim Aspect Ratio'yu etkiler.")
    print("- HyperMesh Jacobian için: det(J) değerlerini Gauss noktalarında veya köşelerde örnekleyip (min/max) oranını raporlar.")
    print("- Bu script QUAD için hem Gauss hem köşe oranlarını basar; HyperMesh'te hangisi seçiliyse ona bakıp kıyasla.\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanım: python mesh_kalitesi_hypermesh.py <model.msh>")
        sys.exit(1)
    report(sys.argv[1])
