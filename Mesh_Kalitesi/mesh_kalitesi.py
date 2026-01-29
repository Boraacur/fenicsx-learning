import gmsh
import math
import sys
from statistics import mean

# --------- küçük yardımcılar ----------
def vec_sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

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

# --------- metrikler ----------
def tri_metrics(p1, p2, p3):
    # Kenar uzunlukları
    e12 = norm(vec_sub(p2, p1))
    e23 = norm(vec_sub(p3, p2))
    e31 = norm(vec_sub(p1, p3))
    max_edge = max(e12, e23, e31)

    # Signed "2*area" (Jacobian benzeri): n_unit·(v1×v2)
    v1 = vec_sub(p2, p1)
    v2 = vec_sub(p3, p1)
    c = cross(v1, v2)
    two_area = norm(c)
    # sign için bir normal seç (cross zaten yönlü, ama büyüklük aldık)
    # sign'ı korumak için en büyük bileşene göre:
    sign = 1.0
    # kaba ama pratik: z bileşeni yoksa bile iş görür diye: işaret için c'nin en büyük mutlak bileşenini kullan
    mx = max((abs(c[0]), c[0]), (abs(c[1]), c[1]), (abs(c[2]), c[2]), key=lambda t: t[0])[1]
    if mx < 0:
        sign = -1.0
    signed_two_area = sign * two_area

    # Aspect ratio (yaygın basit tanım): AR = L^2 / (2A)
    # burada 2A = two_area
    ar = float("inf") if two_area == 0 else (max_edge * max_edge) / (two_area)

    return signed_two_area, ar

def quad_metrics(p1, p2, p3, p4):
    # Kenarlar
    e12 = norm(vec_sub(p2, p1))
    e23 = norm(vec_sub(p3, p2))
    e34 = norm(vec_sub(p4, p3))
    e41 = norm(vec_sub(p1, p4))
    min_edge = min(e12, e23, e34, e41)
    max_edge = max(e12, e23, e34, e41)
    ar = float("inf") if min_edge == 0 else (max_edge / min_edge)

    # Skewness: iç açılardan 90° sapma
    # köşe 1 açısı: (p2-p1) ile (p4-p1)
    a1 = angle_deg(vec_sub(p2, p1), vec_sub(p4, p1))
    a2 = angle_deg(vec_sub(p3, p2), vec_sub(p1, p2))
    a3 = angle_deg(vec_sub(p4, p3), vec_sub(p2, p3))
    a4 = angle_deg(vec_sub(p1, p4), vec_sub(p3, p4))
    angles = [a1, a2, a3, a4]
    # nan varsa elem bozuk; yine de rapora dahil edelim
    devs = [abs(a - 90.0) for a in angles if not math.isnan(a)]
    skew = float("nan") if not devs else (max(devs) / 90.0)  # 0 iyi, 1 çok kötü

    # Jacobian @ center (bilinear quad)
    # dx/dxi  = 0.25*(-p1 + p2 + p3 - p4)
    # dx/deta = 0.25*(-p1 - p2 + p3 + p4)
    dxi = (0.25 * (-p1[0] + p2[0] + p3[0] - p4[0]),
           0.25 * (-p1[1] + p2[1] + p3[1] - p4[1]),
           0.25 * (-p1[2] + p2[2] + p3[2] - p4[2]))
    deta = (0.25 * (-p1[0] - p2[0] + p3[0] + p4[0]),
            0.25 * (-p1[1] - p2[1] + p3[1] + p4[1]),
            0.25 * (-p1[2] - p2[2] + p3[2] + p4[2]))
    jvec = cross(dxi, deta)
    jmag = norm(jvec)

    # sign (yaklaşık): quad normalini iki üçgenle belirleyip işaretle
    nref = cross(vec_sub(p2, p1), vec_sub(p3, p1))
    s = 1.0
    if dot(jvec, nref) < 0:
        s = -1.0
    signed_j = s * jmag

    return signed_j, ar, skew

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

    tri_j = []
    tri_ar = []
    tri_neg = 0

    quad_j = []
    quad_ar = []
    quad_sk = []
    quad_neg = 0

    for et, tags, ntags_flat in zip(elem_types, elem_tags, elem_node_tags):
        et = int(et)
        num_elems = len(tags)
        if num_elems == 0:
            continue

        if et in tri_types:
            # tri: köşe node'lar ilk 3
            n_tri += num_elems
            nodes_per_elem = len(ntags_flat) // num_elems
            for k in range(num_elems):
                base = k * nodes_per_elem
                n1 = int(ntags_flat[base + 0])
                n2 = int(ntags_flat[base + 1])
                n3 = int(ntags_flat[base + 2])
                p1 = tag_to_xyz[n1]; p2 = tag_to_xyz[n2]; p3 = tag_to_xyz[n3]
                sj, ar = tri_metrics(p1, p2, p3)
                tri_j.append(sj)
                tri_ar.append(ar)
                if sj < 0:
                    tri_neg += 1

        elif et in quad_types:
            # quad: köşe node'lar ilk 4
            n_quad += num_elems
            nodes_per_elem = len(ntags_flat) // num_elems
            for k in range(num_elems):
                base = k * nodes_per_elem
                n1 = int(ntags_flat[base + 0])
                n2 = int(ntags_flat[base + 1])
                n3 = int(ntags_flat[base + 2])
                n4 = int(ntags_flat[base + 3])
                p1 = tag_to_xyz[n1]; p2 = tag_to_xyz[n2]; p3 = tag_to_xyz[n3]; p4 = tag_to_xyz[n4]
                sj, ar, sk = quad_metrics(p1, p2, p3, p4)
                quad_j.append(sj)
                quad_ar.append(ar)
                quad_sk.append(sk)
                if sj < 0:
                    quad_neg += 1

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
        amin = min(arr); amax = max(arr); amean = mean(arr)
        print(f"{name}: min={amin:.6g}  mean={amean:.6g}  max={amax:.6g}")

    print("\n=== TRIANGLE METRİKLERİ ===")
    stats("Jacobian (signed ~ 2*area)", tri_j)
    stats("Aspect ratio (L^2 / (2A))", tri_ar)
    if n_tri:
        print(f"Negatif Jacobian (ters) tri adedi: {tri_neg}")

    print("\n=== QUAD METRİKLERİ ===")
    stats("Jacobian@center (signed)", quad_j)
    stats("Aspect ratio (maxEdge/minEdge)", quad_ar)
    # skewness nan olabiliyor; filtreleyelim
    quad_sk_clean = [x for x in quad_sk if not math.isnan(x)]
    stats("Skewness (max(|angle-90|)/90)", quad_sk_clean)
    if n_quad:
        print(f"Negatif Jacobian (ters) quad adedi: {quad_neg}")

    print("\nNotlar:")
    print("- Jacobian: tri için signed(2*area), quad için merkezde bilinear Jacobian.")
    print("- Skewness: 0'a yakın iyi, 1'e yaklaştıkça kötü.")
    print("- Aspect ratio tanımı burada basit/pratik tanımdır; istersen farklı tanıma göre de hesaplarız.\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanım: python mesh_quality_report.py <model.msh>")
        sys.exit(1)
    report(sys.argv[1])
