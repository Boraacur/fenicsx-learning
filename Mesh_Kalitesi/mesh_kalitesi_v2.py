import math
from pathlib import Path

import numpy as np
import meshio


def hypermesh_quality_from_msh(msh_path: str):
    """
    Single-input function.

    Reads a Gmsh .msh file and writes:
      1) <stem>_quality.xdmf   (tri+quad with CellData: aspect_ratio, jacobian, elem_area, elem_size, ids, flags)
      2) <stem>_triangles.xdmf (triangles only, for easy ParaView viewing)

    Also prints tri/quad percentages and returns a small stats dict.

    Metrics implemented to match common HyperMesh tutorial-style definitions:
      - Aspect ratio:
          * TRI: AR = (Lmax^2 * sqrt(3)) / (4 * Area)   -> equilateral = 1
          * QUAD: AR = max_edge / min_height, where min_height is the minimum
                  point-to-opposite-edge distance (tutorial “min normalized height” style).
      - Jacobian (normalized, 0..1 typical):
          * QUAD: min over corners of |cross(e1,e2)|/(|e1||e2|)  ( = sin(angle), square => 1 )
          * TRI : same corner formula, normalized by sin(60°) so equilateral => 1
      - Element size:
          * elem_area, and elem_size = sqrt(elem_area)
    """

    msh_path = str(msh_path)
    mesh = meshio.read(msh_path)
    pts = np.asarray(mesh.points, dtype=float)  # (N,3)

    # --- helpers ---
    eps = 1e-15

    def norm(v):
        return float(np.linalg.norm(v))

    def tri_area(p0, p1, p2):
        return 0.5 * norm(np.cross(p1 - p0, p2 - p0))

    def point_line_distance(p, a, b):
        # distance from point p to infinite line through a->b in 3D
        ab = b - a
        lab = norm(ab)
        if lab < eps:
            return 0.0
        return norm(np.cross(ab, p - a)) / lab

    def corner_jacobian(p, p_prev, p_next):
        # normalized corner quality based on sin(angle) between two adjacent edges
        v1 = p_prev - p
        v2 = p_next - p
        l1 = norm(v1)
        l2 = norm(v2)
        if l1 < eps or l2 < eps:
            return 0.0
        s = norm(np.cross(v1, v2)) / (l1 * l2)  # sin(angle) in [0,1]
        return float(s)

    # --- collect triangle / quad cells ---
    cells_dict = {}
    for block in mesh.cells:
        cells_dict.setdefault(block.type, []).append(np.asarray(block.data, dtype=int))

    tri = np.vstack(cells_dict.get("triangle", [])) if "triangle" in cells_dict else np.zeros((0, 3), dtype=int)
    quad = np.vstack(cells_dict.get("quad", [])) if "quad" in cells_dict else np.zeros((0, 4), dtype=int)

    ntri = int(tri.shape[0])
    nquad = int(quad.shape[0])
    ntot = ntri + nquad

    if ntot == 0:
        raise ValueError("No triangle or quad elements found in the .msh file.")

    tri_pct = 100.0 * ntri / ntot
    quad_pct = 100.0 * nquad / ntot

    # --- compute TRI metrics ---
    sin60 = math.sqrt(3.0) / 2.0

    ar_tri = np.zeros(ntri, dtype=float)
    jac_tri = np.zeros(ntri, dtype=float)
    area_tri = np.zeros(ntri, dtype=float)
    size_tri = np.zeros(ntri, dtype=float)

    for i, (n0, n1, n2) in enumerate(tri):
        p0, p1, p2 = pts[n0], pts[n1], pts[n2]

        a = norm(p1 - p0)
        b = norm(p2 - p1)
        c = norm(p0 - p2)
        Lmax = max(a, b, c)

        A = tri_area(p0, p1, p2)
        area_tri[i] = A
        size_tri[i] = math.sqrt(max(A, 0.0))

        # HyperMesh-style normalized triangle aspect ratio (equilateral => 1)
        if A > eps:
            ar_tri[i] = (Lmax * Lmax * math.sqrt(3.0)) / (4.0 * A)
        else:
            ar_tri[i] = 1e30

        # Corner-based Jacobian, normalized so equilateral => 1
        j0 = corner_jacobian(p0, p2, p1)
        j1 = corner_jacobian(p1, p0, p2)
        j2 = corner_jacobian(p2, p1, p0)
        jmin = min(j0, j1, j2)
        jac_tri[i] = max(0.0, min(1.0, jmin / sin60))  # normalized

    # --- compute QUAD metrics ---
    ar_quad = np.zeros(nquad, dtype=float)
    jac_quad = np.zeros(nquad, dtype=float)
    area_quad = np.zeros(nquad, dtype=float)
    size_quad = np.zeros(nquad, dtype=float)

    for i, (n0, n1, n2, n3) in enumerate(quad):
        p0, p1, p2, p3 = pts[n0], pts[n1], pts[n2], pts[n3]

        # edge lengths
        e0 = norm(p1 - p0)
        e1 = norm(p2 - p1)
        e2 = norm(p3 - p2)
        e3 = norm(p0 - p3)
        max_edge = max(e0, e1, e2, e3)

        # HyperMesh tutorial-style "min height" idea (min distance of opposite nodes to each edge line)
        h01 = min(point_line_distance(p2, p0, p1), point_line_distance(p3, p0, p1))
        h12 = min(point_line_distance(p3, p1, p2), point_line_distance(p0, p1, p2))
        h23 = min(point_line_distance(p0, p2, p3), point_line_distance(p1, p2, p3))
        h30 = min(point_line_distance(p1, p3, p0), point_line_distance(p2, p3, p0))
        min_h = min(h01, h12, h23, h30)

        if min_h > eps:
            ar_quad[i] = max_edge / min_h
        else:
            ar_quad[i] = 1e30

        # area (split into two triangles)
        A = tri_area(p0, p1, p2) + tri_area(p0, p2, p3)
        area_quad[i] = A
        size_quad[i] = math.sqrt(max(A, 0.0))

        # Corner Jacobian (square => 1). Take minimum.
        j0 = corner_jacobian(p0, p3, p1)
        j1 = corner_jacobian(p1, p0, p2)
        j2 = corner_jacobian(p2, p1, p3)
        j3 = corner_jacobian(p3, p2, p0)
        jac_quad[i] = max(0.0, min(1.0, min(j0, j1, j2, j3)))

    # --- IDs + flags for ParaView filtering ---
    # Global element id: triangles first, then quads
    tri_gid = np.arange(1, ntri + 1, dtype=np.int64)
    quad_gid = np.arange(ntri + 1, ntri + nquad + 1, dtype=np.int64)

    tri_is_tri = np.ones(ntri, dtype=np.int8)
    tri_is_quad = np.zeros(ntri, dtype=np.int8)
    quad_is_tri = np.zeros(nquad, dtype=np.int8)
    quad_is_quad = np.ones(nquad, dtype=np.int8)

    # Build meshio output with two cell blocks so ParaView can show both
    out_cells = []
    out_cell_data = {}

    # Keep original points (ParaView tolerates unused points)
    if ntri > 0:
        out_cells.append(("triangle", tri))
    if nquad > 0:
        out_cells.append(("quad", quad))

    # cell_data must be list-of-arrays aligned with out_cells blocks
    def pack(tri_arr, quad_arr):
        packs = []
        for ctype, _ in out_cells:
            if ctype == "triangle":
                packs.append(tri_arr)
            elif ctype == "quad":
                packs.append(quad_arr)
            else:
                raise RuntimeError("Unexpected cell type in out_cells.")
        return packs

    out_cell_data["aspect_ratio"] = pack(ar_tri, ar_quad)
    out_cell_data["jacobian"] = pack(jac_tri, jac_quad)
    out_cell_data["elem_area"] = pack(area_tri, area_quad)
    out_cell_data["elem_size"] = pack(size_tri, size_quad)
    out_cell_data["elem_id"] = pack(tri_gid, quad_gid)  # 1..N global ids
    out_cell_data["is_triangle"] = pack(tri_is_tri, quad_is_tri)
    out_cell_data["is_quad"] = pack(tri_is_quad, quad_is_quad)

    out_mesh = meshio.Mesh(points=pts, cells=out_cells, cell_data=out_cell_data)

    p = Path(msh_path)
    out_quality = p.with_name(p.stem + "_quality.xdmf")
    meshio.write(out_quality, out_mesh)

    # Triangles-only file (easy “show triangles in ParaView”)
    if ntri > 0:
        tri_only = meshio.Mesh(
            points=pts,
            cells=[("triangle", tri)],
            cell_data={
                "aspect_ratio": [ar_tri],
                "jacobian": [jac_tri],
                "elem_area": [area_tri],
                "elem_size": [size_tri],
                "elem_id": [tri_gid],
                "is_triangle": [tri_is_tri],
            },
        )
        out_tri = p.with_name(p.stem + "_triangles.xdmf")
        meshio.write(out_tri, tri_only)
    else:
        out_tri = None

    # --- print + return stats ---
    print(f"[mesh-quality] file: {msh_path}")
    print(f"[mesh-quality] triangles: {ntri}  ({tri_pct:.2f}%)")
    print(f"[mesh-quality] quads    : {nquad} ({quad_pct:.2f}%)")
    print(f"[mesh-quality] wrote: {out_quality}")
    if out_tri is not None:
        print(f"[mesh-quality] wrote: {out_tri}")

    stats = {
        "msh_path": msh_path,
        "ntri": ntri,
        "nquad": nquad,
        "tri_pct": tri_pct,
        "quad_pct": quad_pct,
        "out_quality_xdmf": str(out_quality),
        "out_triangles_xdmf": str(out_tri) if out_tri is not None else None,
        "aspect_ratio": {
            "tri_min": float(np.min(ar_tri)) if ntri else None,
            "tri_max": float(np.max(ar_tri)) if ntri else None,
            "quad_min": float(np.min(ar_quad)) if nquad else None,
            "quad_max": float(np.max(ar_quad)) if nquad else None,
        },
        "jacobian": {
            "tri_min": float(np.min(jac_tri)) if ntri else None,
            "tri_max": float(np.max(jac_tri)) if ntri else None,
            "quad_min": float(np.min(jac_quad)) if nquad else None,
            "quad_max": float(np.max(jac_quad)) if nquad else None,
        },
    }
    return stats
hypermesh_quality_from_msh('model.msh')