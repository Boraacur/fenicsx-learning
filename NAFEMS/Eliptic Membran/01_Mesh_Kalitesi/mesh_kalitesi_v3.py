import math
from pathlib import Path

import numpy as np
import meshio


def hypermesh_quality_from_msh(msh_path: str):
    """
    Single-input function.

    Reads a Gmsh .msh file and writes:
      1) <stem>_quality.xdmf   (tri+quad with CellData: aspect_ratio, jacobian, elem_area, elem_size, ids, flags)
      2) <stem>_triangles.xdmf (triangles only)

    Also prints:
      - 1D / 2D / 3D element counts + percentages (from all blocks in the .msh)
      - tri/quad percentages (within total tri+quad)
    """

    msh_path = str(msh_path)
    mesh = meshio.read(msh_path)
    pts = np.asarray(mesh.points, dtype=float)  # (N,3)

    eps = 1e-15

    def norm(v):
        return float(np.linalg.norm(v))

    def tri_area(p0, p1, p2):
        return 0.5 * norm(np.cross(p1 - p0, p2 - p0))

    def point_line_distance(p, a, b):
        ab = b - a
        lab = norm(ab)
        if lab < eps:
            return 0.0
        return norm(np.cross(ab, p - a)) / lab

    def corner_jacobian(p, p_prev, p_next):
        v1 = p_prev - p
        v2 = p_next - p
        l1 = norm(v1)
        l2 = norm(v2)
        if l1 < eps or l2 < eps:
            return 0.0
        s = norm(np.cross(v1, v2)) / (l1 * l2)  # sin(angle)
        return float(s)

    # -------------------------
    # 1D/2D/3D counting (ALL cell types)
    # -------------------------
    # meshio cell types mapping to topological dimension
    dim_map = {
        # 1D
        "line": 1, "line3": 1,
        # 2D
        "triangle": 2, "triangle6": 2,
        "quad": 2, "quad8": 2, "quad9": 2,
        # 3D
        "tetra": 3, "tetra10": 3,
        "hexahedron": 3, "hexahedron20": 3, "hexahedron27": 3,
        "wedge": 3, "wedge15": 3,
        "pyramid": 3, "pyramid13": 3,
    }

    n1d = n2d = n3d = 0
    unknown = []

    for blk in mesh.cells:
        ctype = blk.type
        n = int(len(blk.data))
        d = dim_map.get(ctype, None)
        if d == 1:
            n1d += n
        elif d == 2:
            n2d += n
        elif d == 3:
            n3d += n
        else:
            if n > 0:
                unknown.append((ctype, n))

    n_all = n1d + n2d + n3d
    # n_all might be 0 if all were unknown types
    # (rare for standard gmsh linear meshes)

    # -------------------------
    # Collect triangle/quad (linear) for quality
    # -------------------------
    cells_dict = {}
    for block in mesh.cells:
        cells_dict.setdefault(block.type, []).append(np.asarray(block.data, dtype=int))

    tri = np.vstack(cells_dict.get("triangle", [])) if "triangle" in cells_dict else np.zeros((0, 3), dtype=int)
    quad = np.vstack(cells_dict.get("quad", [])) if "quad" in cells_dict else np.zeros((0, 4), dtype=int)

    ntri = int(tri.shape[0])
    nquad = int(quad.shape[0])
    ntot2 = ntri + nquad
    if ntot2 == 0:
        raise ValueError("No linear 'triangle' or 'quad' elements found for quality calculation.")

    tri_pct = 100.0 * ntri / ntot2
    quad_pct = 100.0 * nquad / ntot2

    # -------------------------
    # TRI metrics
    # -------------------------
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

        # HyperMesh-style normalized triangle AR (equilateral => 1)
        if A > eps:
            ar_tri[i] = (Lmax * Lmax * math.sqrt(3.0)) / (4.0 * A)
        else:
            ar_tri[i] = 1e30

        # Corner Jacobian normalized so equilateral => 1
        j0 = corner_jacobian(p0, p2, p1)
        j1 = corner_jacobian(p1, p0, p2)
        j2 = corner_jacobian(p2, p1, p0)
        jmin = min(j0, j1, j2)
        jac_tri[i] = max(0.0, min(1.0, jmin / sin60))

    # -------------------------
    # QUAD metrics
    # -------------------------
    ar_quad = np.zeros(nquad, dtype=float)
    jac_quad = np.zeros(nquad, dtype=float)
    area_quad = np.zeros(nquad, dtype=float)
    size_quad = np.zeros(nquad, dtype=float)

    for i, (n0, n1, n2, n3) in enumerate(quad):
        p0, p1, p2, p3 = pts[n0], pts[n1], pts[n2], pts[n3]

        e0 = norm(p1 - p0)
        e1 = norm(p2 - p1)
        e2 = norm(p3 - p2)
        e3 = norm(p0 - p3)
        max_edge = max(e0, e1, e2, e3)

        # min height (min distance of opposite nodes to each edge-line)
        h01 = min(point_line_distance(p2, p0, p1), point_line_distance(p3, p0, p1))
        h12 = min(point_line_distance(p3, p1, p2), point_line_distance(p0, p1, p2))
        h23 = min(point_line_distance(p0, p2, p3), point_line_distance(p1, p2, p3))
        h30 = min(point_line_distance(p1, p3, p0), point_line_distance(p2, p3, p0))
        min_h = min(h01, h12, h23, h30)

        if min_h > eps:
            ar_quad[i] = max_edge / min_h
        else:
            ar_quad[i] = 1e30

        A = tri_area(p0, p1, p2) + tri_area(p0, p2, p3)
        area_quad[i] = A
        size_quad[i] = math.sqrt(max(A, 0.0))

        j0 = corner_jacobian(p0, p3, p1)
        j1 = corner_jacobian(p1, p0, p2)
        j2 = corner_jacobian(p2, p1, p3)
        j3 = corner_jacobian(p3, p2, p0)
        jac_quad[i] = max(0.0, min(1.0, min(j0, j1, j2, j3)))

    # -------------------------
    # IDs + flags for ParaView filtering
    # -------------------------
    tri_gid = np.arange(1, ntri + 1, dtype=np.int64)
    quad_gid = np.arange(ntri + 1, ntri + nquad + 1, dtype=np.int64)

    tri_is_tri = np.ones(ntri, dtype=np.int8)
    tri_is_quad = np.zeros(ntri, dtype=np.int8)
    quad_is_tri = np.zeros(nquad, dtype=np.int8)
    quad_is_quad = np.ones(nquad, dtype=np.int8)

    out_cells = []
    if ntri > 0:
        out_cells.append(("triangle", tri))
    if nquad > 0:
        out_cells.append(("quad", quad))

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

    out_cell_data = {
        "aspect_ratio": pack(ar_tri, ar_quad),
        "jacobian": pack(jac_tri, jac_quad),
        "elem_area": pack(area_tri, area_quad),
        "elem_size": pack(size_tri, size_quad),
        "elem_id": pack(tri_gid, quad_gid),
        "is_triangle": pack(tri_is_tri, quad_is_tri),
        "is_quad": pack(tri_is_quad, quad_is_quad),
    }

    out_mesh = meshio.Mesh(points=pts, cells=out_cells, cell_data=out_cell_data)

    p = Path(msh_path)
    out_quality = p.with_name(p.stem + "_quality.xdmf")
    meshio.write(out_quality, out_mesh)

    out_tri = None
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

    # -------------------------
    # Print summary
    # -------------------------
    print(f"[mesh-quality] file: {msh_path}")
    if n_all > 0:
        print(f"[mesh-quality] 1D elements : {n1d} ({100.0*n1d/n_all:.2f}%)")
        print(f"[mesh-quality] 2D elements : {n2d} ({100.0*n2d/n_all:.2f}%)")
        print(f"[mesh-quality] 3D elements : {n3d} ({100.0*n3d/n_all:.2f}%)")
    else:
        print("[mesh-quality] 1D/2D/3D counting: 0 (cell types may be non-standard)")

    if unknown:
        msg = ", ".join([f"{t}:{n}" for t, n in unknown])
        print(f"[mesh-quality] Unknown cell types (not counted in 1D/2D/3D): {msg}")

    print(f"[mesh-quality] triangles (quality): {ntri} ({tri_pct:.2f}%)")
    print(f"[mesh-quality] quads     (quality): {nquad} ({quad_pct:.2f}%)")
    print(f"[mesh-quality] wrote: {out_quality}")
    if out_tri is not None:
        print(f"[mesh-quality] wrote: {out_tri}")

    return {
        "msh_path": msh_path,
        "counts": {"1D": n1d, "2D": n2d, "3D": n3d, "unknown_blocks": unknown},
        "quality_counts": {"tri": ntri, "quad": nquad},
        "percentages": {
            "1D": (100.0 * n1d / n_all) if n_all else None,
            "2D": (100.0 * n2d / n_all) if n_all else None,
            "3D": (100.0 * n3d / n_all) if n_all else None,
            "tri_in_tri_quad": tri_pct,
            "quad_in_tri_quad": quad_pct,
        },
        "out_quality_xdmf": str(out_quality),
        "out_triangles_xdmf": str(out_tri) if out_tri is not None else None,
    }

hypermesh_quality_from_msh('nafem_lin01.msh')

