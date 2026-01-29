#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""statik_shell6dof_v10_membrane_mode.py

Purpose
-------
Fixes the persistent "two hot points" displacement spikes in purely in‑plane
NAFEMS membrane benchmarks when using a 6‑DOF Mindlin-Reissner shell model.

Root cause (most common):
  - NAFEMS LIN01/LIN02 are *membrane / plane-stress* style problems.
  - Nastran membrane elements only have in‑plane DOFs (Ux, Uy).
  - Our shell model has extra DOFs (Uz, Rx, Ry, Rz). If they are left free,
    the system can be near-singular and LU may return huge values at a couple
    of vertices (the visual "two hot spots").

This version adds an explicit, user-controlled stabilization:
  --membrane_mode : additionally clamps Uz,Rx,Ry,Rz to 0 on ALL SPC vertices.

This does NOT change the in‑plane solution for a flat plate (membrane/bending
decoupled in this formulation), but removes the spurious out‑of‑plane modes.

Inputs
------
SPC (mandatory): spc_points.csv  columns: PointIds,dofs,group
Force (optional): force_points.csv columns: PointIds,Fx,Fy,Fz,group
Pressure (optional): pressure_cells.csv columns: CellIds,p,group

Outputs
-------
XDMF with:
  - U (vector), R (vector), U_mag (scalar)
  - SPC markers, force vectors, traction cells
  - DG0 stresses + Von Mises layers

Run command (example)
---------------------
python statik_shell6dof_v10_membrane_mode.py nafem_lin01.msh \
  --spc spc_points.csv --force force_points.csv --pressure pressure_cells.csv \
  --E 210e3 --nu 0.3 --t 0.05 --out out.xdmf --membrane_mode
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import meshio
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from scipy.spatial import KDTree

from dolfinx import fem, mesh
from dolfinx.io import XDMFFile
import dolfinx.fem.petsc


# -----------------------------
# Utilities
# -----------------------------
def _parse_int_list(val: str) -> List[int]:
    s = str(val).strip()
    if not s:
        return []
    parts = [p for p in s.replace(",", " ").replace(";", " ").split() if p.strip()]
    return [int(p) for p in parts]


def _parse_dofs(dofs_str: str) -> List[int]:
    s = str(dofs_str).strip()
    if not s:
        return []
    if any(sep in s for sep in [";", ",", " "]):
        return _parse_int_list(s)
    return [int(ch) for ch in s if ch.isdigit()]


def _detect_1_based(ids: np.ndarray, n: int) -> bool:
    if ids.size == 0:
        return False
    mx = int(ids.max())
    return (mx == n) and (ids.min() >= 1)


def _read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f)]


def _safe_float(x: str, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def _collapse_scalar(fsub):
    c = fsub.collapse()
    return c[0] if isinstance(c, tuple) else c


# -----------------------------
# Mesh I/O
# -----------------------------
def read_msh_as_dolfinx(msh_path: Path, comm=MPI.COMM_WORLD) -> Tuple[mesh.Mesh, meshio.Mesh, str]:
    msh = meshio.read(str(msh_path))
    pts = msh.points
    if pts.shape[1] == 2:
        pts = np.column_stack([pts, np.zeros(len(pts))])

    cell_types = [c.type for c in msh.cells]
    has_quad = "quad" in cell_types
    has_tri = "triangle" in cell_types

    if has_quad and has_tri:
        raise ValueError(f"Mixed topology (quad+tri) not supported. Types found: {cell_types}")

    if has_quad:
        ctype = "quad"
    elif has_tri:
        ctype = "triangle"
    else:
        raise ValueError(f"No 2D cells found. Types found: {cell_types}")

    cells = None
    for c in msh.cells:
        if c.type == ctype:
            cells = c.data
            break
    assert cells is not None

    mesh2d = meshio.Mesh(points=pts, cells=[(ctype, cells)])
    xdmf_path = msh_path.with_suffix(f".{ctype}.xdmf")
    meshio.write(str(xdmf_path), mesh2d)
    with XDMFFile(comm, str(xdmf_path), "r") as xdmf:
        domain = xdmf.read_mesh(name="Grid")
    return domain, mesh2d, ctype


# -----------------------------
# CSV Readers
# -----------------------------
def read_spc_points(spc_csv: Path) -> Tuple[np.ndarray, List[List[int]]]:
    rows = _read_csv_rows(spc_csv)
    if not rows:
        raise ValueError(f"SPC file empty: {spc_csv}")

    point_ids: List[int] = []
    dofs_list: List[List[int]] = []
    for r in rows:
        if "PointIds" not in r or "dofs" not in r:
            raise ValueError("spc_points.csv columns must be: PointIds,dofs,group")
        pids = _parse_int_list(r["PointIds"])
        dofs = _parse_dofs(r["dofs"])
        if not pids or not dofs:
            continue
        for pid in pids:
            point_ids.append(pid)
            dofs_list.append(dofs)

    if not point_ids:
        raise ValueError("No valid SPC rows found.")
    return np.asarray(point_ids, dtype=np.int64), dofs_list


def read_force_points(force_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    rows = _read_csv_rows(force_csv)
    point_ids: List[int] = []
    forces: List[List[float]] = []
    for r in rows:
        if "PointIds" not in r:
            raise ValueError("force_points.csv columns must be: PointIds,Fx,Fy,Fz,group")
        pids = _parse_int_list(r["PointIds"])
        Fx = _safe_float(r.get("Fx", "0"))
        Fy = _safe_float(r.get("Fy", "0"))
        Fz = _safe_float(r.get("Fz", "0"))
        for pid in pids:
            point_ids.append(pid)
            forces.append([Fx, Fy, Fz])

    if not point_ids:
        return np.asarray([], dtype=np.int64), np.zeros((0, 3), dtype=float)
    return np.asarray(point_ids, dtype=np.int64), np.asarray(forces, dtype=float)


def read_pressure_cells(press_csv: Path) -> Tuple[np.ndarray, np.ndarray]:
    rows = _read_csv_rows(press_csv)
    cell_ids: List[int] = []
    pvals: List[float] = []
    for r in rows:
        if "CellIds" not in r:
            raise ValueError("pressure_cells.csv columns must be: CellIds,p,group")
        cids = _parse_int_list(r["CellIds"])
        val_str = ""
        for key in ["p", "pressure", "qz"]:
            if key in r and str(r[key]).strip() != "":
                val_str = r[key]
                break
        if not val_str:
            continue
        p = _safe_float(val_str)
        for cid in cids:
            cell_ids.append(cid)
            pvals.append(p)

    if not cell_ids:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=float)
    return np.asarray(cell_ids, dtype=np.int64), np.asarray(pvals, dtype=float)


# -----------------------------
# Mapping helpers
# -----------------------------
def map_pointids_to_vertices(domain: mesh.Mesh, mesh2d: meshio.Mesh, point_ids: np.ndarray) -> np.ndarray:
    if point_ids.size == 0:
        return np.asarray([], dtype=np.int64)

    pts = mesh2d.points
    one_based = _detect_1_based(point_ids, len(pts))
    idx = point_ids - 1 if one_based else point_ids
    if idx.min() < 0 or idx.max() >= len(pts):
        raise ValueError(f"PointIds out of range. Mesh points={len(pts)}")

    coords = pts[idx, :]
    X = domain.geometry.x
    kdt = KDTree(X)
    dist, vid = kdt.query(coords)
    if np.any(dist > 1e-8):
        raise ValueError(f"Max distance {dist.max()} too large in PointId mapping.")
    return np.asarray(vid, dtype=np.int64)


def map_cellids_to_cells(domain: mesh.Mesh, cell_ids: np.ndarray) -> np.ndarray:
    if cell_ids.size == 0:
        return np.asarray([], dtype=np.int64)
    ncell = domain.topology.index_map(domain.topology.dim).size_local
    one_based = _detect_1_based(cell_ids, ncell)
    idx = cell_ids - 1 if one_based else cell_ids
    if idx.min() < 0 or idx.max() >= ncell:
        raise ValueError(f"CellIds out of range. Cells={ncell}")
    return np.asarray(idx, dtype=np.int64)


def compute_cell_normals(domain: mesh.Mesh) -> np.ndarray:
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim, 0)
    c2v = domain.topology.connectivity(tdim, 0)
    ncell = domain.topology.index_map(tdim).size_local
    X = domain.geometry.x
    normals = np.zeros((ncell, 3), dtype=float)
    for c in range(ncell):
        vs = c2v.links(c)
        if len(vs) < 3:
            continue
        p0, p1, p2 = X[vs[0]], X[vs[1]], X[vs[2]]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn > 1e-14:
            normals[c, :] = n / nn
    return normals


# -----------------------------
# Main solver
# -----------------------------
def solve_shell6dof(
    msh_path: Path,
    E: float,
    nu: float,
    thick: float,
    spc_csv: Path,
    pressure_csv: Path | None,
    force_csv: Path | None,
    out_xdmf: Path,
    membrane_mode: bool,
    q_mem: int,
    q_shr: int,
    drill_scale: float,
):
    comm = MPI.COMM_WORLD
    rank = comm.rank

    domain, mesh2d, cell_type = read_msh_as_dolfinx(msh_path, comm=comm)
    tdim = domain.topology.dim
    domain.topology.create_connectivity(0, tdim)
    if rank == 0:
        print(f"[INFO] mesh: {msh_path} | cell_type={cell_type} | tdim={tdim} | gdim={domain.geometry.dim}")
        print(f"[INFO] quadrature: q_mem={q_mem}, q_shr={q_shr} | drill_scale={drill_scale}")
    # --- Integration measures (selective quadrature) ---
    # q_mem: membrane + bending + drilling terms
    # q_shr: transverse shear term (gamma)
    dx_mem = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": int(q_mem)})
    dx_shr = ufl.Measure("dx", domain=domain, metadata={"quadrature_degree": int(q_shr)})
    # Keep a default dx for the rest of the code (pressure/forces/stress projections)
    dx = dx_mem

    # --- SPC ---
    spc_pids, spc_dofs_list = read_spc_points(spc_csv)
    spc_verts = map_pointids_to_vertices(domain, mesh2d, spc_pids)

    comp2verts: Dict[int, List[int]] = {i: [] for i in range(6)}
    vert2code: Dict[int, int] = {}
    for v, dofs in zip(spc_verts, spc_dofs_list):
        v_idx = int(v)
        current_digits = set(str(vert2code.get(v_idx, "")))
        for d in dofs:
            if 1 <= d <= 6:
                comp2verts[d - 1].append(v_idx)
                current_digits.add(str(d))
        if current_digits:
            vert2code[v_idx] = int("".join(sorted(current_digits)))
    for k in comp2verts:
        comp2verts[k] = sorted(set(comp2verts[k]))

    # Membrane mode: clamp shell-only DOFs on all SPC vertices
    if membrane_mode:
        spc_all = sorted(set(int(v) for v in spc_verts.tolist()))
        for comp in [2, 3, 4, 5]:
            comp2verts[comp] = sorted(set(comp2verts[comp]).union(spc_all))
        if rank == 0:
            print("[INFO] membrane_mode=ON -> Uz,Rx,Ry,Rz clamped on all SPC vertices")

    # --- Loads ---
    has_pressure = False
    has_force = False

    pressure_cell_ids = np.asarray([], dtype=np.int64)
    pressure_vals = np.asarray([], dtype=float)
    force_pids = np.asarray([], dtype=np.int64)
    force_vals = np.zeros((0, 3), dtype=float)

    if pressure_csv and pressure_csv.exists():
        pressure_cell_ids, pressure_vals = read_pressure_cells(pressure_csv)
        if pressure_vals.size and np.any(np.abs(pressure_vals) > 0):
            has_pressure = True

    if force_csv and force_csv.exists():
        force_pids, force_vals = read_force_points(force_csv)
        if force_vals.size and np.any(np.linalg.norm(force_vals, axis=1) > 0):
            has_force = True

    if not has_pressure and not has_force:
        raise ValueError("No loads found (pressure or force).")

    # --- Function space ---
    V = fem.functionspace(domain, ("Lagrange", 1, (6,)))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    ux, uy, uz, rx, ry, rz = ufl.split(u)
    vx, vy, vz, vrx, vry, vrz = ufl.split(v)

    def grad_xy_vec2(a, b):
        ga, gb = ufl.grad(a), ufl.grad(b)
        return ufl.as_matrix([[ga[0], ga[1]], [gb[0], gb[1]]])

    def sym2(A):
        return 0.5 * (A + A.T)

    eps0 = sym2(grad_xy_vec2(ux, uy))
    eps0_t = sym2(grad_xy_vec2(vx, vy))
    kappa = sym2(grad_xy_vec2(rx, ry))
    kappa_t = sym2(grad_xy_vec2(vrx, vry))

    g_uz = ufl.grad(uz)
    gamma = ufl.as_vector([g_uz[0], g_uz[1]]) - ufl.as_vector([rx, ry])
    g_vz = ufl.grad(vz)
    gamma_t = ufl.as_vector([g_vz[0], g_vz[1]]) - ufl.as_vector([vrx, vry])

    epsv = ufl.as_vector([eps0[0, 0], eps0[1, 1], 2 * eps0[0, 1]])
    epsv_t = ufl.as_vector([eps0_t[0, 0], eps0_t[1, 1], 2 * eps0_t[0, 1]])
    kv = ufl.as_vector([kappa[0, 0], kappa[1, 1], 2 * kappa[0, 1]])
    kv_t = ufl.as_vector([kappa_t[0, 0], kappa_t[1, 1], 2 * kappa_t[0, 1]])

    C0 = E / (1.0 - nu**2)
    A_mat = (C0 * thick) * ufl.as_matrix(
        [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1 - nu) / 2]]
    )
    D_mat = (C0 * thick**3 / 12.0) * ufl.as_matrix(
        [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1 - nu) / 2]]
    )
    G = E / (2.0 * (1.0 + nu))
    k_s = 5.0 / 6.0
    As_mat = (k_s * G * thick) * ufl.as_matrix([[1.0, 0.0], [0.0, 1.0]])
    drill_alpha = PETSc.ScalarType(float(drill_scale) * C0 * thick)

    a_form = (
        ufl.dot(A_mat * epsv, epsv_t)
        + ufl.dot(D_mat * kv, kv_t)
        + drill_alpha * rz * vrz
    ) * dx_mem + (
        ufl.dot(As_mat * gamma, gamma_t)
    ) * dx_shr

    # --- Pressure traction ---
    Wt = fem.functionspace(domain, ("DG", 0, (3,)))
    traction_cell = fem.Function(Wt, name="Traction_cell")
    traction_cell.x.array[:] = 0.0
    W0 = fem.functionspace(domain, ("DG", 0))
    Pressure_mag_cell = fem.Function(W0, name="Pressure_Mag")
    Pressure_mag_cell.x.array[:] = 0.0

    if has_pressure:
        cids = map_cellids_to_cells(domain, pressure_cell_ids)
        normals = compute_cell_normals(domain)
        arr_t = traction_cell.x.array.reshape((-1, 3))
        arr_p = Pressure_mag_cell.x.array
        for cid, p in zip(cids, pressure_vals):
            idx = int(cid)
            arr_t[idx, :] += float(p) * normals[idx, :]
            arr_p[idx] += float(p)
        if rank == 0:
            print(f"[INFO] pressure: cells={len(cids)}")

    vt = ufl.as_vector([vx, vy, vz])
    L_form = ufl.dot(vt, traction_cell) * dx

    # --- BCs ---
    bcs: List[fem.DirichletBC] = []
    for comp in range(6):
        verts = comp2verts[comp]
        if not verts:
            continue
        dofs = fem.locate_dofs_topological(V.sub(comp), 0, np.asarray(verts, dtype=np.int32))
        bcs.append(fem.dirichletbc(PETSc.ScalarType(0.0), dofs, V.sub(comp)))
    if not bcs:
        raise ValueError("No BCs created.")

    # --- Assemble ---
    A = dolfinx.fem.petsc.assemble_matrix(fem.form(a_form), bcs=bcs)
    A.assemblyBegin(); A.assemblyEnd()
    b = dolfinx.fem.petsc.assemble_vector(fem.form(L_form))
    dolfinx.fem.petsc.apply_lifting(b, [fem.form(a_form)], bcs=[bcs])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    dolfinx.fem.petsc.set_bc(b, bcs)

    # --- Point forces ---
    V_vec_nodal = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    Force_vec_nodal = fem.Function(V_vec_nodal, name="Force_vec_nodal")
    Force_vec_nodal.x.array[:] = 0.0

    if has_force:
        force_verts = map_pointids_to_vertices(domain, mesh2d, force_pids)
        Facc: Dict[int, np.ndarray] = {}
        for vtx, fvec in zip(force_verts, force_vals):
            vtx = int(vtx)
            if vtx not in Facc:
                Facc[vtx] = np.zeros(3, dtype=float)
            Facc[vtx] += fvec
        for vtx, fvec in Facc.items():
            varr = np.asarray([vtx], dtype=np.int32)
            for i in range(3):
                dofs = fem.locate_dofs_topological(V.sub(i), 0, varr)
                if len(dofs) > 0:
                    b.setValue(int(dofs[0]), PETSc.ScalarType(fvec[i]), addv=PETSc.InsertMode.ADD_VALUES)
        b.assemblyBegin(); b.assemblyEnd()
        # IMPORTANT:
        # We applied set_bc(b, bcs) BEFORE adding point forces.
        # Adding values afterwards can re-introduce non-zero RHS entries on
        # constrained DOFs, which breaks the constraints and often shows up
        # as a couple of "blown" points in U_mag.
        # So enforce BCs again after inserting point forces.
        b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        dolfinx.fem.petsc.set_bc(b, bcs)
        if rank == 0:
            print(f"[INFO] point forces: vertices={len(Facc)}")

    # --- Solve ---
    ur = fem.Function(V, name="UR")
    ksp = PETSc.KSP().create(comm)
    ksp.setOperators(A)
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.setFromOptions()
    x = ur.x.petsc_vec
    x.set(0.0)
    ksp.solve(b, x)
    x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

    # --- Safe outputs (avoid Expression) ---
    ux_f = _collapse_scalar(ur.sub(0)); ux_f.name = "Ux"
    uy_f = _collapse_scalar(ur.sub(1)); uy_f.name = "Uy"
    uz_f = _collapse_scalar(ur.sub(2)); uz_f.name = "Uz"
    rx_f = _collapse_scalar(ur.sub(3)); rx_f.name = "Rx"
    ry_f = _collapse_scalar(ur.sub(4)); ry_f.name = "Ry"
    rz_f = _collapse_scalar(ur.sub(5)); rz_f.name = "Rz"

    VU = fem.functionspace(domain, ("Lagrange", 1, (3,)))
    U_out = fem.Function(VU, name="U")
    R_out = fem.Function(VU, name="R")
    # component-wise copy via scalar arrays (safe across versions)
    U_out.x.array[0::3] = ux_f.x.array
    U_out.x.array[1::3] = uy_f.x.array
    U_out.x.array[2::3] = uz_f.x.array
    R_out.x.array[0::3] = rx_f.x.array
    R_out.x.array[1::3] = ry_f.x.array
    R_out.x.array[2::3] = rz_f.x.array
    U_out.x.scatter_forward(); R_out.x.scatter_forward()

    U_mag = fem.Function(ux_f.function_space, name="U_mag")
    U_mag.x.array[:] = np.sqrt(ux_f.x.array**2 + uy_f.x.array**2 + uz_f.x.array**2)
    U_mag.x.scatter_forward()

    # --- Visual SPC markers ---
    V_scalar = fem.functionspace(domain, ("Lagrange", 1))
    SPC_pts = fem.Function(V_scalar, name="SPC_pts")
    SPC_dofs_code = fem.Function(V_scalar, name="SPC_dofs_code")
    SPC_pts.x.array[:] = 0.0
    SPC_dofs_code.x.array[:] = 0.0
    for v_idx, code in vert2code.items():
        d = fem.locate_dofs_topological(V_scalar, 0, np.array([v_idx], dtype=np.int32))
        if len(d) > 0:
            SPC_pts.x.array[d[0]] = 1.0
            SPC_dofs_code.x.array[d[0]] = float(code)
    SPC_pts.x.scatter_forward(); SPC_dofs_code.x.scatter_forward()

    traction_cell.x.scatter_forward(); Pressure_mag_cell.x.scatter_forward(); Force_vec_nodal.x.scatter_forward()

    # --- DG0 stresses (von mises + components) ---
    V0 = fem.functionspace(domain, ("DG", 0))
    s_trial = ufl.TrialFunction(V0)
    s_test = ufl.TestFunction(V0)
    M0 = dolfinx.fem.petsc.assemble_matrix(fem.form(s_trial * s_test * dx))
    M0.assemblyBegin(); M0.assemblyEnd()
    diag0 = M0.getDiagonal().getArray(readonly=True).copy()

    def project_dg0(expr, name: str):
        L = fem.form(expr * s_test * dx)
        b0 = dolfinx.fem.petsc.assemble_vector(L)
        b0.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        f = fem.Function(V0, name=name)
        f.x.array[:] = b0.getArray(readonly=True) / diag0
        f.x.scatter_forward()
        return f

    def sym2(A):
        return 0.5 * (A + A.T)

    def grad_xy_vec2(a, b):
        ga, gb = ufl.grad(a), ufl.grad(b)
        return ufl.as_matrix([[ga[0], ga[1]], [gb[0], gb[1]]])

    eps0_s = sym2(grad_xy_vec2(ur[0], ur[1]))
    kappa_s = sym2(grad_xy_vec2(ur[3], ur[4]))
    g_uz_s = ufl.grad(ur[2])
    gamma_s = ufl.as_vector([g_uz_s[0], g_uz_s[1]]) - ufl.as_vector([ur[3], ur[4]])

    exx0, eyy0, gxy0 = eps0_s[0, 0], eps0_s[1, 1], 2 * eps0_s[0, 1]
    kxx, kyy, kxy = kappa_s[0, 0], kappa_s[1, 1], 2 * kappa_s[0, 1]
    gxz, gyz = gamma_s[0], gamma_s[1]

    C11, C12, C66 = E / (1 - nu**2), nu * E / (1 - nu**2), (E / (2 * (1 + nu)))

    def get_stress(z):
        ex, ey, gxy = exx0 + z * kxx, eyy0 + z * kyy, gxy0 + z * kxy
        return (C11 * ex + C12 * ey, C12 * ex + C11 * ey, 0.0, C66 * gxy, k_s * (E / (2 * (1 + nu))) * gyz, k_s * (E / (2 * (1 + nu))) * gxz)

    def von_mises(s_tuple):
        sxx, syy, szz, sxy, syz, sxz = s_tuple
        return ufl.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (sxy**2 + syz**2 + sxz**2))

    s_mid = get_stress(0.0)
    s_z1 = get_stress(thick / 2)
    s_z2 = get_stress(-thick / 2)

    stress_funcs: List[fem.Function] = []
    for tag, st in [("MID", s_mid), ("Z1", s_z1), ("Z2", s_z2)]:
        stress_funcs.append(project_dg0(von_mises(st), f"VM_{tag}"))
        for nm, val in zip(["SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX"], st):
            if isinstance(val, float) and val == 0.0:
                f0 = fem.Function(V0, name=f"{nm}_{tag}")
                f0.x.array[:] = 0.0
                f0.x.scatter_forward()
                stress_funcs.append(f0)
            else:
                stress_funcs.append(project_dg0(val, f"{nm}_{tag}"))
    # VM max (Z1 vs Z2)
    vm_z1 = next(f for f in stress_funcs if f.name == "VM_Z1")
    vm_z2 = next(f for f in stress_funcs if f.name == "VM_Z2")
    vm_max = fem.Function(V0, name="VM_MAX")
    vm_max.x.array[:] = np.maximum(vm_z1.x.array, vm_z2.x.array)
    vm_max.x.scatter_forward()
    stress_funcs.append(vm_max)

    # --- Write XDMF ---
    out_xdmf.parent.mkdir(parents=True, exist_ok=True)
    with XDMFFile(comm, str(out_xdmf), "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_function(U_out)
        xdmf.write_function(R_out)
        xdmf.write_function(U_mag)
        # components
        xdmf.write_function(ux_f)
        xdmf.write_function(uy_f)
        xdmf.write_function(uz_f)
        xdmf.write_function(rx_f)
        xdmf.write_function(ry_f)
        xdmf.write_function(rz_f)
        xdmf.write_function(SPC_pts)
        xdmf.write_function(SPC_dofs_code)
        xdmf.write_function(Force_vec_nodal)
        xdmf.write_function(traction_cell)
        xdmf.write_function(Pressure_mag_cell)
        for f in stress_funcs:
            xdmf.write_function(f)
    if rank == 0:
        print(f"[OK] wrote: {out_xdmf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh", nargs="?", default="deneme_v2.msh")
    ap.add_argument("--E", type=float, default=210e3)
    ap.add_argument("--nu", type=float, default=0.30)
    ap.add_argument("--t", type=float, default=0.05)
    ap.add_argument("--q_mem", type=int, default=3,
                    help="Quadrature degree for membrane+bending+drilling terms (default: 3)")
    ap.add_argument("--q_shr", type=int, default=1,
                    help="Quadrature degree for shear (gamma) term (default: 1). Lower values mimic selective reduced integration")
    ap.add_argument("--drill_scale", type=float, default=1e-6,
                    help="Drilling stabilization scale: drill_alpha = drill_scale*C0*t (default: 1e-6)")
    ap.add_argument("--spc", default="spc_points.csv")
    ap.add_argument("--pressure", default="pressure_cells.csv")
    ap.add_argument("--force", default="force_points.csv")
    ap.add_argument("--out", default="results_shell6dof_v10.xdmf")
    ap.add_argument("--membrane_mode", action="store_true", help="Clamp Uz,Rx,Ry,Rz on all SPC vertices (recommended for NAFEMS membrane LIN01/LIN02)")
    args = ap.parse_args()

    msh_path = Path(args.mesh).resolve()
    spc_csv = Path(args.spc).resolve()
    pressure_csv = Path(args.pressure).resolve() if args.pressure else None
    if pressure_csv is not None and (not pressure_csv.exists()):
        pressure_csv = None
    force_csv = Path(args.force).resolve() if args.force else None
    if force_csv is not None and (not force_csv.exists()):
        force_csv = None

    solve_shell6dof(
        msh_path=msh_path,
        E=args.E,
        nu=args.nu,
        thick=args.t,
        spc_csv=spc_csv,
        pressure_csv=pressure_csv,
        force_csv=force_csv,
        out_xdmf=Path(args.out),
        membrane_mode=args.membrane_mode,
        q_mem=args.q_mem,
        q_shr=args.q_shr,
        drill_scale=args.drill_scale,
    )


if __name__ == "__main__":
    main()

# CMD example:
# python statik_shell6dof_v10_membrane_mode_bcfix.py "nafem_lin01.msh" --spc spc_points.csv --force force_points.csv --pressure pressure_cells.csv --out out.xdmf --membrane_mode

# python3 statik_shell6dof_v6.py nafem_lin01.msh --E 210e9 --nu 0.30 --t 0.1 --spc spc_points.csv --force force_points.csv --out results_tuned.xdmf --q_mem 3 --q_shr 1 --drill_scale 1e-8
