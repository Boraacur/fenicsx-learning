# statik_shell6dof_v1.py
# ------------------------------------------------------------
# 2D QUAD (surface) shell solver with 6 DOF per node (Ux,Uy,Uz,Rx,Ry,Rz)
# - Keeps the CSV workflow style of statik_v8.py
# - Pressure is a scalar magnitude p applied along EACH ELEMENT normal: t = p * n
# - Optional nodal point forces from force_points.csv: Fx,Fy,Fz
#
# Notes:
# - This is a flat Mindlin-Reissner (FSDT) shell on a 2D parametric mesh (x,y).
# - Drilling rotation Rz is stabilized with a small penalty (common in shell FE).
# - The mesh is still 2D (tdim=2). We DO NOT require any 3D volume elements.
#
# CSV formats:
#   spc_points.csv: PointIds,dofs,group    (dofs is like 123456 or 3 or 45 etc.)
#   pressure_cells.csv: CellIds,p,group    (p in N/m^2, sign follows element normal)
#   force_points.csv: PointIds,Fx,Fy,Fz,group   (N)
#
# ------------------------------------------------------------

import csv
from pathlib import Path

import numpy as np
import ufl
import basix
import meshio
from scipy.spatial import KDTree

from mpi4py import MPI
from petsc4py import PETSc

from dolfinx.io import XDMFFile
from dolfinx import fem


def _interp_points(V):
    """Compatibility: dolfinx versions expose interpolation_points as property or method."""
    ip = V.element.interpolation_points
    return ip() if callable(ip) else ip


import dolfinx.fem.petsc
from dolfinx.geometry import bb_tree, compute_collisions_points, compute_colliding_cells

# ------------------------------------------------------------
# DEFAULT PATHS (edit as you like)
# ------------------------------------------------------------
MESH_MSH = "/workspaces/fenicsx-learning/NAFEMS/deneme_v2.msh"
MESH_XDMF = "/workspaces/fenicsx-learning/NAFEMS/deneme_v2.xdmf"

SCRIPT_DIR = Path(__file__).resolve().parent
SPC_CSV = SCRIPT_DIR / "spc_points.csv"
PRESSURE_CSV = SCRIPT_DIR / "pressure_cells.csv"
FORCE_CSV = SCRIPT_DIR / "force_points.csv"


def _safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return float(default)


def _compute_quad_normal(points3d: np.ndarray) -> np.ndarray:
    """
    points3d: (4,3) quad node coordinates in 3D
    returns unit normal (3,)
    """
    # Use two diagonals to reduce sensitivity
    v1 = points3d[1] - points3d[0]
    v2 = points3d[3] - points3d[0]
    n = np.cross(v1, v2)
    nn = np.linalg.norm(n)
    if nn < 1e-14:
        # fallback: 0-1-2
        v2b = points3d[2] - points3d[0]
        n = np.cross(v1, v2b)
        nn = np.linalg.norm(n)
    if nn < 1e-14:
        return np.array([0.0, 0.0, 1.0], dtype=float)
    return n / nn


def solve_shell6dof(
    *,
    E: float,
    nu: float,
    thick: float,
    mesh_msh: str = MESH_MSH,
    mesh_xdmf: str = MESH_XDMF,
    spc_csv: str | Path = SPC_CSV,
    pressure_csv: str | Path = PRESSURE_CSV,
    force_csv: str | Path = FORCE_CSV,
    results_xdmf: str = "shell6dof_results.xdmf",
    drilling_alpha_scale: float = 1e-3,
):
    """
    Flat Mindlin-Reissner shell (FSDT) on a 2D quad mesh.

    DOFs per node:
      1 Ux, 2 Uy, 3 Uz, 4 Rx, 5 Ry, 6 Rz
    """
    spc_csv = Path(spc_csv)
    pressure_csv = Path(pressure_csv)
    force_csv = Path(force_csv)

    # ------------------------------------------------------------
    # READ MESH (keep original Gmsh points for normals + csv mapping)
    # ------------------------------------------------------------
    msh = meshio.read(mesh_msh)

    quad_cells = [c.data for c in msh.cells if c.type in ("quad", "quadrilateral")]
    if len(quad_cells) == 0:
        present = sorted(set(c.type for c in msh.cells))
        raise ValueError(
            "Mesh içinde quad (quadrilateral) hücre bulunamadı!\n"
            f"Bulunan hücre tipleri: {present}"
        )

    gmsh_cells = quad_cells[0]
    gmsh_points3d = np.asarray(msh.points, dtype=float)

    # Write computational mesh as 2D (x,y). (We keep 3D points in memory for normals.)
    meshio.write(mesh_xdmf, meshio.Mesh(points=gmsh_points3d[:, :2], cells={"quad": gmsh_cells}))

    with XDMFFile(MPI.COMM_WORLD, mesh_xdmf, "r") as xdmf:
        domain = xdmf.read_mesh(name="Grid")

    tdim = domain.topology.dim
    domain.topology.create_connectivity(0, tdim)

    # KDTree for mapping Gmsh point id -> FEniCS vertex id
    fenics_tree = KDTree(domain.geometry.x[:, :2])

    # ------------------------------------------------------------
    # MATERIAL / CONSTANTS
    # ------------------------------------------------------------
    E0 = fem.Constant(domain, PETSc.ScalarType(E))
    nu0 = fem.Constant(domain, PETSc.ScalarType(nu))
    t0 = fem.Constant(domain, PETSc.ScalarType(thick))

    G = E0 / (2.0 * (1.0 + nu0))
    kappa_s = fem.Constant(domain, PETSc.ScalarType(5.0 / 6.0))

    # Plane-stress constitutive in Voigt with gamma_xy
    C = (E0 / (1.0 - nu0**2)) * ufl.as_matrix(
        [
            [1.0, nu0, 0.0],
            [nu0, 1.0, 0.0],
            [0.0, 0.0, (1.0 - nu0) / 2.0],
        ]
    )

    # ------------------------------------------------------------
    # FUNCTION SPACE (U: 3 trans, R: 3 rot)  => 6 DOF
    # ------------------------------------------------------------
    Ue = basix.ufl.element("Lagrange", domain.basix_cell(), 2, shape=(3,))
    Re = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(3,))
    V = fem.functionspace(domain, basix.ufl.mixed_element([Ue, Re]))

    x = ufl.SpatialCoordinate(domain)

    ur = fem.Function(V, name="UR")
    v = ufl.TestFunction(V)
    du = ufl.TrialFunction(V)
    (u, r) = ufl.split(ur)
    (v_u, v_r) = ufl.split(v)
    (du_u, du_r) = ufl.split(du)

    dx = ufl.Measure("dx", domain=domain)

    # ------------------------------------------------------------
    # KINEMATICS (flat shell in x-y parametric plane)
    # u = (u0, v0, w0), r = (rx, ry, rz)
    # ------------------------------------------------------------
    def voigt_eps(uvec):
        # membrane strains: eps_xx, eps_yy, gamma_xy
        exx = uvec[0].dx(0)
        eyy = uvec[1].dx(1)
        gxy = uvec[0].dx(1) + uvec[1].dx(0)
        return ufl.as_vector([exx, eyy, gxy])

    def voigt_kappa(rvec):
        # bending curvatures from rotations rx, ry (ignore rz physically)
        kxx = rvec[0].dx(0)
        kyy = rvec[1].dx(1)
        kxy = rvec[0].dx(1) + rvec[1].dx(0)
        return ufl.as_vector([kxx, kyy, kxy])

    def shear_gamma(uvec, rvec):
        # transverse shear: (dw/dx - rx, dw/dy - ry)
        gx = uvec[2].dx(0) - rvec[0]
        gy = uvec[2].dx(1) - rvec[1]
        return ufl.as_vector([gx, gy])

    # drilling stabilization: rz - omega_z(u)
    def drill(uvec, rvec):
        omega = 0.5 * (uvec[1].dx(0) - uvec[0].dx(1))
        return rvec[2] - omega

    eps_t = voigt_eps(du_u)
    eps_v = voigt_eps(v_u)
    kap_t = voigt_kappa(du_r)
    kap_v = voigt_kappa(v_r)
    gam_t = shear_gamma(du_u, du_r)
    gam_v = shear_gamma(v_u, v_r)
    dr_t = drill(du_u, du_r)
    dr_v = drill(v_u, v_r)

    # Energies:
    # membrane: t * eps^T C eps
    # bending: (t^3/12) * kappa^T C kappa
    # shear: kappa_s * G * t * (gx^2 + gy^2)
    # drilling: alpha * (dr)^2
    a_mem = t0 * ufl.dot(eps_v, C * eps_t)
    a_ben = (t0**3 / 12.0) * ufl.dot(kap_v, C * kap_t)
    a_shr = kappa_s * G * t0 * ufl.dot(gam_v, gam_t)

    alpha = drilling_alpha_scale * E0 * t0
    a_drl = alpha * (dr_v * dr_t)

    a = (a_mem + a_ben + a_shr + a_drl) * dx

    # ------------------------------------------------------------
    # LOADS: pressure along element normal (DG0 traction), plus point forces
    # ------------------------------------------------------------
    # DG0 traction per cell
    Q0v = fem.functionspace(domain, ("DG", 0, (3,)))
    traction_cell = fem.Function(Q0v, name="Traction_cell")
    traction_cell.x.array[:] = 0.0

    # also store pressure magnitude for inspection
    Q0 = fem.functionspace(domain, ("DG", 0))
    p_cell = fem.Function(Q0, name="p_cell")
    p_cell.x.array[:] = 0.0

    # mapping helper: gmsh cell centroid -> fenics cell id
    tree = bb_tree(domain, domain.topology.dim)

    # counters to allow optional loads
    n_pressure_applied = 0
    n_force_applied = 0

    if pressure_csv.exists():
        with open(pressure_csv, "r", encoding="utf-8-sig", newline="") as fcsv:
            reader = csv.DictReader(fcsv)
            for row in reader:
                gmsh_cid = int(row["CellIds"])
                p = _safe_float(row.get("p", row.get("pressure", row.get("qz", 0.0))), 0.0)

                if abs(p) < 1e-30:
                    continue

                if gmsh_cid < 0 or gmsh_cid >= len(gmsh_cells):
                    continue

                # centroid in original coords, then use x,y for fenics search
                node_ids = gmsh_cells[gmsh_cid]
                pts3 = gmsh_points3d[node_ids]
                center = np.mean(pts3, axis=0)

                # find fenics cell
                pt = np.zeros(3)
                pt[0] = center[0]
                pt[1] = center[1]
                # z ignored by computational mesh but geometry search accepts 3D point anyway
                cell_candidates = compute_collisions_points(tree, pt.reshape(1, 3))
                colliding = compute_colliding_cells(domain, cell_candidates, pt.reshape(1, 3))
                found = colliding.links(0)
                if len(found) == 0:
                    continue
                fenics_cid = int(found[0])

                n = _compute_quad_normal(pts3)
                tvec = p * n

                # write
                if 0 <= fenics_cid < p_cell.x.array.size:
                    p_cell.x.array[fenics_cid] = p
                if 0 <= fenics_cid < traction_cell.x.array.reshape((-1, 3)).shape[0]:
                    traction_cell.x.array.reshape((-1, 3))[fenics_cid, :] = tvec
                    n_pressure_applied += 1
    else:
        # pressure optional: if file missing, distributed load remains zero
        pass

    # Weak load term (distributed traction)
    L_form = ufl.dot(traction_cell, v_u) * dx

    # Assemble RHS vector from distributed load
    L = fem.form(L_form)
    b = fem.petsc.assemble_vector(L)

    # ------------------------------------------------------------
    # POINT FORCES (optional)
    # ------------------------------------------------------------
    # add to RHS at displacement DOFs
    force_marks = None
    if force_csv.exists():
        Vout = fem.functionspace(domain, ("Lagrange", 1))
        force_marks = fem.Function(Vout, name="FORCE_pts")
        force_marks.x.array[:] = 0.0

        with open(force_csv, "r", encoding="utf-8-sig", newline="") as fcsv:
            reader = csv.DictReader(fcsv)
            for row in reader:
                gmsh_pid = int(row["PointIds"])
                Fx = _safe_float(row.get("Fx", 0.0), 0.0)
                Fy = _safe_float(row.get("Fy", 0.0), 0.0)
                Fz = _safe_float(row.get("Fz", 0.0), 0.0)

                if gmsh_pid < 0 or gmsh_pid >= gmsh_points3d.shape[0]:
                    continue
                target = gmsh_points3d[gmsh_pid]
                dist, fenics_vid = fenics_tree.query(target[:2])
                fenics_vid = int(fenics_vid)

                if (abs(Fx) + abs(Fy) + abs(Fz)) > 1e-30:
                    n_force_applied += 1

                # mark
                vd = fem.locate_dofs_topological(Vout, 0, np.array([fenics_vid], dtype=np.int32))
                if len(vd) > 0:
                    force_marks.x.array[int(vd[0])] = 1.0

                # add nodal forces to b
                for comp, val in enumerate([Fx, Fy, Fz]):
                    if abs(val) < 1e-30:
                        continue
                    dofs = fem.locate_dofs_topological(V.sub(0).sub(comp), 0, np.array([fenics_vid], dtype=np.int32))
                    for d in dofs:
                        b.setValue(int(d), PETSc.ScalarType(val), addv=PETSc.InsertMode.ADD_VALUES)

        b.assemblyBegin(); b.assemblyEnd()

    # ------------------------------------------------------------
    # OPTIONAL LOADS POLICY
    # - SPC is mandatory
    # - At least one of {pressure, force} must be present with a non-zero entry
    # ------------------------------------------------------------
    if (n_pressure_applied == 0) and (n_force_applied == 0):
        raise ValueError(
            "Yük bulunamadı: pressure_cells.csv ve force_points.csv opsiyonel ama ikisinden en az biri "
            "içinde (non-zero) yük olmalı. (SPC zorunlu.)"
        )

    # ------------------------------------------------------------
    # DIRICHLET BC from spc_points.csv
    # ------------------------------------------------------------
    if not spc_csv.exists():
        raise FileNotFoundError(f"SPC CSV bulunamadı: {spc_csv}")

    bc_dofs_by_sub = {1: [], 2: [], 3: [], 4: [], 5: [], 6: []}
    fenics_spc_verts = []
    spc_digits_by_vert = {}

    with open(spc_csv, "r", encoding="utf-8-sig", newline="") as fcsv:
        reader = csv.DictReader(fcsv)
        for row in reader:
            gmsh_pid = int(row["PointIds"])
            dofstr = str(row["dofs"]).strip()

            if gmsh_pid < 0 or gmsh_pid >= gmsh_points3d.shape[0]:
                continue

            target = gmsh_points3d[gmsh_pid]
            dist, fenics_vid = fenics_tree.query(target[:2])
            fenics_vid = int(fenics_vid)

            fenics_spc_verts.append(fenics_vid)
            digits = set([c for c in dofstr if c.isdigit()])
            spc_digits_by_vert.setdefault(fenics_vid, set()).update(digits)

            # 1..3 => displacement
            if "1" in digits:
                bc_dofs_by_sub[1].extend(
                    fem.locate_dofs_topological(V.sub(0).sub(0), 0, np.array([fenics_vid], dtype=np.int32)).tolist()
                )
            if "2" in digits:
                bc_dofs_by_sub[2].extend(
                    fem.locate_dofs_topological(V.sub(0).sub(1), 0, np.array([fenics_vid], dtype=np.int32)).tolist()
                )
            if "3" in digits:
                bc_dofs_by_sub[3].extend(
                    fem.locate_dofs_topological(V.sub(0).sub(2), 0, np.array([fenics_vid], dtype=np.int32)).tolist()
                )
            # 4..6 => rotations
            if "4" in digits:
                bc_dofs_by_sub[4].extend(
                    fem.locate_dofs_topological(V.sub(1).sub(0), 0, np.array([fenics_vid], dtype=np.int32)).tolist()
                )
            if "5" in digits:
                bc_dofs_by_sub[5].extend(
                    fem.locate_dofs_topological(V.sub(1).sub(1), 0, np.array([fenics_vid], dtype=np.int32)).tolist()
                )
            if "6" in digits:
                bc_dofs_by_sub[6].extend(
                    fem.locate_dofs_topological(V.sub(1).sub(2), 0, np.array([fenics_vid], dtype=np.int32)).tolist()
                )

    z0 = PETSc.ScalarType(0.0)
    bcs = []
    # displacement bc
    for d in (1, 2, 3):
        dofs = bc_dofs_by_sub[d]
        if dofs:
            bcs.append(fem.dirichletbc(z0, np.unique(np.array(dofs, dtype=np.int32)), V.sub(0).sub(d - 1)))
    # rotation bc
    for d, comp in [(4, 0), (5, 1), (6, 2)]:
        dofs = bc_dofs_by_sub[d]
        if dofs:
            bcs.append(fem.dirichletbc(z0, np.unique(np.array(dofs, dtype=np.int32)), V.sub(1).sub(comp)))

    if len(bcs) == 0:
        raise ValueError("SPC CSV okundu ama hiç BC üretilemedi (dofs kolonunu kontrol et).")

    # ------------------------------------------------------------
    # ASSEMBLE & SOLVE (manual because of point loads)
    # ------------------------------------------------------------
    A = fem.petsc.assemble_matrix(fem.form(a), bcs=bcs)
    A.assemblyBegin(); A.assemblyEnd()

    # apply lifting and bc to RHS
    fem.petsc.apply_lifting(b, [fem.form(a)], [bcs])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD, mode=PETSc.ScatterMode.REVERSE)
    fem.petsc.set_bc(b, bcs)

    # Solve
    ksp = PETSc.KSP().create(domain.comm)
    ksp.setOperators(A)
    ksp.setType("preonly")
    pc = ksp.getPC()
    pc.setType("lu")
    ksp.setFromOptions()

    x = ur.x.petsc_vec
    x.set(0)
    ksp.solve(b, x)
    x.ghostUpdate(addv=PETSc.InsertMode.INSERT, mode=PETSc.ScatterMode.FORWARD)

    # ------------------------------------------------------------
    # OUTPUT (XDMF)
    # ------------------------------------------------------------
    # Displacement and rotation components for easy ParaView browsing
    u_sol = ur.sub(0).collapse()  # CG2 vec3
    r_sol = ur.sub(1).collapse()  # CG1 vec3

    # Interpolate to CG1 vector for lighter output
    Ue1 = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(3,))
    Vvec1 = fem.functionspace(domain, Ue1)

    U_out = fem.Function(Vvec1, name="U")
    U_out.interpolate(u_sol)

    R_out = fem.Function(Vvec1, name="R")
    R_out.interpolate(r_sol)

    Vout = fem.functionspace(domain, ("Lagrange", 1))
    U_mag = fem.Function(Vout, name="U_mag")
    # dolfinx: Function.interpolate(...) UFL ifadesini direkt kabul etmez.
    # UFL ifadesini Expression'a çevirip o şekilde interpolate et.
    expr_Umag = fem.Expression(
        ufl.sqrt(ufl.dot(U_out, U_out)),
        _interp_points(Vout),
    )
    U_mag.interpolate(expr_Umag)

    # SPC marks
    SPC_pts = fem.Function(Vout, name="SPC_pts")
    SPC_pts.x.array[:] = 0.0
    spc_verts = np.array(sorted(set(fenics_spc_verts)), dtype=np.int32)
    if spc_verts.size > 0:
        vd = fem.locate_dofs_topological(Vout, 0, spc_verts)
        SPC_pts.x.array[vd] = 1.0

    SPC_dofs_code = fem.Function(Vout, name="SPC_dofs_code")
    SPC_dofs_code.x.array[:] = 0.0
    for vtx in spc_verts.tolist():
        digits = spc_digits_by_vert.get(int(vtx), set())
        code = int("".join(sorted([d for d in digits if d.isdigit()]))) if digits else 0
        vd = fem.locate_dofs_topological(Vout, 0, np.array([int(vtx)], dtype=np.int32))
        if len(vd) > 0:
            SPC_dofs_code.x.array[int(vd[0])] = code


    # ------------------------------------------------------------
    # STRES ÇIKTILARI (Shell/FSDT) - katmanlar: MID, Z1(+t/2), Z2(-t/2), MAX(|Z1| vs |Z2|)
    # Notlar:
    # - Bu 2D shell teorisidir (plane-stress). Sigma_zz = 0 varsayılır.
    # - Tau_xz ve Tau_yz, FSDT'den (shear) yaklaşık olarak sabit alınır.
    # - "Max principal" burada 2D principal (sigma1/sigma2) + 0 ile kıyaslanarak verilir.
    # ------------------------------------------------------------
    DG0_6 = fem.functionspace(domain, ("DG", 0, (6,)))  # [XX,YY,ZZ,XY,YZ,ZX]
    DG0_1 = fem.functionspace(domain, ("DG", 0))

    def _stress6_from_voigt(sig_voigt, tau_xz, tau_yz):
        sxx = sig_voigt[0]
        syy = sig_voigt[1]
        sxy = sig_voigt[2]
        szz = PETSc.ScalarType(0.0)  # plane-stress assumption
        # order: XX,YY,ZZ,XY,YZ,ZX
        return ufl.as_vector([sxx, syy, szz, sxy, tau_yz, tau_xz])

    def _von_mises_3d(s6):
        sxx, syy, szz, sxy, syz, sxz = s6[0], s6[1], s6[2], s6[3], s6[4], s6[5]
        return ufl.sqrt(
            0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
            + 3.0 * (sxy**2 + syz**2 + sxz**2)
        )

    def _max_principal_approx(s6):
        # 2D principal in (x,y) + compare with 0
        sxx, syy, sxy = s6[0], s6[1], s6[3]
        s_avg = 0.5 * (sxx + syy)
        r = ufl.sqrt((0.5 * (sxx - syy)) ** 2 + sxy**2)
        s1 = s_avg + r
        s2 = s_avg - r
        return ufl.max_value(PETSc.ScalarType(0.0), ufl.max_value(s1, s2))

    # Use solved mixed field directly (ur) for UFL expressions
    u_expr, r_expr = ufl.split(ur)

    sig0 = C * voigt_eps(u_expr)          # membrane stress (voigt)
    sigK = C * voigt_kappa(r_expr)        # bending stress slope in z (voigt)
    gam = shear_gamma(u_expr, r_expr)     # [gx, gy]
    tau_xz = kappa_s * G * gam[0]
    tau_yz = kappa_s * G * gam[1]

    z1 = 0.5 * t0
    z2 = -0.5 * t0

    s6_mid_expr = _stress6_from_voigt(sig0, tau_xz, tau_yz)
    s6_z1_expr  = _stress6_from_voigt(sig0 + z1 * sigK, tau_xz, tau_yz)
    s6_z2_expr  = _stress6_from_voigt(sig0 + z2 * sigK, tau_xz, tau_yz)
    s6_max_expr = ufl.as_vector([ufl.max_value(ufl.abs_value(s6_z1_expr[i]), ufl.abs_value(s6_z2_expr[i])) for i in range(6)])

    # Create DG0 functions
    S6_mid = fem.Function(DG0_6, name="S6_MID")
    S6_z1  = fem.Function(DG0_6, name="S6_Z1")
    S6_z2  = fem.Function(DG0_6, name="S6_Z2")
    S6_max = fem.Function(DG0_6, name="S6_MAX")

    S6_mid.interpolate(s6_mid_expr)
    S6_z1.interpolate(s6_z1_expr)
    S6_z2.interpolate(s6_z2_expr)
    S6_max.interpolate(s6_max_expr)

    VM_mid = fem.Function(DG0_1, name="VM_MID"); VM_mid.interpolate(_von_mises_3d(S6_mid))
    VM_z1  = fem.Function(DG0_1, name="VM_Z1");  VM_z1.interpolate(_von_mises_3d(S6_z1))
    VM_z2  = fem.Function(DG0_1, name="VM_Z2");  VM_z2.interpolate(_von_mises_3d(S6_z2))
    VM_max = fem.Function(DG0_1, name="VM_MAX"); VM_max.interpolate(ufl.max_value(VM_z1, VM_z2))

    SP1_mid = fem.Function(DG0_1, name="S1MAX_MID"); SP1_mid.interpolate(_max_principal_approx(S6_mid))
    SP1_z1  = fem.Function(DG0_1, name="S1MAX_Z1");  SP1_z1.interpolate(_max_principal_approx(S6_z1))
    SP1_z2  = fem.Function(DG0_1, name="S1MAX_Z2");  SP1_z2.interpolate(_max_principal_approx(S6_z2))
    SP1_max = fem.Function(DG0_1, name="S1MAX_MAX"); SP1_max.interpolate(ufl.max_value(SP1_z1, SP1_z2))

    # Convenience: split stress components for ParaView dropdown like Ux,Uy,Uz
    # XX, YY, ZZ, XY, YZ, ZX for each layer (DG0 scalars)
    def _split_s6(prefix: str, S6func: fem.Function):
        comps = ["XX", "YY", "ZZ", "XY", "YZ", "ZX"]
        out = []
        for i, c in enumerate(comps):
            f = fem.Function(DG0_1, name=f"S{c}_{prefix}")
            f.interpolate(S6func[i])
            out.append(f)
        return out

    S_mid_list = _split_s6("MID", S6_mid)
    S_z1_list  = _split_s6("Z1",  S6_z1)
    S_z2_list  = _split_s6("Z2",  S6_z2)
    S_max_list = _split_s6("MAX", S6_max)

    # Traction visualization (cell + point averaged)
    # cell traction already exists; create point-avg traction for arrows
    Traction_pt = fem.Function(Vvec1, name="Traction_pt")
    Traction_pt.x.array[:] = 0.0
    counts = np.zeros((domain.geometry.x.shape[0],), dtype=float)

    domain.topology.create_connectivity(domain.topology.dim, 0)
    c20 = domain.topology.connectivity(domain.topology.dim, 0)
    tr_cell = traction_cell.x.array.reshape((-1, 3))
    for cid in range(tr_cell.shape[0]):
        verts = c20.links(cid)
        for vtx in verts:
            Traction_pt.x.array.reshape((-1, 3))[int(vtx), :] += tr_cell[cid, :]
            counts[int(vtx)] += 1.0
    mask = counts > 0
    Traction_pt.x.array.reshape((-1, 3))[mask, :] /= counts[mask, None]

    with XDMFFile(domain.comm, results_xdmf, "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_function(U_out)
        xdmf.write_function(R_out)
        xdmf.write_function(U_mag)
        xdmf.write_function(SPC_pts)
        xdmf.write_function(SPC_dofs_code)
        xdmf.write_function(p_cell)
        xdmf.write_function(traction_cell)
        xdmf.write_function(Traction_pt)
        # --- Stresses (DG0) ---
        xdmf.write_function(S6_mid); xdmf.write_function(S6_z1); xdmf.write_function(S6_z2); xdmf.write_function(S6_max)
        xdmf.write_function(VM_mid); xdmf.write_function(VM_z1); xdmf.write_function(VM_z2); xdmf.write_function(VM_max)
        xdmf.write_function(SP1_mid); xdmf.write_function(SP1_z1); xdmf.write_function(SP1_z2); xdmf.write_function(SP1_max)
        for f in (S_mid_list + S_z1_list + S_z2_list + S_max_list):
            xdmf.write_function(f)
        if force_marks is not None:
            xdmf.write_function(force_marks)

    return ur


if __name__ == "__main__":
    solve_shell6dof(E=210.0e3, nu=0.30, thick=0.05)
