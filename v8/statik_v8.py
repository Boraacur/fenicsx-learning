# DÖRT KENAR MESNETLİ PLAK - Z YÖNÜNDE YÜK (Reissner-Mindlin)
# - SPC: spc_points.csv (PointIds, dofs, group) dosyasından otomatik okur
# - Pressure: pressure_cells.csv (CellIds, qz, group) dosyasından otomatik okur (KOORDİNAT EŞLEŞTİRMELİ)
# - Malzeme/kalınlık: solve_plate(...) fonksiyon girdileri

import csv
from pathlib import Path

import numpy as np
import ufl
import basix
import meshio
import matplotlib.pyplot as plt
from scipy.spatial import KDTree 

from mpi4py import MPI
from petsc4py import PETSc

from dolfinx.io import XDMFFile
from dolfinx import fem, plot
import dolfinx.fem.petsc
from dolfinx.mesh import locate_entities_boundary, exterior_facet_indices, meshtags
# EKLENEN IMPORTLAR (Geometrik Arama İçin):
from dolfinx.geometry import bb_tree, compute_collisions_points, compute_colliding_cells


# ------------------------------------------------------------
# AYARLAR (varsayılan)
# ------------------------------------------------------------


MESH_MSH = "/workspaces/fenicsx-learning/msh_to_xdmf/model_msh_kare.msh"
MESH_XDMF = "/workspaces/fenicsx-learning/msh_to_xdmf/model_msh_kare.xdmf"

## MESH_MSH = "/mnt/c/Users/User/Desktop/Feniscx_deneme/msh_to_xdmf/deneme_v2.msh"
## MESH_XDMF = "/mnt/c/Users/User/Desktop/Feniscx_deneme/msh_to_xdmf/deneme_v2.xdmf"


# CSV dosyaları (statik3.py ile aynı klasörde)
SCRIPT_DIR = Path(__file__).resolve().parent
SPC_CSV = SCRIPT_DIR / "spc_points.csv"
PRESSURE_CSV = SCRIPT_DIR / "pressure_cells.csv"

# Node numaralarını görmek istersen True yap (matplotlib pencere açar)
SHOW_NODE_NUMBERS = False

# PyVista ile ekstra pencereler istemiyorsan False kalsın
SHOW_PYVISTA = False


def solve_plate(
    *,
    E: float,
    nu: float,
    rho: float,
    thick: float,
    mesh_msh: str = MESH_MSH,
    mesh_xdmf: str = MESH_XDMF,
    spc_csv: str | Path = SPC_CSV,
    pressure_csv: str | Path = PRESSURE_CSV,
    results_xdmf: str = "plates_results.xdmf",
):
    """
    Reissner-Mindlin plak çözümü.
    """
    spc_csv = Path(spc_csv)
    pressure_csv = Path(pressure_csv)

    # ------------------------------------------------------------
    # MESH OKU
    # ------------------------------------------------------------
    # Orijinal Gmsh verisini hafızada tutuyoruz (Mapping için lazım)
    msh = meshio.read(mesh_msh)

    if SHOW_NODE_NUMBERS:
        import gmsh
        gmsh.initialize()
        gmsh.open(mesh_msh)
        node_tags, node_coords, _ = gmsh.model.mesh.getNodes()
        coords = np.array(node_coords).reshape(-1, 3)

        fig, ax = plt.subplots()
        ax.scatter(coords[:, 0], coords[:, 1], color="red", label="Nodes")

        offset = 0.01
        for tag, (x, y, _) in zip(node_tags, coords):
            ax.text(
                x + offset,
                y + offset,
                str(tag),
                fontsize=9,
                color="blue",
                bbox=dict(facecolor="white", edgecolor="none", boxstyle="round,pad=0.1"),
            )
        plt.show()
        gmsh.finalize()

    cells = [cell.data for cell in msh.cells if cell.type in ("quad", "quadrilateral")]
    if len(cells) == 0:
        present = sorted(set(c.type for c in msh.cells))
        raise ValueError(
            "❌ Mesh içinde quad (quadrilateral) hücre bulunamadı!\n"
            f"Bulunan hücre tipleri: {present}\n"
            "Not: Linear quad için Gmsh'ta Mesh.ElementOrder=1 yapıp yeniden mesh/export et."
        )

    # XDMF'e dönüştürüp kaydetme (quad)
    meshio.write(
        mesh_xdmf,
        meshio.Mesh(points=msh.points[:, :2], cells={"quad": cells[0]}),
    )

    # FEniCSx ile okuma (Bu aşamada ID'ler değişebilir/sıralanabilir)
    with XDMFFile(MPI.COMM_WORLD, mesh_xdmf, "r") as xdmf:
        domain = xdmf.read_mesh(name="Grid")

    # ------------------------------------------------------------
    # ID EŞLEŞTİRME HAZIRLIĞI (KDTree - Noktalar için)
    # ------------------------------------------------------------
    fenics_tree = KDTree(domain.geometry.x[:, :2])

    # ------------------------------------------------------------
    # MALZEME / PARAMETRELER
    # ------------------------------------------------------------
    D = fem.Constant(domain, E * thick**3 / (1 - nu**2) / 12.0)
    F = fem.Constant(domain, E / 2 / (1 + nu) * thick * 5.0 / 6.0)

    def curvature(u):
        (w, theta) = ufl.split(u)
        return ufl.as_vector([theta[0].dx(0), theta[1].dx(1), theta[0].dx(1) + theta[1].dx(0)])

    def shear_strain(u):
        (w, theta) = ufl.split(u)
        return ufl.grad(w) - theta

    def bending_moment(u):
        DD = ufl.as_matrix([[D, nu * D, 0],
                            [nu * D, D, 0],
                            [0, 0, D * (1 - nu) / 2.0]])
        return ufl.dot(DD, curvature(u))

    def shear_force(u):
        return F * shear_strain(u)

    Ue = basix.ufl.element("Lagrange", domain.basix_cell(), 2)
    Te = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(2,))
    V = fem.functionspace(domain, basix.ufl.mixed_element([Ue, Te]))

    u = fem.Function(V, name="Unknown")
    u_ = ufl.TestFunction(V)
    (w_, theta_) = ufl.split(u_)
    du = ufl.TrialFunction(V)

    dx = ufl.Measure("dx", domain=domain)

    # ------------------------------------------------------------
    # BASINÇ UYGULAMA (GÜNCELLENMİŞ KISIM)
    # Gmsh ID -> Koordinat -> FEniCSx ID Eşleştirmesi
    # ------------------------------------------------------------
    if not pressure_csv.exists():
        raise FileNotFoundError(f"pressure CSV bulunamadı: {pressure_csv}")

    Q0 = fem.functionspace(domain, ("DG", 0))
    q_cell = fem.Function(Q0, name="q_cell")
    q_cell.x.array[:] = 0.0

    # 1. Arama Ağacı (Bounding Box Tree) oluştur
    tree = bb_tree(domain, domain.topology.dim)
    
    # 2. Orijinal Gmsh verileri
    gmsh_cells = cells[0]          # Orijinal quad bağlantıları
    gmsh_points = msh.points       # Orijinal koordinatlar

    print("Basınç verisi koordinat eşleştirmesi ile yükleniyor...")

    with open(pressure_csv, "r", encoding="utf-8-sig", newline="") as fcsv:
        reader = csv.DictReader(fcsv)
        for r in reader:
            gmsh_cid = int(r["CellIds"])
            val = float(r["qz"])

            # Gmsh ID sınır kontrolü
            if gmsh_cid >= len(gmsh_cells):
                print(f"UYARI: CSV CellID {gmsh_cid} mesh sınırları dışında, atlanıyor.")
                continue

            # --- ADIM A: Orijinal quad'ın merkezini bul ---
            node_indices = gmsh_cells[gmsh_cid]
            cell_coords = gmsh_points[node_indices]
            
            # Merkez (Centroid) hesapla
            center_point = np.mean(cell_coords, axis=0)
            
            # FEniCSx için 3D nokta (Z=0) hazırla
            point_to_check = np.zeros(3)
            if center_point.shape[0] >= 2:
                point_to_check[0] = center_point[0]
                point_to_check[1] = center_point[1]
            if center_point.shape[0] == 3:
                point_to_check[2] = center_point[2]

            # --- ADIM B: Bu koordinat FEniCSx'te hangi elemanda? ---
            # 1. Kaba arama
            cell_candidates = compute_collisions_points(tree, point_to_check.reshape(1, 3))
            # 2. Hassas arama
            colliding_cells = compute_colliding_cells(domain, cell_candidates, point_to_check.reshape(1, 3))
            
            found_cells = colliding_cells.links(0)

            if len(found_cells) > 0:
                # Eşleşme bulundu, ilk hücreyi al
                fenics_cid = found_cells[0]
                
                # Değeri yaz
                if 0 <= fenics_cid < q_cell.x.array.size:
                    q_cell.x.array[fenics_cid] = val
            else:
                # Nadir durum (tam sınır çizgisi vb.)
                pass

    L = q_cell * w_ * dx
    a = (ufl.dot(bending_moment(u_), curvature(du)) + ufl.dot(shear_force(u_), shear_strain(du))) * dx

    # ------------------------------------------------------------
    # SPC: spc_points.csv -> GMSH ID'lerini kullanarak BC uygula
    # ------------------------------------------------------------
    tdim = domain.topology.dim
    domain.topology.create_connectivity(0, tdim)

    if not spc_csv.exists():
        raise FileNotFoundError(f"SPC CSV bulunamadı: {spc_csv}")

    dofs_w: list[int] = []
    dofs_tx: list[int] = []
    dofs_ty: list[int] = []
    
    fenics_spc_indices: list[int] = []
    spc_digits_by_vert: dict[int, set[str]] = {}


    with open(spc_csv, "r", encoding="utf-8-sig", newline="") as fcsv:
        reader = csv.DictReader(fcsv)
        for r in reader:
            gmsh_pid = int(r["PointIds"])
            dofstr = str(r["dofs"]).strip()

            try:
                target_point = msh.points[gmsh_pid]
            except IndexError:
                print(f"HATA: Gmsh ID {gmsh_pid} mesh sınırları dışında!")
                continue

            distance, fenics_pid = fenics_tree.query(target_point[:2])

            if distance > 1e-5:
                print(f"UYARI: Gmsh ID {gmsh_pid} tam eşleştirilemedi. Mesafe: {distance:.2e}")
            
            fenics_spc_indices.append(fenics_pid)
            digits = set([c for c in dofstr if c.isdigit()])
            # SPC DOF etiketi için vertex bazında digit birleşimi
            spc_digits_by_vert.setdefault(fenics_pid, set()).update(digits)

            
            if "3" in digits:
                dw = fem.locate_dofs_topological(V.sub(0), 0, np.array([fenics_pid], dtype=np.int32))
                dofs_w.extend(dw.tolist())
            if "4" in digits:
                dtx = fem.locate_dofs_topological(V.sub(1).sub(0), 0, np.array([fenics_pid], dtype=np.int32))
                dofs_tx.extend(dtx.tolist())
            if "5" in digits:
                dty = fem.locate_dofs_topological(V.sub(1).sub(1), 0, np.array([fenics_pid], dtype=np.int32))
                dofs_ty.extend(dty.tolist())

    bcs: list[fem.DirichletBC] = []
    z0 = PETSc.ScalarType(0.0)

    if dofs_w:
        bcs.append(fem.dirichletbc(z0, np.unique(np.array(dofs_w, dtype=np.int32)), V.sub(0)))
    if dofs_tx:
        bcs.append(fem.dirichletbc(z0, np.unique(np.array(dofs_tx, dtype=np.int32)), V.sub(1).sub(0)))
    if dofs_ty:
        bcs.append(fem.dirichletbc(z0, np.unique(np.array(dofs_ty, dtype=np.int32)), V.sub(1).sub(1)))

    if len(bcs) == 0:
        raise ValueError("SPC CSV okundu ama BC üretilemedi.")

    # ------------------------------------------------------------
    # clamped_facets: Görselleştirme
    # ------------------------------------------------------------
    facet_dim = 1
    
    domain.topology.create_connectivity(facet_dim, tdim)
    domain.topology.create_connectivity(facet_dim, 0)
    
    c10 = domain.topology.connectivity(facet_dim, 0)
    ext_facets = exterior_facet_indices(domain.topology)

    spc_set = set(fenics_spc_indices)
    
    clamped_facets_list: list[int] = []
    for f_id in ext_facets:
        verts = c10.links(f_id)
        if any(int(v) in spc_set for v in verts):
            clamped_facets_list.append(int(f_id))

    clamped_facets = np.array(sorted(set(clamped_facets_list)), dtype=np.int32)

    # ------------------------------------------------------------
    # Solve
    # ------------------------------------------------------------
    problem = fem.petsc.LinearProblem(
        a, L, u=u, bcs=bcs,
        petsc_options_prefix="plate_",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
    )
    uh = problem.solve()

    # ------------------------------------------------------------
    # OUTPUT
    # ------------------------------------------------------------
    w = u.sub(0).collapse()
    Vout = fem.functionspace(domain, ("Lagrange", 1))
    SPC_pts = fem.Function(Vout, name="SPC_pts")
    SPC_pts.x.array[:] = 0.0

    spc_verts = np.array(sorted(set(fenics_spc_indices)), dtype=np.int32)
    if spc_verts.size > 0:
        spc_dofs = fem.locate_dofs_topological(Vout, 0, spc_verts)
        SPC_pts.x.array[spc_dofs] = 1.0

    # SPC noktalarına hangi DOF'ların sabitlendiğini sayısal etiket olarak yaz (örn. 345)
    SPC_dofs_code = fem.Function(Vout, name="SPC_dofs_code")
    SPC_dofs_code.x.array[:] = 0.0
    # Not: XDMF string yazmak zor; bu yüzden 345 gibi bir integer kodu scalar alan olarak yazıyoruz.
    for v in spc_verts.tolist():
        dset = spc_digits_by_vert.get(int(v), set())
        dset = set(d for d in dset if d in {"3", "4", "5"})
        code = int("".join(sorted(dset))) if dset else 0
        vdofs = fem.locate_dofs_topological(Vout, 0, np.array([int(v)], dtype=np.int32))
        if len(vdofs) > 0:
            SPC_dofs_code.x.array[int(vdofs[0])] = code


    
    Uz = fem.Function(Vout, name="Uz")
    Uz.interpolate(w)

    Ue3 = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(3,))
    Vvec = fem.functionspace(domain, Ue3)
    U = fem.Function(Vvec, name="U")
    U_arr = U.x.array.reshape((-1, 3))
    U_arr[:, 0] = 0.0
    U_arr[:, 1] = 0.0
    U_arr[:, 2] = Uz.x.array
    U.x.array[:] = U_arr.ravel()

    U_mag = fem.Function(Vout, name="U_mag")
    U_mag.x.array[:] = np.abs(Uz.x.array)

    BC_clamped = fem.Function(Vout, name="BC_clamped")
    BC_clamped.x.array[:] = 0.0
    if clamped_facets.size > 0:
        bc_dofs_Vout = fem.locate_dofs_topological(Vout, facet_dim, clamped_facets)
        BC_clamped.x.array[bc_dofs_Vout] = 1.0

    LOAD_mark = fem.Function(Vout, name="LOAD_mark")
    LOAD_mark.x.array[:] = 0.0
    domain.topology.create_connectivity(domain.topology.dim, 0)
    c20 = domain.topology.connectivity(domain.topology.dim, 0)
    loaded_cells = np.where(np.abs(q_cell.x.array) > 0)[0]
    loaded_verts: set[int] = set()
    for cid in loaded_cells.tolist():
        for v in c20.links(int(cid)):
            loaded_verts.add(int(v))
    if loaded_verts:
        LOAD_mark.x.array[np.array(sorted(loaded_verts), dtype=np.int32)] = 1.0

    # qz: Görselleştirme için düğüm bazlı ortalama (Hala aynı kalabilir, görsel amaçlı)
    qz = fem.Function(Vout, name="qz")
    qz.x.array[:] = 0.0
    domain.topology.create_connectivity(0, domain.topology.dim)
    c02 = domain.topology.connectivity(0, domain.topology.dim)
    for v in range(qz.x.array.size):
        cells_v = c02.links(v)
        if len(cells_v) == 0: continue
        vals = q_cell.x.array[cells_v]
        if np.any(np.abs(vals) > 0):
            qz.x.array[v] = float(np.mean(vals))

    LoadVec = fem.Function(Vvec, name="LoadVec")
    Lv = LoadVec.x.array.reshape((-1, 3))
    Lv[:, 0] = 0.0
    Lv[:, 1] = 0.0
    Lv[:, 2] = qz.x.array
    LoadVec.x.array[:] = Lv.ravel()

    Q0v = fem.functionspace(domain, ("DG", 0, (3,)))
    LoadVec_cell = fem.Function(Q0v, name="LoadVec_cell")
    Lv2 = LoadVec_cell.x.array.reshape((-1, 3))
    Lv2[:, 0] = 0.0
    Lv2[:, 1] = 0.0
    Lv2[:, 2] = q_cell.x.array
    LoadVec_cell.x.array[:] = Lv2.ravel()

    if clamped_facets.size > 0:
        facet_values = np.ones(clamped_facets.size, dtype=np.int32)
        clamped_facet_tags = meshtags(domain, facet_dim, clamped_facets, facet_values)
        clamped_facet_tags.name = "clamped_facets"
    else:
        clamped_facet_tags = None

    with XDMFFile(domain.comm, results_xdmf, "w") as xdmf:
        xdmf.write_mesh(domain)
        if clamped_facet_tags is not None:
            xdmf.write_meshtags(clamped_facet_tags, domain.geometry)
        xdmf.write_function(U)
        xdmf.write_function(U_mag)
        xdmf.write_function(Uz)
        xdmf.write_function(SPC_pts)
        xdmf.write_function(SPC_dofs_code)
        xdmf.write_function(LOAD_mark)
        xdmf.write_function(qz)
        xdmf.write_function(LoadVec)
        xdmf.write_function(q_cell)
        xdmf.write_function(LoadVec_cell)

    if SHOW_PYVISTA:
        import pyvista
        Vw = w.function_space
        w_topology, w_cell_types, w_geometry = plot.vtk_mesh(Vw)
        w_grid = pyvista.UnstructuredGrid(w_topology, w_cell_types, w_geometry)
        Uz_arr = w.x.array.copy()
        w_grid.point_data["Uz"] = Uz_arr
        warped = w_grid.warp_by_scalar("Uz", factor=5)
        edges = warped.extract_all_edges()
        p = pyvista.Plotter()
        p.add_mesh(warped, scalars="Uz", show_scalar_bar=True)
        p.add_mesh(edges, color="k", line_width=1)
        p.show()

    return uh

if __name__ == "__main__":
    solve_plate(E=210.0e3, nu=0.30, rho=0.0, thick=0.05)