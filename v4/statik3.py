
# DÖRT KENAR MESNETLİ PLAK - Z YÖNÜNDE YÜK (Reissner-Mindlin)

import numpy as np
import ufl
import basix
import meshio
import matplotlib.pyplot as plt

from mpi4py import MPI
from dolfinx.io import XDMFFile
from dolfinx import fem, io, plot
import dolfinx.fem.petsc
from dolfinx.mesh import locate_entities_boundary

# ------------------------------------------------------------
# AYARLAR
# ------------------------------------------------------------
MESH_MSH = "/workspaces/fenicsx-learning/birim_kare2.msh"
MESH_XDMF = "/workspaces/fenicsx-learning/birim_kare2.xdmf"




# Node numaralarını görmek istersen True yap (matplotlib pencere açar)
SHOW_NODE_NUMBERS = False

# PyVista ile ekstra pencereler istemiyorsan False kalsın
SHOW_PYVISTA = False

# Point force oku da görmek istersen True yap (sadece görselleştirme maskesi)
SHOW_POINT_FORCE_ARROW = False

# Point force oku merkezi hedef alır
POINT_FORCE_AT = (0.5, 0.5)
POINT_FORCE_VEC = (0.0, 0.0, -1.0)  # sadece ok yönü (görselleştirme)

# ------------------------------------------------------------
# MESH OKU + (opsiyonel) NODE NUMARALARI GÖSTER
# ------------------------------------------------------------
msh = meshio.read(MESH_MSH)

if SHOW_NODE_NUMBERS:
    import gmsh
    gmsh.initialize()
    gmsh.open(MESH_MSH)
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

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("GMSH Nodes + IDs")
    ax.set_aspect("equal")
    ax.grid(True)
    plt.legend()
    plt.show()
    gmsh.finalize()

cells = [cell.data for cell in msh.cells if cell.type == "triangle"]
if len(cells) == 0:
    raise ValueError("❌ Mesh içinde triangle hücre bulunamadı!")

meshio.write(
    MESH_XDMF,
    meshio.Mesh(points=msh.points[:, :2], cells={"triangle": cells[0]}),
)

with XDMFFile(MPI.COMM_WORLD, MESH_XDMF, "r") as xdmf:
    domain = xdmf.read_mesh(name="Grid")

# ------------------------------------------------------------
# MALZEME / PARAMETRELER
# ------------------------------------------------------------
thick = 0.05
E = 210.0e3
nu = 0.3

D = fem.Constant(domain, E * thick**3 / (1 - nu**2) / 12.0)         # bending stiffness
F = fem.Constant(domain, E / 2 / (1 + nu) * thick * 5.0 / 6.0)      # shear stiffness

# uniform transversal load (basınç gibi düşün)
f = fem.Constant(domain, -100.0)

# ------------------------------------------------------------
# Reissner-Mindlin formülasyonu
# ------------------------------------------------------------
def curvature(u):
    (w, theta) = ufl.split(u)
    return ufl.as_vector(
        [theta[0].dx(0), theta[1].dx(1), theta[0].dx(1) + theta[1].dx(0)]
    )

def shear_strain(u):
    (w, theta) = ufl.split(u)
    return ufl.grad(w) - theta

def bending_moment(u):
    DD = ufl.as_matrix(
        [[D, nu * D, 0],
         [nu * D, D, 0],
         [0, 0, D * (1 - nu) / 2.0]]
    )
    return ufl.dot(DD, curvature(u))

def shear_force(u):
    return F * shear_strain(u)

Ue = basix.ufl.element("P", domain.basix_cell(), 2)
Te = basix.ufl.element("P", domain.basix_cell(), 1, shape=(2,))
V = fem.functionspace(domain, basix.ufl.mixed_element([Ue, Te]))

u = fem.Function(V, name="Unknown")
u_ = ufl.TestFunction(V)
(w_, theta_) = ufl.split(u_)
du = ufl.TrialFunction(V)

dx = ufl.Measure("dx", domain=domain)
L = f * w_ * dx
a = (ufl.dot(bending_moment(u_), curvature(du)) + ufl.dot(shear_force(u_), shear_strain(du))) * dx

# ------------------------------------------------------------
# BC: clamped (tüm kenarlar)
# ------------------------------------------------------------
def border(x):
    return np.logical_or(
        np.logical_or(np.isclose(x[0], 0), np.isclose(x[0], 1)),
        np.logical_or(np.isclose(x[1], 0), np.isclose(x[1], 1)),
    )

facet_dim = 1
clamped_facets = locate_entities_boundary(domain, facet_dim, border)
clamped_dofs = fem.locate_dofs_topological(V, facet_dim, clamped_facets)

u0 = fem.Function(V)
bcs = [fem.dirichletbc(u0, clamped_dofs)]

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
# -------- ParaView OUTPUT (tek dosya: plates_results.xdmf) ----
# ------------------------------------------------------------
# ---------------- ParaView output: SPC + Load markers + Solution ----------------
from dolfinx.io import XDMFFile
from dolfinx import fem
import basix
import numpy as np

# Çözümden deflection (Uz) al
w = u.sub(0).collapse()

# P1 skaler çıktı uzayı (point picking için ideal)
Vout = fem.functionspace(domain, ("Lagrange", 1))
Uz = fem.Function(Vout, name="Uz")
Uz.interpolate(w)

# 3 bileşenli displacement vektörü: U=(0,0,Uz)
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

# --------- 1) SPC (Dirichlet) marker: BC_clamped = 1 on clamped boundary nodes ----------
BC_clamped = fem.Function(Vout, name="BC_clamped")
BC_clamped.x.array[:] = 0.0
bc_dofs_Vout = fem.locate_dofs_topological(Vout, facet_dim, clamped_facets)
BC_clamped.x.array[bc_dofs_Vout] = 1.0

# --------- 2) Load marker: "Analizde yük nerede uygulanıyorsa" aynısını işaretle ----------
# Senin şu anki formül: L = f*w_*dx  -> load tüm domain'e uygulanıyor.
# O yüzden LOAD_mark her noktada 1 olacak.
LOAD_mark = fem.Function(Vout, name="LOAD_mark")
LOAD_mark.x.array[:] = 1.0   # çünkü load tüm alana yayılı

# Load magnitude field (node bazlı)
qz = fem.Function(Vout, name="qz")
qz.x.array[:] = float(f.value)  # -100.0 gibi

# Oklar için vektör: LoadVec=(0,0,qz)
LoadVec = fem.Function(Vvec, name="LoadVec")
Lv = LoadVec.x.array.reshape((-1, 3))
Lv[:, 0] = 0.0
Lv[:, 1] = 0.0
Lv[:, 2] = qz.x.array
LoadVec.x.array[:] = Lv.ravel()

# Tek bir XDMF'e her şeyi yaz (dosyayı tekrar tekrar "w" ile açma!)
with XDMFFile(domain.comm, "plates_results.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(U)         # vector
    xdmf.write_function(U_mag)     # scalar magnitude
    xdmf.write_function(Uz)        # scalar Uz
    xdmf.write_function(BC_clamped)
    xdmf.write_function(LOAD_mark)
    xdmf.write_function(qz)
    xdmf.write_function(LoadVec)


# ------------------------------------------------------------
# (Opsiyonel) PyVista ile hızlı görselleştirme
# ------------------------------------------------------------
if SHOW_PYVISTA:
    import pyvista

    Vw = w.function_space
    w_topology, w_cell_types, w_geometry = plot.vtk_mesh(Vw)
    w_grid = pyvista.UnstructuredGrid(w_topology, w_cell_types, w_geometry)

    Uz = w.x.array.copy()
    w_grid.point_data["Uz"] = Uz
    warped = w_grid.warp_by_scalar("Uz", factor=5)
    edges = warped.extract_all_edges()

    p = pyvista.Plotter()
    p.add_mesh(warped, scalars="Uz", show_scalar_bar=True)
    p.add_mesh(edges, color="k", line_width=1)
    p.show()
