
#DÖRT KENAR MESNETLİ ORTADAN Z YÖNÜNDE YÜK#
import numpy as np
import ufl
import basix
import meshio
from dolfinx.io import XDMFFile
import pyvista 
from dolfinx import plot
from mpi4py import MPI
from dolfinx import fem, io
import dolfinx.fem.petsc
from dolfinx.mesh import locate_entities_boundary
import matplotlib.pyplot as plt



msh_filename = "/workspaces/fenicsx-learning/birim_kare2.msh"
msh = meshio.read(msh_filename)

# GMSH başlat ve dosyayı yükle
import gmsh
gmsh.initialize()
gmsh.open("/workspaces/fenicsx-learning/birim_kare2.msh")

# Düğümleri al
node_tags, node_coords, _ = gmsh.model.mesh.getNodes()

# Koordinatları 3D array haline getir (x, y, z)
import numpy as np
coords = np.array(node_coords).reshape(-1, 3)

# Görsel çizim (2D için x ve y yeterli)
fig, ax = plt.subplots()
ax.scatter(coords[:, 0], coords[:, 1], color='red', label='Düğümler')

# Düğüm numaralarını yazdır
fontsize=10
offset = 0.01
for tag, (x, y, _) in zip(node_tags, coords):
    ax.text(x + offset, y + offset, str(tag), fontsize=10, color='blue',
            bbox=dict(facecolor='white', edgecolor='none', boxstyle='round,pad=0.1'))


# Grafik ayarları
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_title("GMSH Düğümleri ve Numaraları")
ax.set_aspect("equal")
ax.grid(True)
plt.legend()
plt.show()

# GMSH'i kapat
gmsh.finalize()

cells = [cell.data for cell in msh.cells if cell.type == "triangle"]
if len(cells) == 0:
    raise ValueError("❌ Mesh içinde kare hücre bulunamadı!")

meshio.write("/workspaces/fenicsx-learning/birim_kare2.xdmf",
             meshio.Mesh(points=msh.points[:, :2], cells={"triangle": cells[0]}))

with XDMFFile(MPI.COMM_WORLD, "/workspaces/fenicsx-learning/birim_kare2.xdmf", "r") as xdmf:
    domain = xdmf.read_mesh(name="Grid")

# material parameters
thick = 0.05
E = 210.0e3
nu = 0.3

# bending stiffness
D = fem.Constant(domain, E * thick**3 / (1 - nu**2) / 12.0)
# shear stiffness
F = fem.Constant(domain, E / 2 / (1 + nu) * thick * 5.0 / 6.0)

# uniform transversal load
f = fem.Constant(domain, -100.0)

# Functions for strains and stresses
def curvature(u):
    (w, theta) = ufl.split(u)
    return ufl.as_vector(
        [theta[0].dx(0), theta[1].dx(1), theta[0].dx(1) + theta[1].dx(0)]
    )

def shear_strain(u):
    (w, theta) = ufl.split(u)
    return ufl.grad(w) - theta

def bending_moment(u):
    DD = ufl.as_matrix([[D, nu * D, 0], [nu * D, D, 0], [0, 0, D * (1 - nu) / 2.0]])
    return ufl.dot(DD, curvature(u))

def shear_force(u):
    return F * shear_strain(u)

# Function space: w: displacement, theta: rotation
Ue = basix.ufl.element("P", domain.basix_cell(), 2)
Te = basix.ufl.element("P", domain.basix_cell(), 1, shape=(2,))
V = fem.functionspace(domain, basix.ufl.mixed_element([Ue, Te]))

u = fem.Function(V, name="Unknown")
u_ = ufl.TestFunction(V)
(w_, theta_) = ufl.split(u_)
du = ufl.TrialFunction(V)

dx = ufl.Measure("dx", domain=domain)
L = f * w_ * dx
a = (
    ufl.dot(bending_moment(u_), curvature(du))
    + ufl.dot(shear_force(u_), shear_strain(du))
) * dx

# Clamped boundary condition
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

# Solve
#problem = fem.petsc.LinearProblem(
#    a, L, u=u, bcs=bcs, petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
#)
#problem.solve()

problem = fem.petsc.LinearProblem(
    a, L, u=u, bcs=bcs,
    petsc_options_prefix="plate_",   # <-- BUNU EKLE
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"}
)
uh = problem.solve()


# -------- ParaView output (SAFE VERSION) --------
from dolfinx.io import XDMFFile
from dolfinx import fem

# Çözümden deflection al
w = u.sub(0).collapse()

# Point picking için P1 uzaya indir
Vout = fem.functionspace(domain, ("Lagrange", 1))
w_out = fem.Function(Vout)
w_out.name = "Deflection"
w_out.interpolate(w)

# SADECE bu dosya ParaView'da açılacak
with XDMFFile(domain.comm, "plates_results.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(w_out)


# --- BC marker (1 = clamped boundary node, 0 = free) ---
BC_clamped = fem.Function(Vout, name="BC_clamped")
BC_clamped.x.array[:] = 0.0
bc_dofs_Vout = fem.locate_dofs_topological(Vout, facet_dim, clamped_facets)
BC_clamped.x.array[bc_dofs_Vout] = 1.0

# --- Load field (uniform load intensity, her node'da aynı) ---
qz = fem.Function(Vout, name="qz")
qz.x.array[:] = -100.0  # senin f değerin :contentReference[oaicite:3]{index=3}

xdmf.write_function(BC_clamped)
xdmf.write_function(qz)



# Save deflection to VTK
#with io.VTKFile(domain.comm, "plates.xdmf", "w") as vtk:
#    w = u.sub(0).collapse()
#    w.name = "Deflection"
#    vtk.write_function(w)


print(f"Reissner-Mindlin deflection: {max(abs(w.x.array)):.5f}")

##################################### 
# PyVista visualization
# import pyvista
# from dolfinx import plot


# Vw = w.function_space
# w_topology, w_cell_types, w_geometry = plot.vtk_mesh(Vw)
# w_grid = pyvista.UnstructuredGrid(w_topology, w_cell_types, w_geometry)
# w_grid.point_data["Deflection"] = w.x.array
# w_grid.set_active_scalars("Deflection")
# warped = w_grid.warp_by_scalar("Deflection", factor=5)

# plotter = pyvista.Plotter()
# plotter.add_mesh(
#     warped,
#     show_scalar_bar=True,
#     scalars="Deflection",
# )
# edges = warped.extract_all_edges()
# plotter.add_mesh(edges, color="k", line_width=1)
# plotter.show()

############################
#################################
# -------- ParaView output (Ux, Uy, Uz + Magnitude) --------
from dolfinx.io import XDMFFile
from dolfinx import fem
import basix
import numpy as np

# Çözümden deflection (Uz) al
w = u.sub(0).collapse()

# Skaler P1 (node bazlı) çıktı uzayı
Vout = fem.functionspace(domain, ("Lagrange", 1))

Uz = fem.Function(Vout, name="Uz")
Uz.interpolate(w)

Ux = fem.Function(Vout, name="Ux")
Uy = fem.Function(Vout, name="Uy")
U_mag = fem.Function(Vout, name="U_mag")

Ux.x.array[:] = 0.0
Uy.x.array[:] = 0.0
U_mag.x.array[:] = np.abs(Uz.x.array)   # sqrt(0^2+0^2+Uz^2)

# 3-bileşenli vektör alanı: U = (Ux,Uy,Uz)
Ue3 = basix.ufl.element("Lagrange", domain.basix_cell(), 1, shape=(3,))
Vvec = fem.functionspace(domain, Ue3)
U = fem.Function(Vvec, name="U")

U_arr = U.x.array.reshape((-1, 3))
U_arr[:, 0] = Ux.x.array
U_arr[:, 1] = Uy.x.array
U_arr[:, 2] = Uz.x.array
U.x.array[:] = U_arr.ravel()

# SADECE bu dosya ParaView'da açılacak
with XDMFFile(domain.comm, "plates_results.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(U)      # vektör: component/magnitude seçilebilir
    xdmf.write_function(Ux)     # opsiyonel: tek tek skaler de dursun
    xdmf.write_function(Uy)
    xdmf.write_function(Uz)
    xdmf.write_function(U_mag)

#################################
######################################
# Rotation field
# theta = u.sub(1).collapse()
# Vt = theta.function_space
# theta_topology, theta_cell_types, theta_geometry = plot.vtk_mesh(Vt)
# theta_grid = pyvista.UnstructuredGrid(theta_topology, theta_cell_types, theta_geometry)
# beta_3D = np.zeros((theta_geometry.shape[0], 3))
# beta_3D[:, :2] = theta.x.array.reshape(-1, 2) @ np.array([[0, -1], [1, 0]])
# theta_grid["beta"] = beta_3D
# theta_grid.set_active_vectors("beta")

# plotter = pyvista.Plotter()
# plotter.add_mesh(
#     theta_grid.arrows, lighting=False, scalar_bar_args={"title": "Rotation Magnitude"}
# )
# plotter.add_mesh(theta_grid, color="grey", ambient=0.6, opacity=0.5, show_edges=True)
# plotter.show()


######


##############3
'''
# --- Von Mises Gerilmesi ---
def bending_stress_tensor(u):
    (w, theta) = ufl.split(u)
    kappa_x = theta[0].dx(0)
    kappa_y = theta[1].dx(1)
    kappa_xy = theta[0].dx(1) + theta[1].dx(0)
    Mxx = D * kappa_x
    Myy = D * kappa_y
    Mxy = D * nu * kappa_xy
    sigma_xx = 6 * Mxx / thick**2
    sigma_yy = 6 * Myy / thick**2
    tau_xy = 6 * Mxy / thick**2
    return sigma_xx, sigma_yy, tau_xy

def von_mises_stress(sigma_xx, sigma_yy, tau_xy):
    return ufl.sqrt(sigma_xx**2 - sigma_xx*sigma_yy + sigma_yy**2 + 3*tau_xy**2)

sigma_xx, sigma_yy, tau_xy = bending_stress_tensor(u)
von_mises_expr = von_mises_stress(sigma_xx, sigma_yy, tau_xy)

V_sig = fem.functionspace(domain, ("Lagrange", 1))
von_mises_func = fem.Function(V_sig, name="VonMises")

v = ufl.TrialFunction(V_sig)
v_ = ufl.TestFunction(V_sig)
a_vm = ufl.inner(v, v_) * dx
L_vm = ufl.inner(von_mises_expr, v_) * dx

problem_vm = fem.petsc.LinearProblem(a_vm, L_vm, u=von_mises_func, petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
problem_vm.solve()

with io.VTKFile(domain.comm, "birim_kare2.xdmf", "w") as vtk:
    vtk.write_function(von_mises_func)

max_vm = np.max(von_mises_func.x.array)
print(f"Max Von Mises Stress: {max_vm:.5f}")

# --- Von Mises Görselleştirme ---
Vvm = von_mises_func.function_space
vm_topology, vm_cell_types, vm_geometry = plot.vtk_mesh(Vvm)
vm_grid = pyvista.UnstructuredGrid(vm_topology, vm_cell_types, vm_geometry)
vm_grid.point_data["VonMises"] = von_mises_func.x.array
vm_grid.set_active_scalars("VonMises")

plotter = pyvista.Plotter()
plotter.add_mesh(vm_grid, scalars="VonMises", show_scalar_bar=True)
plotter.add_mesh(vm_grid.extract_all_edges(), color="k", line_width=0.5)
plotter.show()
'''

# Örnek olarak belirli bir düğüm numarasını seçelim
node_id = 66  # Örneğin 10. düğüm

# Yer değiştirme
w_values = w.x.array  # Yer değiştirme (deflection) verisi
#von_mises_values = von_mises_func.x.array  # Von Mises gerilmesi verisi

# Düğüm yer değiştirmesi ve Von Mises gerilmesi
node_deflection = w_values[node_id - 1]  # Düğüm yer değiştirmesi
#node_von_mises = von_mises_values[node_id - 1]  # Düğüm Von Mises gerilmesi

# Sonuçları yazdır
print(f"Düğüm {node_id} Yer Değiştirmesi: {node_deflection:.5f} m")
#print(f"Düğüm {node_id} Von Mises Gerilmesi: {node_von_mises:.5f} MPa")

