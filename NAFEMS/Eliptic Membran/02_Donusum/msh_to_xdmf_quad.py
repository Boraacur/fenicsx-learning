import meshio
import numpy as np
from pathlib import Path

def convert_msh_to_xdmf(msh_filename: str):
    """
    Verilen .msh dosyasını okur, SADECE linear quad (quad/quadrilateral) hücrelerini filtreler,
    Z koordinatlarını atar (düz plaka ise), aynı isimle .xdmf + .h5 olarak kaydeder.
    """
    input_path = Path(msh_filename)
    output_path = input_path.with_suffix(".xdmf")

    if not input_path.exists():
        print(f"HATA: Dosya bulunamadı -> {input_path}")
        return

    print(f"İşleniyor: {input_path.name}...")

    # Uzantısı olmasa bile Gmsh okuyabilsin diye file_format veriyoruz.
    msh = meshio.read(input_path, file_format="gmsh")

    quad_blocks = [cell.data for cell in msh.cells if cell.type in ("quad", "quadrilateral")]

    if len(quad_blocks) == 0:
        present = sorted(set(c.type for c in msh.cells))
        raise ValueError(
            "HATA: Mesh içinde 'quad' hücresi bulunamadı!\n"
            f"Bulunan hücre tipleri: {present}\n"
            "Not: Eğer 'quad8/quad9' görüyorsan Gmsh'ta ElementOrder=1 (linear) yapıp yeniden export et."
        )

    quads = np.vstack(quad_blocks).astype(np.int64)

    new_mesh = meshio.Mesh(
        points=msh.points[:, :2],   # model düzlemde değilse bunu 3D bırakmak gerekir
        cells={"quad": quads},
    )

    meshio.write(output_path, new_mesh)
    print(f"BAŞARILI: {output_path} oluşturuldu. (Yanına .h5 dosyası da oluşur)")

if __name__ == "__main__":
    convert_msh_to_xdmf("nafem_lin01.msh")  # uzantısız dosya adı da olur
