import meshio
from pathlib import Path

def convert_msh_to_xdmf(msh_filename: str):
    """
    Verilen .msh dosyasını okur, sadece üçgen (triangle) hücrelerini filtreler,
    Z koordinatlarını atar ve aynı isimle .xdmf formatında kaydeder.
    """
    input_path = Path(msh_filename)
    
    # Çıktı dosya adı: ornek.msh -> ornek.xdmf
    output_path = input_path.with_suffix(".xdmf")

    if not input_path.exists():
        print(f"HATA: Dosya bulunamadı -> {input_path}")
        return

    print(f"İşleniyor: {input_path.name}...")

    # 1. Mesh'i oku
    msh = meshio.read(input_path)

    # 2. Sadece 'triangle' hücrelerini çek
    cells = [cell.data for cell in msh.cells if cell.type == "triangle"]

    if len(cells) == 0:
        raise ValueError(f"HATA: Mesh içinde 'triangle' hücresi bulunamadı!")

    # 3. Yeni Mesh oluştur (Points: Sadece X ve Y alınır, Z atılır)
    new_mesh = meshio.Mesh(
        points=msh.points[:, :2], 
        cells={"triangle": cells[0]}
    )

    # 4. XDMF olarak yaz
    meshio.write(output_path, new_mesh)
    print(f"BAŞARILI: {output_path} oluşturuldu.")

# --- KULLANIM ---
if __name__ == "__main__":
    # Buraya kendi dosya yolunu yaz
    convert_msh_to_xdmf("model_msh_kare.msh")