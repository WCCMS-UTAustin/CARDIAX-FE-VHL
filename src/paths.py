
from pathlib import Path

results_dir = Path("../results")

mesh_dir = Path("../mesh_VHL/mesh")
tet4_mesh_path = mesh_dir / "mesh.xdmf"
tet10_mesh_path = mesh_dir / "tet10_mesh.xdmf"
fiber_mesh_path = mesh_dir / "fiber_direction.xdmf"
infarct_mesh_path = mesh_dir / "Apex.vtu"
clipped_path = mesh_dir / "clipped.csv"
marked_path = mesh_dir / "marked.csv"

data_dir = Path("../data")
pressure_path = data_dir / "pressures.txt"
volume_path = data_dir / "volumes.txt"