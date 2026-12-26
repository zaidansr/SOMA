"""Build the SO-101 binary STL render meshes from the original CAD assets."""

from pathlib import Path
import struct

import numpy as np


SCENE_DIR = Path(__file__).resolve().parents[1] / "robots" / "mujoco" / "so101"
FACET = np.dtype([("normal", "<f4", (3,)), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
CELL_FRACTIONS = {
    "base_motor_holder_so101_v1": 0.012,
    "base_so101_v2": 0.005,
    "motor_holder_so101_base_v1": 0.012,
    "motor_holder_so101_wrist_v1": 0.012,
    "moving_jaw_so101_v1": 0.0065,
    "rotation_pitch_so101_v1": 0.012,
    "sts3215_03a_no_horn_v1": 0.019,
    "sts3215_03a_v1": 0.019,
    "under_arm_so101_v1": 0.012,
    "upper_arm_so101_v1": 0.010,
    "waveshare_mounting_plate_so101_v2": 0.006,
    "wrist_camera_mount_so101_v1": 0.007,
    "wrist_camera_so101_v1": 0.007,
    "wrist_roll_follower_so101_v1": 0.015,
    "wrist_roll_pitch_so101_v2": 0.013,
}


def read_binary_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else 0
    if not count or len(data) != 84 + FACET.itemsize * count:
        raise ValueError(f"Invalid or empty binary STL: {path}")
    facets = np.frombuffer(data, dtype=FACET, offset=84)
    if not np.isfinite(facets["vertices"]).all():
        raise ValueError(f"Non-finite coordinates in {path}")
    return facets


def face_cross_products(triangles: np.ndarray) -> np.ndarray:
    return np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])


def cluster_vertices(triangles: np.ndarray, cell_fraction: float) -> np.ndarray:
    triangles = triangles.astype(np.float64)
    source_cross = face_cross_products(triangles)
    source_area = np.linalg.norm(source_cross, axis=1)
    usable = source_area > 0
    vertices = triangles[usable].reshape(-1, 3)
    weights = np.repeat(source_area[usable], 3)
    vmin = vertices.min(axis=0)
    cell = np.linalg.norm(vertices.max(axis=0) - vmin) * cell_fraction
    coordinates = np.floor((vertices - vmin) / cell).astype(np.int32)
    _, vertex_ids = np.unique(coordinates, axis=0, return_inverse=True)

    cell_weights = np.bincount(vertex_ids, weights=weights)
    centroids = np.column_stack([
        np.bincount(vertex_ids, weights=vertices[:, axis] * weights) / cell_weights
        for axis in range(3)
    ]).astype("<f4")
    faces = vertex_ids.reshape(-1, 3)
    distinct = (faces != np.roll(faces, 1, axis=1)).all(axis=1)
    remapped = centroids[faces[distinct]]
    normals = face_cross_products(remapped.astype(np.float64))
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths >= 1e-12
    if not keep.any():
        raise ValueError(f"Voxel fraction {cell_fraction:g} collapsed the mesh")

    # Keep each surviving face oriented towards the outside of the source mesh.
    outward = np.einsum("ij,ij->i", normals[keep], source_cross[usable][distinct][keep]) >= 0
    kept_faces = remapped[keep]
    kept_faces[~outward] = kept_faces[~outward, ::-1]
    unit_normals = normals[keep] / lengths[keep, None]
    unit_normals[~outward] *= -1

    facets = np.zeros(len(kept_faces), dtype=FACET)
    facets["vertices"] = kept_faces
    facets["normal"] = unit_normals
    return facets


def main() -> None:
    source = SCENE_DIR / "assets"
    destination = SCENE_DIR / "assets_lod"
    paths = sorted(source.glob("*.stl"))
    if not paths:
        raise FileNotFoundError(f"No STL assets found in {source}")
    destination.mkdir(exist_ok=True)
    total_original = total_lod = 0
    print(f"{'Mesh':37} {'Original':>8} {'LOD':>8} {'Reduction':>10} {'Cell/diag':>10}")
    for path in paths:
        original = read_binary_stl(path)
        fraction = CELL_FRACTIONS[path.stem]
        lod = cluster_vertices(original["vertices"], fraction)
        header = b"SO-101 voxel clustered LOD".ljust(80, b"\0")
        output = destination / path.name
        output.write_bytes(header + struct.pack("<I", len(lod)) + lod.tobytes())
        read_binary_stl(output)
        total_original += len(original)
        total_lod += len(lod)
        reduction = 1 - len(lod) / len(original)
        print(f"{path.stem:37} {len(original):8,d} {len(lod):8,d} {reduction:10.1%} {fraction:10.3%}")
    reduction = 1 - total_lod / total_original
    print(f"{'Total':37} {total_original:8,d} {total_lod:8,d} {reduction:10.1%}")


if __name__ == "__main__":
    main()
