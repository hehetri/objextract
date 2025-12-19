"""
Re‑encrypt a Wavefront OBJ back into the binary layout used by the supplied
`.obj` sample.  This complements `decrypt_obj.py` by locating the same two
float runs (positions + normals) inside a template binary file and replacing
their contents with data parsed from a plain OBJ.

Because the binary container stores only flat float arrays, face indices are
ignored; only per‑vertex positions and normals are written.
"""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


def _find_float_runs(
    data: bytes, *, threshold: float = 1e6, min_floats: int = 30
) -> List[Tuple[int, List[float]]]:
    floats = [
        struct.unpack_from("<f", data, offset)[0]
        for offset in range(0, len(data) // 4 * 4, 4)
    ]
    runs: List[Tuple[int, List[float]]] = []
    start = None

    for idx, value in enumerate(floats):
        valid = math.isfinite(value) and abs(value) <= threshold
        if valid and start is None:
            start = idx
        elif not valid and start is not None:
            end = idx
            if end - start >= min_floats:
                runs.append((start * 4, floats[start:end]))
            start = None

    if start is not None and len(floats) - start >= min_floats:
        runs.append((start * 4, floats[start:]))

    runs.sort(key=lambda item: len(item[1]), reverse=True)
    return runs


def _span(values: Sequence[float]) -> float:
    return max((abs(v) for v in values), default=0.0)


def _chunk3(values: Sequence[float]) -> Iterable[Tuple[float, float, float]]:
    if len(values) % 3:
        raise ValueError("float run length is not divisible by 3")
    for idx in range(0, len(values), 3):
        yield values[idx], values[idx + 1], values[idx + 2]


def _pack_floats(values: Sequence[float]) -> bytes:
    return b"".join(struct.pack("<f", v) for v in values)


def _parse_obj(path: Path) -> Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]:
    vertices: List[Tuple[float, float, float]] = []
    normals: List[Tuple[float, float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            vertices.append(tuple(map(float, parts[1:4])))  # type: ignore[arg-type]
        elif parts[0] == "vn" and len(parts) >= 4:
            normals.append(tuple(map(float, parts[1:4])))  # type: ignore[arg-type]
    return vertices, normals


def encrypt_binary_obj(
    template_path: Path,
    obj_path: Path,
    dest: Path,
    *,
    threshold: float = 1e6,
    positions_offset: Optional[int] = None,
) -> None:
    template = bytearray(template_path.read_bytes())
    runs = _find_float_runs(template, threshold=threshold)
    if len(runs) < 2:
        raise RuntimeError("Template binary does not expose two float runs.")

    first_offset, first = runs[0]
    second_offset, second = runs[1]

    def normalize(offset: int, values: List[float]) -> Tuple[int, List[float]]:
        usable = len(values) - (len(values) % 3)
        if usable != len(values):
            values = values[:usable]
        return offset, values

    first_offset, first = normalize(first_offset, first)
    second_offset, second = normalize(second_offset, second)

    if positions_offset is not None:
        candidates = {
            first_offset: (first_offset, first),
            second_offset: (second_offset, second),
        }
        if positions_offset not in candidates:
            raise RuntimeError(
                f"Requested positions offset {positions_offset} was not found in detected runs."
            )
        pos_offset, pos_template = candidates[positions_offset]
        norm_offset, norm_template = (
            (second_offset, second) if pos_template is first else (first_offset, first)
        )
    else:
        pos_offset, pos_template = max(
            [(first_offset, first), (second_offset, second)], key=lambda item: item[0]
        )
        norm_offset, norm_template = min(
            [(first_offset, first), (second_offset, second)], key=lambda item: item[0]
        )

    vertices, normals = _parse_obj(obj_path)
    if not vertices:
        raise RuntimeError("OBJ contains no vertex positions.")

    vertex_count = len(pos_template) // 3
    if len(vertices) != vertex_count:
        raise RuntimeError(
            f"Vertex count mismatch: template expects {vertex_count}, OBJ has {len(vertices)}."
        )

    if normals and len(normals) != vertex_count:
        raise RuntimeError(
            f"Normal count mismatch: template expects {vertex_count}, OBJ has {len(normals)}."
        )

    # If normals are missing, preserve the existing ones from the template.
    if not normals:
        normals = list(_chunk3(norm_template))

    pos_bytes = _pack_floats([coord for v in vertices for coord in v])
    norm_bytes = _pack_floats([coord for n in normals for coord in n])

    template[pos_offset : pos_offset + len(pos_bytes)] = pos_bytes
    template[norm_offset : norm_offset + len(norm_bytes)] = norm_bytes

    dest.write_bytes(template)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encrypt a Wavefront OBJ back into the custom binary format."
    )
    parser.add_argument("template", type=Path, help="Binary .obj template to overwrite")
    parser.add_argument("obj", type=Path, help="Wavefront OBJ with positions/normals")
    parser.add_argument("dest", type=Path, help="Path for the newly encrypted binary")
    parser.add_argument(
        "--threshold",
        type=float,
        default=1e6,
        help="Absolute float threshold used to locate the float runs (default: 1e6).",
    )
    parser.add_argument(
        "--positions-offset",
        type=int,
        help="Manually pick the byte offset that should be treated as the positions run.",
    )
    args = parser.parse_args()
    encrypt_binary_obj(
        args.template,
        args.obj,
        args.dest,
        threshold=args.threshold,
        positions_offset=args.positions_offset,
    )


if __name__ == "__main__":
    main()
