"""
Decrypt the custom binary `.obj` file shipped with this repository into a
Wavefront OBJ so it can be inspected in common 3D tools.

The binary layout in this sample contains two large contiguous runs of
32‑bit floats:

* one run holds vertex positions
* the other holds vertex normals

Values outside those runs are padded with MSVC debug fill bytes (0xCC/0xCD)
and header data we leave untouched.  Because we only need to locate the two
float runs, the script works heuristically: it scans the file for the two
longest stretches of finite floats smaller than a configurable threshold.

Usage:
    python decrypt_obj.py aura_220.obj aura_220_decrypted.obj [--auto-faces]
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
    """
    Scan the byte buffer for runs of little‑endian floats whose absolute value
    stays below `threshold`.  Returns a list of (byte_offset, float_values)
    sorted by descending run length.
    """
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


def decrypt_binary_obj(
    source: Path,
    dest: Path,
    *,
    threshold: float = 1e6,
    auto_faces: bool = False,
    positions_offset: Optional[int] = None,
) -> None:
    data = source.read_bytes()
    runs = _find_float_runs(data, threshold=threshold)
    if len(runs) < 2:
        raise RuntimeError("Expected at least two float runs (positions + normals).")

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
        candidates = {first_offset: (first_offset, first), second_offset: (second_offset, second)}
        if positions_offset not in candidates:
            raise RuntimeError(
                f"Requested positions offset {positions_offset} was not found in detected runs."
            )
        pos_offset, positions = candidates[positions_offset]
        # normals are whichever run is left
        norm_offset, normals = (
            (second_offset, second) if positions is first else (first_offset, first)
        )
    else:
        # Default heuristic: positions block is deeper in the file than normals.
        (pos_offset, positions), (norm_offset, normals) = sorted(
            [(first_offset, first), (second_offset, second)], key=lambda item: item[0], reverse=True
        )

    vertex_count = len(positions) // 3

    if len(normals) // 3 != vertex_count:
        raise RuntimeError(
            f"Positions ({vertex_count}) and normals ({len(normals)//3}) count mismatch."
        )

    lines = [
        f"# Decrypted from {source.name}",
        f"# positions offset: {pos_offset} bytes",
        f"# normals offset: {norm_offset} bytes",
    ]

    for x, y, z in _chunk3(positions):
        lines.append(f"v {x:.9f} {y:.9f} {z:.9f}")

    for nx, ny, nz in _chunk3(normals):
        lines.append(f"vn {nx:.9f} {ny:.9f} {nz:.9f}")

    if auto_faces:
        for idx in range(0, vertex_count - vertex_count % 3, 3):
            a, b, c = idx + 1, idx + 2, idx + 3
            lines.append(f"f {a}//{a} {b}//{b} {c}//{c}")

    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Decrypt the custom binary OBJ into a standard Wavefront OBJ."
    )
    parser.add_argument("source", type=Path, help="Encrypted binary .obj file")
    parser.add_argument("dest", type=Path, help="Path to write the Wavefront OBJ")
    parser.add_argument(
        "--threshold",
        type=float,
        default=1e6,
        help="Absolute float value threshold used to detect vertex runs (default: 1e6).",
    )
    parser.add_argument(
        "--auto-faces",
        action="store_true",
        help="Emit faces by connecting every three consecutive vertices.",
    )
    parser.add_argument(
        "--positions-offset",
        type=int,
        help="Manually pick the byte offset that should be treated as the positions run.",
    )
    args = parser.parse_args()
    decrypt_binary_obj(
        args.source,
        args.dest,
        threshold=args.threshold,
        auto_faces=args.auto_faces,
        positions_offset=args.positions_offset,
    )


if __name__ == "__main__":
    main()
