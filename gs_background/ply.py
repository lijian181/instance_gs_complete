"""Small strict standard Gaussian PLY reader. No torch or pickle dependency."""
from pathlib import Path
import math
import re

import numpy as np


BASE = ["x", "y", "z", "opacity"]
for prefix, count in (("scale", 3), ("rot", 4), ("f_dc", 3)):
    BASE.extend(f"{prefix}_{k}" for k in range(count))
C0 = 1 / math.sqrt(4 * math.pi)


def fields(rows, prefix, count):
    names = [f"{prefix}_{k}" for k in range(count)] if prefix else list("xyz")
    return np.column_stack([rows[n] for n in names]).astype(float, copy=False)


def xyz(rows):
    return fields(rows, "", 3)


def dc(rows):
    return fields(rows, "f_dc", 3) * C0 + 0.5


def set_dc(rows, values, index=slice(None)):
    for i in range(3):
        rows[f"f_dc_{i}"][index] = (values[:, i] - 0.5) / C0


def opacity(rows):
    return 1.0 / (1.0 + np.exp(-np.clip(rows["opacity"].astype(float), -70, 70)))


def validate(rows):
    if set(BASE).difference(rows.dtype.names):
        raise ValueError("Missing standard 3DGS vertex properties")
    rest = [n for n in rows.dtype.names if n.startswith("f_rest_")]
    if len(rest) not in (0, 9, 24, 45) or set(rest) != {f"f_rest_{i}" for i in range(len(rest))}:
        raise ValueError("Expected complete channel-major SH, degree 0 through 3")
    for begin in range(0, len(rows), 65536):
        batch = rows[begin:begin+65536]
        if any(not np.isfinite(batch[name]).all() for name in rows.dtype.names):
            raise ValueError("Non-finite PLY values")
        if np.any(np.linalg.norm(fields(batch, "rot", 4), axis=1) < 1e-12):
            raise ValueError("Zero quaternion")


def load(path):
    path = Path(path)
    with path.open("rb") as stream:
        if stream.readline(64).strip() != b"ply":
            raise ValueError("Missing PLY header")
        dtype, count, encoded = [], None, False
        for _ in range(1024):
            tokens = stream.readline(8192).decode("ascii").split()
            if not tokens:
                raise ValueError("Truncated PLY header")
            if tokens == ["end_header"]:
                break
            if tokens[0] in ("comment", "obj_info"):
                continue
            if tokens == ["format", "binary_little_endian", "1.0"] and not encoded:
                encoded = True
            elif tokens[:2] == ["element", "vertex"] and count is None and len(tokens) == 3:
                count = int(tokens[2])
            elif (tokens[0] == "property" and len(tokens) == 3 and count is not None
                  and tokens[1] in ("float", "float32", "double", "float64")
                  and re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", tokens[2])):
                dtype.append((tokens[2], "<f8" if tokens[1] in ("double", "float64") else "<f4"))
            else:
                raise ValueError("Only vertex-only binary little-endian floating-point splats are supported")
        else:
            raise ValueError("Header too long")
        offset = stream.tell()
    fmt = np.dtype(dtype)
    if not encoded or count is None or count <= 0 or not fmt.names:
        raise ValueError("Empty or unsupported PLY")
    if path.stat().st_size != offset + count * fmt.itemsize:
        raise ValueError("Vertex count and file size disagree")
    rows = np.asarray(np.memmap(path, mode="r", dtype=fmt, offset=offset, shape=(count,)))
    validate(rows)
    return rows


def save(path, rows):
    """Preserve all property names and order. Refuse overwrite."""
    if not len(rows):
        raise ValueError("Will not export an empty patch")
    validate(rows)
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(rows)}"]
    for name in rows.dtype.names:
        t = "double" if rows.dtype[name].itemsize == 8 else "float"
        header.append(f"property {t} {name}")
    header.append("end_header")
    with Path(path).open("xb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        rows.tofile(stream)
