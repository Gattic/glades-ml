#!/usr/bin/env python3
"""Reduce the raw external datasets to small text tables for bench_qnn_eval.

Standard library only. Input files are fetched by fetch_datasets.sh into
RAW_DIR; every table is written to OUT_DIR as

    # free-form description
    <rows> <cols> [extra integers]
    <optional extra line>
    row ...

Subsampling is seeded, so the tables are reproducible from the raw files.

Usage: prep_datasets.py --raw-dir RAW_DIR --out-dir OUT_DIR [--only LIST]
       LIST is a comma-separated subset of: md17, qm9, broad, modelnet
"""
import argparse
import ast
import math
import os
import random
import struct
import sys
import tarfile
import zipfile
import zlib

MD17_MOLECULES = ("ethanol", "aspirin", "malonaldehyde", "uracil")
MD17_FRAMES = 4000

QM9_MAX_ATOMS = 29
QM9_SMALL_KEEP = 6000  # molecules with <= 8 heavy atoms
QM9_LARGE_KEEP = 1500  # molecules with 9 heavy atoms
HARTREE_TO_EV = 27.211386
SPECIES = {"H": 1, "C": 2, "N": 3, "O": 4, "F": 5}
ATOMIC_NUMBER = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}

BROAD_TRIALS = (
    ("01_undisturbed_slow_rotation_A", "slow"),
    ("02_undisturbed_slow_rotation_B", "slow"),
    ("03_undisturbed_slow_rotation_C", "slow"),
    ("06_undisturbed_fast_rotation_A", "fast"),
    ("07_undisturbed_fast_rotation_B", "fast"),
)
BROAD_SEGMENTS = 8
BROAD_SEGMENT_SAMPLES = 16
BROAD_WINDOWS_PER_TRIAL = 1200

MODELNET_POINTS = 32
MODELNET_TRAIN_PER_CLASS = 80
MODELNET_TEST_PER_CLASS = 20


def write_table(path, description, rows, extra_ints=(), extra_line=None):
    cols = len(rows[0]) if rows else 0
    with open(path, "w", encoding="ascii") as fh:
        fh.write("# %s\n" % description)
        fh.write(" ".join(str(v) for v in (len(rows), cols) + tuple(extra_ints)) + "\n")
        if extra_line is not None:
            fh.write(extra_line + "\n")
        for row in rows:
            fh.write(" ".join("%.7g" % v for v in row) + "\n")
    print("wrote %s: %d rows x %d cols" % (path, len(rows), cols))


# --------------------------------------------------------------------- MD17
def read_npy(zf, name):
    """Returns (shape, fortran_order, descr, raw little-endian payload)."""
    data = zf.read(name)
    major = data[6]
    if major == 1:
        hlen = struct.unpack_from("<H", data, 8)[0]
        start = 10
    else:
        hlen = struct.unpack_from("<I", data, 8)[0]
        start = 12
    header = ast.literal_eval(data[start:start + hlen].decode("latin1"))
    return header["shape"], header["fortran_order"], header["descr"], memoryview(data)[start + hlen:]


def prep_md17(raw_dir, out_dir):
    for molecule in MD17_MOLECULES:
        path = os.path.join(raw_dir, "md17_%s.npz" % molecule)
        with zipfile.ZipFile(path) as zf:
            eshape, _, edescr, ebuf = read_npy(zf, "E.npy")
            rshape, rfortran, rdescr, rbuf = read_npy(zf, "R.npy")
            fshape, ffortran, fdescr, fbuf = read_npy(zf, "F.npy")
            _, _, zdescr, zbuf = read_npy(zf, "z.npy")
        if edescr != "<f8" or rdescr != "<f8" or fdescr != "<f8" or zdescr != "|u1":
            raise SystemExit("unexpected MD17 dtypes in %s" % path)
        frames, atoms = rshape[0], rshape[1]
        if rshape != fshape or eshape[0] != frames:
            raise SystemExit("inconsistent MD17 shapes in %s" % path)
        z = list(bytes(zbuf[:atoms]))

        def element(buf, fortran, n, a, c):
            flat = (n + frames * (a + atoms * c)) if fortran else ((n * atoms + a) * 3 + c)
            return struct.unpack_from("<d", buf, flat * 8)[0]

        rng = random.Random(17)
        picked = sorted(rng.sample(range(frames), MD17_FRAMES))
        rows = []
        for n in picked:
            row = [struct.unpack_from("<d", ebuf, n * 8)[0]]
            for a in range(atoms):
                row.extend(element(rbuf, rfortran, n, a, c) for c in range(3))
            for a in range(atoms):
                row.extend(element(fbuf, ffortran, n, a, c) for c in range(3))
            rows.append(row)
        write_table(os.path.join(out_dir, "md17_%s.txt" % molecule),
                    "MD17 %s (sgdml.org), %d of %d frames: E [kcal/mol], R [A] x%d, F [kcal/mol/A] x%d; "
                    "line 3 = atomic numbers" % (molecule, MD17_FRAMES, frames, atoms, atoms),
                    rows, extra_ints=(atoms,), extra_line=" ".join(str(v) for v in z))


# ---------------------------------------------------------------------- QM9
def iter_sdf_molecules(fh):
    """Yields (name, atoms [(symbol, x, y, z)], bonds [(i, j, order)]) per V2000 block."""
    block = []
    for raw in fh:
        line = raw.decode("latin1").rstrip("\n").rstrip("\r")
        if line.startswith("$$$$"):
            if len(block) >= 4:
                try:
                    natoms, nbonds = int(block[3][0:3]), int(block[3][3:6])
                    atoms = []
                    for l in block[4:4 + natoms]:
                        atoms.append((l[31:34].strip(), float(l[0:10]), float(l[10:20]), float(l[20:30])))
                    bonds = []
                    for l in block[4 + natoms:4 + natoms + nbonds]:
                        bonds.append((int(l[0:3]) - 1, int(l[3:6]) - 1, int(l[6:9])))
                    yield block[0].strip(), atoms, bonds
                except (ValueError, IndexError):
                    pass
            block = []
        else:
            block.append(line)


CHIRALITY_DEPTH = 6
CHIRALITY_KEEP = 6000


def branch_key(atoms, adjacency, centre, start):
    """Constitutional key of the substituent that starts at `start`.

    The substituent is expanded as a tree (no atom repeats along a path, the
    centre is excluded); a bond of order k contributes k - 1 duplicate atoms
    of the same element, as in the CIP hierarchical digraph. The key is the
    list, sphere by sphere, of the atomic numbers found there in descending
    order, so keys compare like CIP rule 1 applied to whole spheres.
    """
    key = []
    frontier = [(start, (centre, start))]
    duplicates = []
    for _ in range(CHIRALITY_DEPTH):
        sphere = [ATOMIC_NUMBER[atoms[n][0]] for n, _ in frontier] + duplicates
        if not sphere:
            break
        key.append(tuple(sorted(sphere, reverse=True)))
        next_frontier, duplicates = [], []
        for n, path in frontier:
            for m, order in adjacency[n]:
                if m == path[-2]:
                    # The bond we arrived through: only its duplicate atoms count.
                    duplicates.extend([ATOMIC_NUMBER[atoms[m][0]]] * (order - 1))
                    continue
                if m in path:
                    continue
                next_frontier.append((m, path + (m,)))
                duplicates.extend([ATOMIC_NUMBER[atoms[m][0]]] * (order - 1))
        frontier = next_frontier
    return tuple(key)


def chirality_records(atoms, bonds):
    """Tetrahedral carbon stereocentres with four constitutionally different substituents.

    Substituents are ranked by branch_key (highest first). With the lowest
    ranked substituent pointing away, chi = +1 when the other three run
    clockwise and -1 when they run counter-clockwise; a mirror image always
    has the opposite chi. Whenever sphere-wise atomic-number comparison
    decides the CIP ranking, chi = +1 is the R descriptor. Returns rows
    [chi, (species, dx, dy, dz) for the three highest-ranked neighbours].
    """
    adjacency = {}
    for i, j, order in bonds:
        adjacency.setdefault(i, []).append((j, order))
        adjacency.setdefault(j, []).append((i, order))
    out = []
    for c, (symbol, cx, cy, cz) in enumerate(atoms):
        nb = [n for n, _ in adjacency.get(c, [])]
        if symbol != "C" or len(nb) != 4:
            continue
        keys = dict((n, branch_key(atoms, adjacency, c, n)) for n in nb)
        if len(set(keys.values())) != 4:
            continue
        ranked = sorted(nb, key=lambda n: keys[n], reverse=True)
        a, b, cc = [(atoms[n][1] - cx, atoms[n][2] - cy, atoms[n][3] - cz) for n in ranked[:3]]
        triple = (a[0] * (b[1] * cc[2] - b[2] * cc[1])
                  - a[1] * (b[0] * cc[2] - b[2] * cc[0])
                  + a[2] * (b[0] * cc[1] - b[1] * cc[0]))
        row = [1.0 if triple < 0.0 else -1.0]
        for n, v in zip(ranked[:3], (a, b, cc)):
            row.extend((float(SPECIES[atoms[n][0]]),) + v)
        out.append(row)
    return out


def prep_qm9(raw_dir, out_dir):
    path = os.path.join(raw_dir, "gdb9.tar.gz")
    props = {}
    with tarfile.open(path, "r:gz") as tar:
        members = dict((os.path.basename(m.name), m) for m in tar.getmembers())
        csv = tar.extractfile(members["gdb9.sdf.csv"]).read().decode("ascii").splitlines()
        col = dict((name, i) for i, name in enumerate(csv[0].split(",")))
        for line in csv[1:]:
            f = line.split(",")
            props[f[col["mol_id"]]] = (float(f[col["mu"]]), float(f[col["gap"]]) * HARTREE_TO_EV,
                                       float(f[col["u0_atom"]]))

        rng = random.Random(29)
        small, large, chiral = [], [], []
        seen_small = seen_large = seen_chiral = 0
        for name, atoms, bonds in iter_sdf_molecules(tar.extractfile(members["gdb9.sdf"])):
            if name not in props or len(atoms) > QM9_MAX_ATOMS:
                continue
            if any(sym not in SPECIES for sym, _, _, _ in atoms):
                continue
            for record in chirality_records(atoms, bonds):
                seen_chiral += 1
                if len(chiral) < CHIRALITY_KEEP:
                    chiral.append(record)
                else:
                    k = rng.randrange(seen_chiral)
                    if k < CHIRALITY_KEEP:
                        chiral[k] = record
            heavy = sum(1 for sym, _, _, _ in atoms if sym != "H")
            cx = sum(a[1] for a in atoms) / len(atoms)
            cy = sum(a[2] for a in atoms) / len(atoms)
            cz = sum(a[3] for a in atoms) / len(atoms)
            mu, gap, u0 = props[name]
            row = [float(len(atoms)), float(heavy), mu, gap, u0]
            for sym, x, y, z in atoms:
                row.extend((float(SPECIES[sym]), x - cx, y - cy, z - cz))
            row.extend([0.0] * (4 * (QM9_MAX_ATOMS - len(atoms))))
            # Reservoir sampling per pool keeps the pass streaming.
            if heavy <= 8:
                seen_small += 1
                if len(small) < QM9_SMALL_KEEP:
                    small.append(row)
                else:
                    k = rng.randrange(seen_small)
                    if k < QM9_SMALL_KEEP:
                        small[k] = row
            elif heavy == 9:
                seen_large += 1
                if len(large) < QM9_LARGE_KEEP:
                    large.append(row)
                else:
                    k = rng.randrange(seen_large)
                    if k < QM9_LARGE_KEEP:
                        large[k] = row

    write_table(os.path.join(out_dir, "qm9_subset.txt"),
                "QM9 (gdb9.sdf, DeepChem mirror): natoms, heavy atoms, mu [D], HOMO-LUMO gap [eV], "
                "U0 atomization [kcal/mol], then %d x (species 1..5 = H,C,N,O,F; 0 = padding, "
                "centred x, y, z [A]); first %d rows have <= 8 heavy atoms (of %d), the rest 9 (of %d)"
                % (QM9_MAX_ATOMS, len(small), seen_small, seen_large),
                small + large, extra_ints=(len(small),))
    rng.shuffle(chiral)
    write_table(os.path.join(out_dir, "qm9_chirality.txt"),
                "QM9 tetrahedral carbon stereocentres (%d of %d): chi (+1 clockwise / -1 counter-clockwise "
                "for the three highest-ranked substituents seen with the lowest one pointing away; ranking by "
                "sphere-wise atomic numbers), then those three neighbours as (species, bond vector [A])"
                % (len(chiral), seen_chiral),
                chiral)


# -------------------------------------------------------------------- BROAD
def read_mat_arrays(path):
    """Minimal MATLAB 5 reader for real double matrices (zlib-compressed elements)."""
    data = open(path, "rb").read()
    arrays = {}
    off = 128

    def tag(buf, p):
        t, n = struct.unpack_from("<II", buf, p)
        if t >> 16:
            return t & 0xFFFF, t >> 16, p + 4, p + 8
        return t, n, p + 8, p + 8 + ((n + 7) // 8) * 8

    while off < len(data):
        t, n = struct.unpack_from("<II", data, off)
        payload = data[off + 8:off + 8 + n]
        off += 8 + n
        if t == 15:
            payload = zlib.decompress(payload)
            t, n = struct.unpack_from("<II", payload, 0)
            payload = payload[8:8 + n]
        if t != 14:
            continue
        _, _, d0, p = tag(payload, 0)
        cls = struct.unpack_from("<I", payload, d0)[0] & 0xFF
        _, n, d0, p = tag(payload, p)
        dims = struct.unpack_from("<%di" % (n // 4), payload, d0)
        _, n, d0, p = tag(payload, p)
        name = payload[d0:d0 + n].decode("ascii")
        if cls != 6:
            continue
        t, n, d0, _ = tag(payload, p)
        if t != 9:
            continue
        values = struct.unpack_from("<%dd" % (n // 8), payload, d0)
        rows, cols = dims[0], dims[1]
        # MATLAB stores column-major.
        arrays[name] = [[values[r + rows * c] for c in range(cols)] for r in range(rows)]
    return arrays


def quat_mul(a, b):
    return (a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0])


def quat_conj(q):
    return (q[0], -q[1], -q[2], -q[3])


def rotor(phi):
    angle = math.sqrt(phi[0] ** 2 + phi[1] ** 2 + phi[2] ** 2)
    if angle < 1e-12:
        return (1.0, 0.5 * phi[0], 0.5 * phi[1], 0.5 * phi[2])
    s = math.sin(0.5 * angle) / angle
    return (math.cos(0.5 * angle), s * phi[0], s * phi[1], s * phi[2])


def rotation_angle_deg(a, b):
    dot = abs(sum(x * y for x, y in zip(a, b)))
    return math.degrees(2.0 * math.acos(min(1.0, dot)))


def prep_broad(raw_dir, out_dir):
    window = BROAD_SEGMENTS * BROAD_SEGMENT_SAMPLES
    for trial, speed in BROAD_TRIALS:
        m = read_mat_arrays(os.path.join(raw_dir, "broad_%s.mat" % trial))
        gyr, quat = m["imu_gyr"], m["opt_quat"]
        dt = 1.0 / m["sampling_rate"][0][0]
        starts = []
        for s in range(0, len(gyr) - window, BROAD_SEGMENT_SAMPLES):
            if all(math.isfinite(v) for v in quat[s]) and all(math.isfinite(v) for v in quat[s + window]):
                starts.append(s)
        rng = random.Random(41)
        if len(starts) > BROAD_WINDOWS_PER_TRIAL:
            starts = sorted(rng.sample(starts, BROAD_WINDOWS_PER_TRIAL))
        rows, errors = [], []
        for s in starts:
            row, total = [], (1.0, 0.0, 0.0, 0.0)
            for seg in range(BROAD_SEGMENTS):
                lo = s + seg * BROAD_SEGMENT_SAMPLES
                phi = [sum(gyr[i][c] for i in range(lo, lo + BROAD_SEGMENT_SAMPLES)) * dt for c in range(3)]
                r = rotor(phi)
                row.extend(r)
                total = quat_mul(total, r)
            # Body-frame attitude increment over the window.
            rel = quat_mul(quat_conj(quat[s]), quat[s + window])
            norm = math.sqrt(sum(v * v for v in rel))
            rel = tuple(v / norm for v in rel)
            if rel[0] < 0.0:
                rel = tuple(-v for v in rel)
            errors.append(rotation_angle_deg(total, rel))
            row.extend(rel)
            rows.append(row)
        errors.sort()
        median = errors[len(errors) // 2]
        # The segment rotors must compose to the optical increment up to sensor
        # error; a large median means the frame convention is wrong.
        if median > 5.0:
            raise SystemExit("BROAD %s: gyro integration disagrees with ground truth (median %.2f deg)"
                             % (trial, median))
        write_table(os.path.join(out_dir, "broad_%s.txt" % trial),
                    "BROAD %s (%s rotation): %d gyro-segment rotors (%d samples at %.1f Hz each) then the "
                    "optical ground-truth attitude increment (w, x, y, z); plain gyro integration median "
                    "error %.3f deg" % (trial, speed, BROAD_SEGMENTS, BROAD_SEGMENT_SAMPLES, 1.0 / dt, median),
                    rows)


# --------------------------------------------------------------- ModelNet10
def parse_off(text):
    tokens = text.split()
    if tokens[0] == "OFF":
        pos = 1
    elif tokens[0].startswith("OFF"):  # "OFF490 518 0" without the newline
        tokens[0] = tokens[0][3:]
        pos = 0
    else:
        raise ValueError("not an OFF file")
    nv, nf = int(tokens[pos]), int(tokens[pos + 1])
    pos += 3
    verts = [(float(tokens[pos + 3 * i]), float(tokens[pos + 3 * i + 1]), float(tokens[pos + 3 * i + 2]))
             for i in range(nv)]
    pos += 3 * nv
    tris = []
    for _ in range(nf):
        n = int(tokens[pos])
        idx = [int(tokens[pos + 1 + k]) for k in range(n)]
        pos += 1 + n
        for k in range(1, n - 1):
            tris.append((idx[0], idx[k], idx[k + 1]))
    return verts, tris


def sample_surface(verts, tris, count, rng):
    """Area-weighted surface samples, centred and scaled to unit RMS radius."""
    areas = []
    for a, b, c in tris:
        ux, uy, uz = (verts[b][i] - verts[a][i] for i in range(3))
        vx, vy, vz = (verts[c][i] - verts[a][i] for i in range(3))
        areas.append(0.5 * math.sqrt((uy * vz - uz * vy) ** 2 + (uz * vx - ux * vz) ** 2 + (ux * vy - uy * vx) ** 2))
    if sum(areas) <= 0.0:
        raise ValueError("degenerate mesh")
    points = []
    for a, b, c in rng.choices(tris, weights=areas, k=count):
        r1, r2 = math.sqrt(rng.random()), rng.random()
        w = (1.0 - r1, r1 * (1.0 - r2), r1 * r2)
        points.append(tuple(w[0] * verts[a][i] + w[1] * verts[b][i] + w[2] * verts[c][i] for i in range(3)))
    centre = [sum(p[i] for p in points) / count for i in range(3)]
    points = [tuple(p[i] - centre[i] for i in range(3)) for p in points]
    rms = math.sqrt(sum(p[0] ** 2 + p[1] ** 2 + p[2] ** 2 for p in points) / count)
    return [tuple(v / rms for v in p) for p in points]


def prep_modelnet(raw_dir, out_dir):
    rng = random.Random(53)
    with zipfile.ZipFile(os.path.join(raw_dir, "ModelNet10.zip")) as zf:
        files = {}
        for name in zf.namelist():
            parts = name.split("/")
            if len(parts) == 4 and parts[0] == "ModelNet10" and parts[3].endswith(".off"):
                files.setdefault((parts[1], parts[2]), []).append(name)
        classes = sorted(set(k[0] for k in files))
        for split, per_class in (("train", MODELNET_TRAIN_PER_CLASS), ("test", MODELNET_TEST_PER_CLASS)):
            rows = []
            for label, cls in enumerate(classes):
                kept = 0
                for name in sorted(files[(cls, split)]):
                    if kept == per_class:
                        break
                    try:
                        verts, tris = parse_off(zf.read(name).decode("ascii", "replace"))
                        points = sample_surface(verts, tris, MODELNET_POINTS, rng)
                    except (ValueError, IndexError):
                        continue
                    row = [float(label)]
                    for p in points:
                        row.extend(p)
                    rows.append(row)
                    kept += 1
            write_table(os.path.join(out_dir, "modelnet10_%s.txt" % split),
                        "ModelNet10 %s subset (%d per class): class id, then %d area-weighted surface "
                        "points (x, y, z), centred, unit RMS radius; classes: %s"
                        % (split, per_class, MODELNET_POINTS, " ".join(classes)),
                        rows, extra_ints=(len(classes), MODELNET_POINTS))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--only", default="md17,qm9,broad,modelnet")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    steps = {"md17": prep_md17, "qm9": prep_qm9, "broad": prep_broad, "modelnet": prep_modelnet}
    for name in args.only.split(","):
        if name not in steps:
            raise SystemExit("unknown dataset: %s" % name)
        steps[name](args.raw_dir, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
