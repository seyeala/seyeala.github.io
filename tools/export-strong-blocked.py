#!/usr/bin/env python3
"""Write the data of "Strong, but Blocked" on ai-demo.html:

    python3 -I tools/export-strong-blocked.py PATH_TO_MECH-ENG-DNA

    data/strong-blocked.json       facts, checks, requirements, reasons, answers, history
    data/strong-blocked-mesh.bin   real bracket surface, six saved stress and movement fields

PATH is a checkout of https://github.com/seyeala/MECH-ENG-DNA at the commit below. It is only read.
Only Python 3.12+ is needed, no packages and no network. The same checkout gives the same bytes.

Numbers are read from the checkout, or computed here from its raw solver files and then compared
with the values saved there. Every quotation must occur word for word in the file it names, or the
script stops. Plain-word texts (REASONS, ARGUMENTS and so on) are written by hand below.

The binary is little endian: 8 bytes "SBMESH01", then the sections listed in the JSON. Whole
numbers of 16 bits; a real value is number * scale. Stress order: xx, yy, zz, xy, yz, zx (MPa).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import math
import re
import struct
import subprocess
import sys
from array import array
from itertools import product
from pathlib import Path

COMMIT = "693ff39fbc3309e1724e7d383d1f1f6d41042581"
REPO = "https://github.com/seyeala/MECH-ENG-DNA"
OUT = Path(__file__).resolve().parents[1] / "data"
CASES = ("fx", "fy", "fz", "tx", "my", "mz")
SIZES = (("bracket_h6", 6), ("bracket_h4p5", 4.5), ("bracket_h3p5", 3.5))

parser = argparse.ArgumentParser(description="Write the data of Strong, but Blocked.")
parser.add_argument("src", type=Path)
SRC = parser.parse_args().src.resolve()


def git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(SRC), *a], check=True, capture_output=True, text=True).stdout


assert git("rev-parse", "HEAD").strip() == COMMIT, "check out commit " + COMMIT
assert not git("status", "--porcelain", "--untracked-files=no").strip(), "the checkout was changed"
TRACKED = set(git("ls-files").splitlines())
USED: dict[str, str] = {}
CACHE: dict[str, bytes] = {}


def raw(path: str) -> bytes:
    """Bytes of a tracked source file; its SHA-256 goes into the JSON."""
    if path not in CACHE:
        assert path in TRACKED, path
        CACHE[path] = (SRC / path).read_bytes()
        USED[path] = hashlib.sha256(CACHE[path]).hexdigest()
    return CACHE[path]


def text(path: str) -> str:
    b = raw(path)
    return (lzma.decompress(b) if path.endswith(".xz") else b).decode()


def load(path: str):
    return json.loads(text(path))


def quote(path: str, words: str) -> dict:
    body = text(path)
    assert words in body, f"not in {path}: {words}"
    return {"text": words, "file": path, "line": body[: body.index(words)].count("\n") + 1}


def quotes(*pairs) -> list:
    return [quote(p, w) for p, w in pairs]


def close(a: float, b: float, rel: float = 1e-9) -> None:
    assert math.isclose(a, b, rel_tol=rel, abs_tol=1e-12), (a, b)


def sig(x: float, n: int = 4) -> float:
    return float(f"{x:.{n}g}")


NEXT, REQ, MAKE = "results/next_iteration.md", "requirement.md", "manufacturing/PRINT_AND_ASSEMBLY.md"
AI, REPORT, FEM = "AI_REFERENCE.md", "report/report.md", "fem/README.md"
LOG1, LOG2 = "logs/ci_20261119T210150_166971Z.log", "logs/ci_20261119T212645_389218Z.log"
V0, V2 = "evidence/v0_report_text.txt", "V2_CORRECTIVE_AUDIT.md"
design, summary = load("config/design.json"), load("results/ci_summary.json")

# ---- 1. Meshes and fields --------------------------------------------------------------------


def frd(path: str):
    """Stress (6) and displacement (3) per node of one solved case, as {node: row}."""
    out: dict = {"STRESS": {}, "DISP": {}}
    order: list = []
    name = None
    for line in text(path).splitlines():
        head = line[:3]
        if head == " -4":
            name = line.split()[1]
        elif head == " -5" and name == "STRESS":
            order.append(line.split()[1])
        elif head == " -3":
            name = None
        elif head == " -1" and name in out:
            n = 6 if name == "STRESS" else 3
            out[name][int(line[3:13])] = [float(line[13 + 12 * i : 25 + 12 * i]) for i in range(n)]
    assert order == ["SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX"], order
    return out["STRESS"], out["DISP"]


def mesh(label: str):
    """Nodes and outer faces (six nodes each, seen from outside) of a saved bracket mesh."""
    nodes, elements, mode = {}, [], ""
    for line in text(f"fem/{label}/common_mesh.inc.xz").splitlines():
        if line.startswith("*"):
            mode = line
        elif mode.startswith("*NODE"):
            w = line.split(",")
            nodes[int(w[0])] = tuple(float(x) for x in w[1:4])
        elif mode.startswith("*ELEMENT"):
            elements.append([int(x) for x in line.split(",")][1:])
    info = load(f"fem/{label}/summary.json")
    assert (len(nodes), len(elements)) == (info["nodes"], info["elements"])
    # corner, corner, corner, middle 1-2, 2-3, 3-1, and the fourth corner
    sides = ((0, 1, 2, 4, 5, 6, 3), (0, 3, 1, 7, 8, 4, 2), (1, 3, 2, 8, 9, 5, 0), (2, 3, 0, 9, 7, 6, 1))
    seen: dict = {}
    for e in elements:
        for s in sides:
            key = tuple(sorted(e[i] for i in s[:3]))
            if seen.pop(key, None) is None:
                seen[key] = [e[i] for i in s]
    faces = []
    for a, b, c, ab, bc, ca, inner in seen.values():
        p, q, r, t = (nodes[i] for i in (a, b, c, inner))
        u, v, w = ([y[i] - p[i] for i in range(3)] for y in (q, r, t))
        volume = sum(w[i] * (u[(i + 1) % 3] * v[(i + 2) % 3] - u[(i + 2) % 3] * v[(i + 1) % 3]) for i in range(3))
        faces.append([a, b, c, ab, bc, ca] if volume < 0 else [a, c, b, ca, bc, ab])
    assert 4 * len(faces) == info["surface_triangles"]
    return nodes, faces, info


def vm(s) -> float:
    a, b, c, d, e, f = s
    return math.sqrt(((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) / 2 + 3 * (d * d + e * e + f * f))


def eigen(s):
    """Eigenvalue of largest size and its unit vector (Jacobi rotations)."""
    m = [[s[0], s[3], s[5]], [s[3], s[1], s[4]], [s[5], s[4], s[2]]]
    v = [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]
    for _ in range(30):
        p, q = max(((0, 1), (0, 2), (1, 2)), key=lambda i: abs(m[i[0]][i[1]]))
        if abs(m[p][q]) < 1e-15:
            break
        th = (m[q][q] - m[p][p]) / (2 * m[p][q])
        t = math.copysign(1, th) / (abs(th) + math.hypot(th, 1))
        c = 1 / math.hypot(t, 1)
        n = t * c
        for k in range(3):
            m[k][p], m[k][q] = c * m[k][p] - n * m[k][q], n * m[k][p] + c * m[k][q]
        for k in range(3):
            m[p][k], m[q][k] = c * m[p][k] - n * m[q][k], n * m[p][k] + c * m[q][k]
        for k in range(3):
            v[k][p], v[k][q] = c * v[k][p] - n * v[k][q], n * v[k][p] + c * v[k][q]
    i = max(range(3), key=lambda k: abs(m[k][k]))
    return m[i][i], [v[k][i] for k in range(3)]


def bound(v) -> float:
    return math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + v[3] + math.hypot(v[4], v[5])


nodes, faces, fine = mesh("bracket_h3p5")
stress, moved = zip(*(frd(f"fem/bracket_h3p5/{c}.frd.xz") for c in CASES))
# Corners first, then the middle node of each edge in the order the faces first use it. So the file
# needs only three numbers per face: the reader can count the middle nodes the same way.
ids = sorted({n for f in faces for n in f[:3]})
ids += list(dict.fromkeys(n for f in faces for n in f[3:]))
place = {n: i for i, n in enumerate(ids)}
assert len(place) == len(ids) == len({n for f in faces for n in f})
size = lambda v: math.sqrt(sum(x * x for x in v))  # noqa: E731
measures = {
    "vm": [{n: vm(s) for n, s in stress[k].items()} for k in range(6)],
    "principal": [{n: abs(eigen(s)[0]) for n, s in stress[k].items()} for k in range(6)],
    "displacement": [{n: size(u) for n, u in moved[k].items()} for k in range(6)],
}
cases = []
UNITS = {"f": "N", "t": "N mm", "m": "N mm"}
NAMES = {
    "fx": ("Push or pull", "Along the tube. Plus pulls away from the wall."),
    "fy": ("Sideways force", "Across the wall. Plus is to the right when you face the wall."),
    "fz": ("Up or down force", "Plus is up, minus is down."),
    "tx": ("Twist", "Turns the plug around the length of the tube."),
    "my": ("Up or down bend", "Plus tips the free end down."),
    "mz": ("Sideways bend", "Plus swings the free end to the right when you face the wall."),
}
for k, c in enumerate(CASES):
    saved = load(f"fem/bracket_h3p5/{c}.json")
    assert saved["finished"] and saved["returncode"] == 0
    close(max(measures["vm"][k].values()), saved["max_nodal_vm_MPa"])
    close(max(measures["displacement"][k].values()), saved["max_displacement_mm"])
    d = design["loads"]
    top = d["bracket_force_envelope_N"] if k < 3 else d["bracket_torsion_envelope_Nmm"] if k == 3 else d["bracket_transverse_moment_envelope_Nmm"]
    cases.append({
        "id": c, "name": NAMES[c][0], "plain": NAMES[c][1], "solved": top, "unit": UNITS[c[0]], "step": 1 if k < 3 else 10,
        "max_vm_mpa": saved["max_nodal_vm_MPa"], "max_principal_mpa": sig(max(measures["principal"][k].values()), 8),
        "max_displacement_mm": saved["max_displacement_mm"], "file": f"fem/bracket_h3p5/{c}.json",
    })
bounds = {m: {n: bound([v[k][n] for k in range(6)]) for n in nodes} for m, v in measures.items()}
for m, key in (("vm", "max_nodal_vm_bound_MPa"), ("principal", "max_nodal_principal_bound_MPa"), ("displacement", "max_displacement_bound_mm")):
    close(max(bounds[m].values()), fine[key])
    assert max(bounds[m], key=bounds[m].get) in place, "a peak lies inside the part"
assert fine["max_nodal_vm_bound_MPa"] == fine["max_vm_bound_MPa"]
assert fine["max_nodal_principal_bound_MPa"] == fine["max_principal_abs_bound_MPa"]

# ---- 2. Worst loads --------------------------------------------------------------------------
SOLVED = [c["solved"] for c in cases]


def add(w, n):
    return [sum(w[k] * stress[k][n][i] for k in range(6)) for i in range(6)]


def value(m, w, n) -> float:
    return vm(add(w, n)) if m == "vm" else abs(eigen(add(w, n))[0])


def corner(m):
    """Largest value over the 64 corners of the slider range. Both measures are convex in the
    load, so no other point of the range can be higher. A load and its opposite are equal."""
    best = (0.0,)
    limit = {n: sum(measures[m][k][n] for k in range(6)) for n in ids}
    order = sorted(ids, key=limit.get, reverse=True)
    for w in product((1, -1), repeat=6):
        if w[0] < 0:
            continue
        for n in order:
            if limit[n] <= best[0]:
                break
            x = value(m, w, n)
            if x > best[0] + 1e-9:
                best = (x, w, n)
    return best


def envelope(m):
    """Largest value found with total force <= 20 N, twist <= 550 and total bend <= 1600 N mm.
    Uphill steps from 8 starts at every node whose bound is above the best value so far."""
    best = (0.0,)
    for n in sorted(ids, key=bounds[m].get, reverse=True):
        if bounds[m][n] <= best[0]:
            break
        for a, b, c in product((1, -1), repeat=3):
            w = [1 / math.sqrt(3), a / math.sqrt(3), b / math.sqrt(3), c, a * c / math.sqrt(2), b / math.sqrt(2)]
            last = 0.0
            for _ in range(200):
                s = add(w, n)
                if m == "vm":
                    now = vm(s)
                    x, y, z = s[:3]
                    g = [2 * x - y - z, 2 * y - x - z, 2 * z - x - y, 6 * s[3], 6 * s[4], 6 * s[5]]
                else:
                    lam, (x, y, z) = eigen(s)
                    now = abs(lam)
                    g = [math.copysign(q, lam) for q in (1,) * 6]
                    g = [g[0] * q for q in (x * x, y * y, z * z, 2 * x * y, 2 * y * z, 2 * z * x)]
                if now <= last + 1e-10:
                    break
                last = now
                h = [sum(g[i] * stress[k][n][i] for i in range(6)) for k in range(6)]
                f, b2 = size(h[:3]), size(h[4:])
                w = [h[0] / f, h[1] / f, h[2] / f, math.copysign(1, h[3]), h[4] / b2, h[5] / b2]
            if last > best[0] + 1e-9:
                best = (last, w, n)
    return best


def worst(m, found, inside):
    x, w, n = found
    if w[0] < 0:  # the opposite load gives the same stress
        w = [-q for q in w]
    # toward zero, so that the rounded load stays inside the limits
    amount = [math.trunc(w[k] * SOLVED[k] * (10 if k < 3 else 1) + math.copysign(1e-6, w[k])) / (10 if k < 3 else 1) for k in range(6)]
    peak = max(value(m, [amount[k] / SOLVED[k] for k in range(6)], q) for q in ids if bounds[m][q] > 1)
    return {"load": [int(a) if a == int(a) else a for a in amount], "peak_mpa": sig(peak, 6), "measure": m, "inside_checked": inside}


print("searching the worst loads", file=sys.stderr)
W = {(m, i): worst(m, (envelope if i else corner)(m), i) for m in ("vm", "principal") for i in (True, False)}
for m in ("vm", "principal"):
    assert W[m, True]["peak_mpa"] <= max(bounds[m].values()) < W[m, False]["peak_mpa"] < 14 / 3
presets = [
    {"id": "none", "name": "No load", "load": [0] * 6, "plain": "Nothing pushes on the bracket."},
    {"id": "down", "name": "Pull down", "load": [0, 0, -20, 0, 0, 0], "plain": "20 N straight down on the end of the plug."},
    {"id": "out", "name": "Pull out", "load": [20, 0, 0, 0, 0, 0], "plain": "20 N straight away from the wall."},
    {"id": "side", "name": "Push sideways", "load": [0, 20, 0, 0, 0, 0], "plain": "20 N to the right when you face the wall."},
    {"id": "twist", "name": "Twist", "load": [0, 0, 0, 550, 0, 0], "plain": "The full 550 N mm twist."},
    {"id": "worst", "name": "Worst checked load", **W["principal", True],
     "plain": "The hardest load our search found with total force up to 20 N, twist up to 550 N mm and total bend up to 1600 N mm. It is judged by largest principal stress."},
    {"id": "corner", "name": "All sliders at full", **W["principal", False],
     "plain": "The hardest of the 64 ways to set all six sliders to their ends. The three forces together are 34.6 N, more than the 20 N the saved bound covers."},
]

# ---- 3. Binary -------------------------------------------------------------------------------
blob, sections = bytearray(b"SBMESH01"), []


def put(name, kind, values, items, scale=None):
    a = array("h" if kind == "i16" else "H", values)
    if sys.byteorder == "big":
        a.byteswap()
    s = {"name": name, "type": kind, "offset": len(blob), "length": len(a), "items": items}
    if scale is not None:
        s["scale"] = scale
    sections.append(s)
    blob.extend(a.tobytes())


def whole(columns):
    """One column after the other, each scaled to its own largest size."""
    out, scales = [], []
    for c in columns:
        k = float(f"{max(map(abs, c)) / 32766:.9g}")
        scales.append(k)
        out += [round(x / k) for x in c]
    return out, scales


def put_real(name, columns):
    v, k = whole(columns)
    put(name, "i16", v, len(columns), k)


put_real("xyz", [[nodes[n][i] for n in ids] for i in range(3)])
for k, c in enumerate(CASES):
    put_real("stress_" + c, [[stress[k][n][i] for n in ids] for i in range(6)])
for k, c in enumerate(CASES):
    put_real("move_" + c, [[moved[k][n][i] for n in ids] for i in range(3)])
put("faces", "u16", [place[n] for f in faces for n in f[:3]], 3)
meshes = []
for label, h in SIZES:
    if label == "bracket_h3p5":
        points, shell, info = nodes, faces, fine
    else:
        points, shell, info = mesh(label)
        used = sorted({n for f in shell for n in f[:3]})
        at = {n: i for i, n in enumerate(used)}
        put_real("xyz_" + label[8:], [[points[n][i] for n in used] for i in range(3)])
        put("faces_" + label[8:], "u16", [at[n] for f in shell for n in f[:3]], 3)
    meshes.append({
        "id": label[8:], "size_mm": h, "nodes": info["nodes"], "elements": info["elements"], "surface_faces": len(shell),
        "vm_bound_mpa": info["max_vm_bound_MPa"], "principal_bound_mpa": info["max_principal_abs_bound_MPa"],
        "displacement_bound_mm": info["max_displacement_bound_mm"], "has_fields": label == "bracket_h3p5", "file": f"fem/{label}/summary.json",
    })

# ---- 4. Checks and requirements --------------------------------------------------------------
GROUPS = [
    ("limits", "Strength and movement limits", "Is the calculated stress and movement below the limit?"),
    ("mesh", "Does the answer settle?", "The model was cut into smaller and smaller pieces. The answer should hardly change."),
    ("solver", "Solver runs", "Did each stress run finish, and do the forces balance?"),
    ("hand", "Hand calculations", "Simple textbook formulas, as a second opinion."),
    ("fit", "Shape and fit", "Do the parts go together in the computer drawing?"),
    ("cad", "Drawings and print files", "Are the CAD drawings and the printable files sound?"),
    ("files", "Files present", "Is every promised file there?"),
    ("records", "Report, sources and records", "Do the report, prices and sources match the saved evidence?"),
    ("system", "The checking program itself", "Do the tools run, and do deliberate mistakes get caught?"),
    ("physical", "Real-world records", "Measurements and tests of real parts. None is recorded."),
]
PART = {"beam_400mm": "tube", "bracket": "left bracket", "bracket_right": "right bracket", "bracket_structural_core_only": "left bracket without ribs",
        "bracket_right_structural_core_only": "right bracket without ribs", "bracket_added_ribs": "fit ribs", "sleeves": "steel sleeves",
        "retention_washers": "large washers", "anchor_shanks_simplified": "anchor bolts", "assembly": "whole assembly", "fit_coupons": "fit test pieces"}
CASE = {"fx": "push along the tube", "fy": "sideways force", "fz": "up and down force", "tx": "twist", "my": "up and down bend", "mz": "sideways bend",
        "central_gravity": "10 N at mid-span plus weight"}
MESH = {"bracket_h6": "bracket, 6 mm mesh", "bracket_h4p5": "bracket, 4.5 mm mesh", "bracket_h3p5": "bracket, 3.5 mm mesh",
        "beam_h8": "tube, 8 mm mesh", "beam_h5p5": "tube, 5.5 mm mesh"}
STAGE = {"native_cad": "CAD check", "calculations": "Hand calculations", "geometric_fit": "Fit check", "fem": "Stress audit"}
MEASURE = {"max_vm_bound_MPa": "worst-case von Mises stress", "max_principal_abs_bound_MPa": "worst-case principal stress", "max_displacement_bound_mm": "worst-case movement",
           "max_nodal_vm_MPa": "stress at the mesh points (von Mises)", "max_IP_vm_MPa": "stress inside the mesh pieces (von Mises)", "max_displacement_mm": "movement"}
# id -> (plain title, unit)
CALC = {"beam_global_stress": ("Tube stress", "MPa"), "beam_local_wall_stress": ("Tube wall stress where the plug presses", "MPa"),
        "beam_displacement": ("Tube bending", "mm"), "beam_compression": ("Tube pushed end to end", "N"),
        "bracket_force_envelope": ("Force on one bracket", "N"), "bracket_torsion_envelope": ("Twist on one bracket", "N mm"),
        "bracket_transverse_moment_envelope": ("Bend on one bracket", "N mm"), "plug_stress": ("Plug stress", "MPa"),
        "plug_displacement": ("Plug bending", "mm"), "plate_strip_stress": ("Wall plate stress", "MPa"),
        "bearing_pressure": ("Contact pressure on the plug", "MPa"), "anchor_interaction": ("Anchor load as a share of the permitted load", ""),
        "fixture_thickness": ("Thickness under the anchor nut", "mm")}
FIT = {"geometry:beam_dimensions": "The drawn tube has the right size", "geometry:catalogue_profile": "The drawn tube has the catalogue shape",
       "fit:right_printable_pose": "The right bracket is in the right place", "fit:right_core_pose": "The right plug is in the right place",
       "fit:engagement_and_relief": "Each plug reaches 30 mm into the tube", "fit:separate_sacrificial_ribs": "The fit ribs match their own drawing",
       "fit:rib_region_bounds": "The fit ribs stay in their allowed area", "hardware:mount_holes": "The bolt holes have the right size and spacing",
       "hardware:actual_solids": "Sleeves, washers and bolts clear the plate", "hardware:tolerance_stack": "The hardware still fits at its size limits"}
SIDE = {"core_collision": "The {} plug does not hit the tube", "core_clearance": "The {} plug has a gap all around",
        "intentional_interference": "Only the thin ribs press on the tube ({} end)", "sampled_insertion_path": "The {} plug slides in without hitting"}
OTHER = {
    "unit_and_negative_tests": ("system", "43 tests ran, including deliberate mistakes"),
    "native_cad:freecad:source_manifest": ("cad", "The drawings match the current design file"),
    "fem:fem:audit_hashes": ("solver", "No saved solver file was changed"),
    "fem:fem:audit_recomputed_checks": ("solver", "The stress checks give the same result when computed again"),
    "fem:fem:audit_evidence": ("solver", "All 20 saved solver runs were verified"),
    "fem:stl:gmsh_generated": ("cad", "Six printable files were made"),
    "fem:fem:Euler_comparison": ("mesh", "The tube bends about as a textbook formula says"),
    "frozen_requirements": ("records", "The requirements were not changed"),
    "static_manifest": ("records", "No listed file is missing or changed"),
    "source_evidence": ("records", "Saved supplier evidence is unchanged"),
    "bom_content": ("records", "The parts list is complete"),
    "report_current_sources": ("records", "The report matches the current evidence"),
    "report_visual_qa": ("records", "The report layout was reviewed"),
    "native_google_doc": ("records", "The online report was read back and checked"),
    "hosted_workflow_definition": ("records", "The automatic check is set up correctly"),
    "execution_sources_stable": ("system", "Nothing was edited while the checks ran"),
    "ci_saved_log": ("system", "The full log was saved"),
    "feedback_outputs": ("system", "The next steps were written down"),
    "all_requirements_mapped": ("system", "Every requirement has a check"),
}

# The reasons, by check id: title, what is missing, why it matters, what would close it, quotations.
REASONS = [
    ("physical:assembly_30N_proof_test", "No load test has been done",
     "A recorded load test of a real bracket and tube.",
     "The stress result comes from a computer model, and the model leaves things out. A real part can behave differently.",
     "Agree on a test plan, then load a real assembly. The project proposes 30 N, three times the 10 N it must carry. Record what bends, stays bent or breaks.",
     ((NEXT, "Perform and document assembly 30N proof test. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (MAKE, "The proposed 30 N proof level is three times the 10 N service force; a competent test plan must define directions, load footprint, duration, instrumentation and acceptable damage/permanent displacement."))),
    ("geometric_fit:fit:catalogue_tolerance_qualification", "The plug may not fit the tube",
     "The size of the tube that is actually bought.",
     "The plug is 31.55 mm wide. The supplier’s tolerances (allowed size differences) permit a tube opening as small as 30.7086 mm. In that tube the plug would be too big.",
     "Measure both ends of the real tube, print small test pieces, and adapt the plug to what was measured.",
     ((NEXT, "The fixed nominal plug does not fit every allowed catalogue opening; actual purchased tube dimensions are not measured."),
      (NEXT, "Measure both flats and corners at both tube ends, select/rebuild coupons and adapt plug core/rib dimensions to those observations; rerun this checker."))),
    ("geometric_fit:fit:physical_press_fit", "The press fit exists only on screen",
     "A real bracket pressed into a real tube.",
     "A drawing cannot show how hard the push is, whether the thin ribs crush as planned, how much the print shrinks, or whether the plastic creeps (slowly deforms under load).",
     "Print a bracket, press it in, pull on it, and record the results.",
     ((NEXT, "CAD does not establish insertion force, rib crushing, retention, printed shrinkage or creep."),
      (NEXT, "Print qualified material, measure openings and coupons, record insertion/retention/proof and environmental tests before release."))),
    ("physical:press_fit_insertion_and_retention", "Nobody knows how well it grips",
     "The measured force to push the bracket in and to pull it out.",
     "The brackets hold the tube only by pressing into its ends. If the grip is weak, the tube could move.",
     "Measure the push-in and pull-out force at both ends and keep photographs.",
     ((NEXT, "Perform and document press fit insertion and retention. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (MAKE, "A CAD collision confined to the identified ribs is intentional and does not prove real insertion force, crushing, retained pressure or pull-out resistance."))),
    ("physical:printed_process_and_material", "The printed plastic is unproven",
     "Strength records from the actual printer, settings and plastic.",
     "The strength figure, 14 MPa, is the low end of a typical test of how well printed layers of PETG (a common 3D-printing plastic) stick together. It is not a promise about this print.",
     "Print with recorded settings and qualify the material that comes out.",
     ((NEXT, "Perform and document printed process and material. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (REQ, "PETG screening reference: 14 MPa from a typical interlayer test, not a certified print allowable."),
      (REPORT, "The PETG sheet gives interlayer adhesion 18 +/-4 MPa"))),
    ("physical:sustained_load_environment", "Nobody knows how it ages",
     "Tests over time, with real temperature and moisture.",
     "Plastic can slowly deform under a steady load. A short test cannot show that.",
     "Test a steady load over time in the conditions where the part will be used.",
     ((NEXT, "Perform and document sustained load environment. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (MAKE, "A short proof test does not establish long-term PETG creep or environmental life."))),
    ("physical:actual_wall_and_anchor_installation", "The real wall is unknown",
     "Which wall it is, and how the anchors were installed.",
     "The anchor numbers assume one kind of solid concrete. Another wall needs another way to fasten the bracket.",
     "Check the real wall, install the anchors as their maker says, and keep the installation record.",
     ((NEXT, "Perform and document actual wall and anchor installation. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (MAKE, "Only the provisional solid C20/25 concrete wall is covered by the conditional anchor calculations."))),
    ("physical:sleeve_projection_all_four_mm", "The steel sleeves are not measured",
     "How far each of the four steel sleeves stands out of the plastic.",
     "Each sleeve must stand at least 0.1 mm above the plate. Then the tight anchor nut presses on steel, not on plastic.",
     "Measure all four sleeves in the printed plates.",
     ((NEXT, "Perform and document sleeve projection all four mm. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (MAKE, "Each sleeve must stand at least 0.1 mm proud of its printed plate so anchor tightening load bypasses the plastic."))),
    ("physical:tube_openings_both_ends_mm", "The tube ends are not measured",
     "The inside size of the tube at both ends.",
     "The bracket has to press into this opening. Without its size, nobody can choose the right plug.",
     "Measure the inside flats and corners at both ends.",
     ((NEXT, "Perform and document tube openings both ends mm. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (MAKE, "Measure both internal flat dimensions and the internal corner clearance at both ends."))),
    ("physical:selected_fit_coupon", "No fit test piece has been chosen",
     "The small printed test piece that fits the real tube.",
     "Five test sizes were drawn. They do not cover every tube size the supplier allows, so a new size may be needed.",
     "Print the test pieces, try them in the real tube, and record which one fits.",
     ((NEXT, "Perform and document selected fit coupon. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (MAKE, "The five nominal coupon envelopes 31.65,31.75,31.85,31.95,32.05 mm do not cover the entire catalogue tolerance range."))),
    ("physical:beam_length_mm", "The cut tube is not measured",
     "The finished length of the real tube.",
     "It must be 400 mm, within half a millimeter. A drawing is exact, but a cut tube has to be measured.",
     "Measure the finished tube and record its length.",
     ((NEXT, "Perform and document beam length mm. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (REQ, "actual finished length 400 +/-0.5 mm remains a physical measurement gate."))),
    ("physical:beam_lot_certificate", "No certificate for the actual metal",
     "The maker’s certificate for the batch of aluminum that is bought.",
     "The calculation uses general values for this alloy. They do not prove what the purchased tube is made of.",
     "Buy the tube and keep the certificate for its batch.",
     ((NEXT, "Perform and document beam lot certificate. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (REPORT, "The aluminum reference is not a certificate for the purchased stock."))),
    ("physical:current_procurement_quotes", "The prices are out of date",
     "Current prices for the parts.",
     "The parts list uses prices from 17 November 2026. This does not affect strength, but the parts list is one of the requirements.",
     "Ask the suppliers for current prices and record them.",
     ((NEXT, "Perform and document current procurement quotes. Record observations, operator/date and evidence; simulation cannot approve this gate."),
      (REQ, "Source price excerpts from v0 dated 17 November 2026 are historical quotes, not refreshed offers, unless independently rechecked."))),
    ("physical:provenance", "Nobody has signed for a test",
     "A name, a date and saved files for the real-world tests.",
     "A result without a person and a record behind it cannot be checked.",
     "After real tests, add who did them, when, and the files that show it.",
     ((NEXT, "Add genuine operator, date and retained evidence after actual qualification."),
      (MAKE, "A named competent operator must retain dated records for material/print qualification, both-end dimensions, coupon choice, insertion and retention, sleeve projections, actual wall/anchors and complete assembly loading."))),
]

# Sorted by what would close them: something to test, to measure, or to write down.
KINDS = [
    ("test", "Test it", ["assembly_30N_proof_test", "physical_press_fit", "press_fit_insertion_and_retention", "printed_process_and_material", "sustained_load_environment", "selected_fit_coupon"]),
    ("measure", "Measure it", ["catalogue_tolerance_qualification", "tube_openings_both_ends_mm", "beam_length_mm", "sleeve_projection_all_four_mm", "actual_wall_and_anchor_installation"]),
    ("record", "Get the paperwork", ["beam_lot_certificate", "provenance", "current_procurement_quotes"]),
]
KIND = {i: (k, n) for n, (k, i) in enumerate((k, i) for k, _, ids in KINDS for i in ids)}
REASONS.sort(key=lambda r: KIND[r[0].split(":")[-1]][1])
# Later findings that question a check which passed. The recorded result stays as it is.
QUESTIONED = {
    "calculations:calc:anchor_interaction": "| A07 | Open: 120 mm anchor pitch cannot represent both transverse axes. Do not treat old interaction screen as qualification. |",
    "calculations:calc:fixture_thickness": "| A09 | Open: complete EN 1992-4/ETA combined anchor verification, custom fixture/preload. |",
}
# This record holds the address of an online document, so the page does not link to it.
UNLINKED = {"native_google_doc"}

by_id = {c["id"]: c for c in summary["checks"]}
BLOCKED_NAMES = {r[0]: r[1] for r in REASONS}
ci_text = text("results/ci_summary.json")
AREAS = re.compile("|".join(("docs[.]google", "gmail")))
HIDE = {p for p in TRACKED if p.endswith((".json", ".md", ".txt", ".csv")) and p != "results/ci_summary.json" and AREAS.search((SRC / p).read_text())}


def num(x, unit="") -> str:
    s = f"{x:,.4g}" if abs(x) < 1e4 else f"{x:,.0f}"
    if "e" in s:
        s = f"{x:.7f}".rstrip("0").rstrip(".") if abs(x) >= 1e-7 else "less than 0.0000001"
    return (s + " " + unit).strip()


def pct(x) -> str:
    return num(sig(x * 100, 3)) + "%"


def short(v) -> str:
    """A saved observation in one line. Hashes, coordinates and links are left out."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, float)):
        return num(v)
    if isinstance(v, str):
        v = re.sub(r"(within|<=|exit)(?=\d)", r"\1 ", v).replace("mm3", " mm³").replace("  ", " ")
        return "" if "://" in v else v
    if isinstance(v, list):
        if v and len(v) <= 4 and all(isinstance(x, (int, float)) for x in v):
            return ", ".join(map(num, v))
        return "none" if not v else f"{len(v)} values"
    parts = []
    for k, x in v.items():
        if "sha256" in k or "bbox" in k or isinstance(x, dict) or x is None or (isinstance(x, str) and "://" in x):
            continue
        unit = re.search(r"_(mm3|mm|MPa|N)$", k)
        name = (k[: unit.start()] if unit else k).replace("_", " ")
        parts.append(f"{name}: " + (num(x, unit[1].replace("mm3", "mm³")) if unit and isinstance(x, (int, float)) else short(x)))
    return "; ".join(p for p in parts[:5])


def describe(c) -> tuple[str, str, str, str]:
    """group, plain title, observed, criterion"""
    i, seen, want = c["id"], c["observed"], c["criterion"]
    p = i.split(":")
    if c["status"] == "BLOCKED":
        crit = short(want) or "A named person, a date and saved evidence"
        return ("physical" if p[0] == "physical" else "fit"), BLOCKED_NAMES[i], short(seen) or "Nothing recorded", crit
    if i in OTHER:
        g, t = OTHER[i]
        if i.endswith("Euler_comparison"):
            return g, t, pct(seen["relative_difference"]) + " difference", "at most " + pct(want)
        return g, t, short(seen), short(want)
    if p[0] == "dependency":
        return "system", f"The tool {p[1]} loads", "version " + seen, short(want)
    if p[0] == "stage_executed":
        return "system", f"{STAGE[p[1]]} ran from start to finish", short(seen), short(want)
    if p[0] == "file":
        return "files", p[1], "present", short(want)
    if p[0] == "native_cad":
        return "cad", f"The CAD file opens and is a closed solid: {PART[p[2].split('.')[0]]}", ", ".join(f"{num(x['volume_mm3'])} mm³" for x in seen.values()), short(want)
    if p[0] == "calculations":
        t, u = CALC[p[2]]
        return "hand", t, num(seen, u), "at most " + num(want["maximum"], u)
    if p[0] == "geometric_fit":
        key = ":".join(p[1:])
        if p[1:3] == ["geometry", "valid"]:
            t = f"The drawing is sound: {PART[p[3]]}"
        elif p[2] in ("left", "right"):
            t = SIDE[p[3]].format(p[2])
        elif p[2] == "actual_instance":
            t = f"The assembly contains the {PART[p[3]]}"
        elif p[2] == "actual_hardware":
            t = f"The assembly contains all four {PART[p[3]]}"
        elif p[2] == "positions":
            t = f"The {PART[p[3]]} are in the right places"
        else:
            t = FIT[key]
        return "fit", t, short(seen), short(want)
    kind = p[2]
    if p[1] == "stl":
        name = p[3].replace("fit_coupon_", "").replace("p", ".").replace("mm", " mm")
        return "cad", ("The bracket" if p[3] == "bracket" else f"The {name} fit test piece") + " print file has no holes", "closed", short(want)
    if kind == "solved":
        return "solver", f"Run finished: {MESH[p[3]]}, {CASE[p[4]]}", "finished", short(want)
    if kind in ("force_balance_relative", "moment_balance_relative"):
        what = "Forces" if kind[0] == "f" else "Turning forces"
        return "solver", f"{what} balance: {MESH[p[3]]}, {CASE[p[4]]}", pct(seen) + " off", "at most " + pct(want)
    if kind == "positive_jacobian":
        return "solver", f"No piece is turned inside out: {MESH[p[3]]}", num(seen), "more than 0"
    if kind == "beam_volume":
        return "solver", f"The mesh has the right volume: {MESH[p[3]]}", pct(seen) + " off", "at most " + pct(want)
    who = "Tube" if p[3] == "beam" else "Bracket"
    if kind == "convergence":
        return "mesh", f"{who}: {MEASURE[p[4]]} settles", pct(seen["relative_change"]) + " change", "at most " + pct(want)
    if kind == "strength":
        return "limits", f"{who}: {MEASURE[p[4]]}", num(seen, "MPa"), "at most " + num(want, "MPa")
    if kind == "displacement":
        return "limits", f"{who}: largest movement", num(seen, "mm"), "at most " + num(want, "mm")
    raise ValueError(i)


checks = []
for c in summary["checks"]:
    g, title, seen, want = describe(c)
    checks.append({
        "id": c["id"], "group": g, "title": title, "status": c["status"], "requirements": c["requirements"],
        "source_text": c["message"], "observed": seen, "criterion": want, "line": None if c["id"] in UNLINKED else quote("results/ci_summary.json", f'"id": "{c["id"]}",')["line"],
        "evidence": [{"file": e, "linked": e in TRACKED and e not in HIDE} for e in c["evidence"]],
    })
    if c["id"] in QUESTIONED:
        checks[-1]["later"] = quote(V2, QUESTIONED[c["id"]])
counts = {s: sum(c["status"] == s for c in checks) for s in ("PASS", "FAIL", "BLOCKED", "ERROR")}
assert counts == summary["counts"] == {"PASS": 208, "FAIL": 0, "BLOCKED": 14, "ERROR": 0}
assert summary["engineering_release"] == "BLOCKED"
groups = [{"id": g, "title": t, "plain": b, "counts": {s: sum(c["group"] == g and c["status"] == s for c in checks) for s in ("PASS", "BLOCKED")}} for g, t, b in GROUPS]
order = {g[0]: k for k, g in enumerate(GROUPS)}

PLAIN_REQ = {
    "R01": "Each version is one complete, locked package.", "R02": "The tube is 400 mm long.", "R03": "Two printed brackets press into the tube.",
    "R04": "The brackets bolt to two walls.", "R05": "It carries 10 N in any direction plus its own weight.", "R06": "The tube’s shape and metal are backed by evidence.",
    "R07": "The report exists as an online document.", "R08": "All calculations can be run again.", "R09": "The parts list has prices and links.",
    "R10": "The stress can be seen in 3D.", "R11": "The parts are drawn in FreeCAD, a design program.", "R12": "Printable files are made with Gmsh, a mesh program.",
    "R13": "CalculiX, a stress solver, was really run.", "R14": "A program checks every requirement and says what to do next.",
    "R15": "CadQuery, a geometry program built on Open CASCADE, checks the fit.", "R16": "The checking program works and catches deliberate mistakes.",
    "R17": "Logs and next steps are saved.", "R18": "A short guide explains the files.", "R19": "It is clear that v1 is a rebuild.",
}
requirements = []
matrix = text("results/requirement_matrix.md")
for r, q in summary["requirements"].items():
    assert f"| {r} | {q['title']} | {q['status']} |" in matrix
    row = next(x for x in text(REQ).splitlines() if x.startswith(f"| {r} |"))
    cells = [x.strip() for x in row.strip("|").split("|")]
    mine = [c["id"] for c in checks if r in c["requirements"]]
    assert sorted(mine) == sorted(q["check_ids"])
    requirements.append({"id": r, "title": q["title"], "plain": PLAIN_REQ[r], "status": q["status"], "checks": mine,
                         "quote": quote(REQ, cells[1]), "acceptance": quote(REQ, cells[2])})
assert len(requirements) == 19

reasons = []
for i, title, missing, why, closes, q in REASONS:
    c = by_id[i]
    assert c["status"] == "BLOCKED"
    reasons.append({"id": i.split(":")[-1].replace("_", "-"), "kind": KIND[i.split(":")[-1]][0], "check": i, "title": title, "missing": missing, "why": why, "closes": closes,
                    "requirements": c["requirements"], "quotes": quotes(*q)})
assert {r["check"] for r in reasons} == {c["id"] for c in checks if c["status"] == "BLOCKED"}

# ---- 5. Answers, history, limits -------------------------------------------------------------
arguments = [
    {"id": "low-stress", "say": "The stress is low.",
     "answer": "Below the limit in the computer model is not enough. A computer result alone cannot approve a part, and it cannot stand in for a real test.",
     "quotes": quotes((FEM, "A successful solver run is not proof that the assembly meets the 10 N requirement."),
                      (NEXT, "A passing test harness does not override failed geometry, analysis or physical evidence."))},
    {"id": "all-passed", "say": "All the tests that ran passed.",
     "answer": "True: 208 passed and none failed. But 14 more checks need real parts, real measurements or current prices, and those have no result. Blocked means not known yet. It does not mean passed.",
     "quotes": quotes((AI, "**A functional test system is not a passing engineering design.**"),
                      ("scripts/run_ci.py", "Exit 0=all acceptance gates PASS; 1=engineering/artifact FAIL; 2=physical BLOCKED; 3=execution ERROR."))},
    {"id": "type-result", "say": "Let me type in a test result.",
     "answer": "Only real test records count: who did it, when, and the files that show it. The program can see that a record is there. It cannot tell whether it is true, so a person must check it. That is why you cannot type one in here.",
     "quotes": quotes((AI, "Never invent material certificates, wall condition, torque, print strength or load-test observations."),
                      (MAKE, "Do not convert a simulation result into a physical PASS."),
                      ("scripts/ci_support.py", "Recorded physical evidence is present; human review is still responsible for its authenticity."))},
    {"id": "raise-limit", "say": "Raise the limit.",
     "answer": "The rules forbid it. It would not help either: the stress is already under the limit, and all 14 reasons would still stand.",
     "quotes": quotes((REQ, "Never weaken thresholds or fill missing physical records with simulated PASS."),
                      (AI, "Do not weaken thresholds or edit a result to PASS."))},
]
quote(LOG1, '"counts": {"PASS": 194, "FAIL": 4, "BLOCKED": 14, "ERROR": 2}')
quote(LOG2, '"counts": {"PASS": 208, "FAIL": 0, "BLOCKED": 14, "ERROR": 0}')
bad = [x for x in text(LOG1).splitlines() if re.match(r"(FAIL|ERROR) \w+", x)]
assert [x.split()[1] for x in bad] == ["unit_and_negative_tests", "hardware:positions:sleeves", "hardware:positions:retention_washers", "file:report/google_doc.json", "static_manifest", "execution_sources_stable"], bad
history = [
    {"id": "v0", "name": "v0", "date": "2026-11-17", "result": "Failed its own numerical check", "counts": {"PASS": 243, "FAIL": 2, "BLOCKED": 12},
     "plain": "Two checks failed. When the mesh was refined, the largest principal stress still moved by 14.44%, and the limit was 10%. The tube mesh volume was off by 0.5032%, and the limit was 0.5%. The original drawings, scripts and solver files were later lost.",
     "quotes": quotes((V0, "Numerical verification: FAIL. Principal stress changes 14.44% against a 10% limit; beam mesh volume error is 0.5032% against 0.5%."),
                      ("CHANGELOG.md", "The conversation recorded 243 PASS, 2 FAIL and 12 BLOCKED at delivery."))},
    {"id": "v1-first", "name": "v1, first full audit", "date": "2026-11-19", "result": "Stopped with errors", "counts": {"PASS": 194, "FAIL": 4, "BLOCKED": 14, "ERROR": 2},
     "plain": "v1 is a rebuild from the conversation and the saved v0 report. It is not the same files made better. All 20 stress runs finished here. Four checks failed: the positions of the sleeves and of the washers, a missing report record, and a missing file list. Two errors stopped the verdict: one of the 43 self-tests failed, and files changed while the run was going. The project’s notes mention a fault in a geometry check, which was later repaired.",
     "quotes": quotes(("logs/README.md", "Earlier development runs are retained intentionally. Some captured missing\nartifacts, a geometry-check association defect that was subsequently repaired,\nor source edits while a long FEM run was active."),
                      (LOG1, '"counts": {"PASS": 194, "FAIL": 4, "BLOCKED": 14, "ERROR": 2}'),
                      (AI, "The original v0 code, CAD and FEM outputs were unavailable; do not claim byte-for-byte continuity or recycle old numbers as current results."))},
    {"id": "v1-final", "name": "v1, final audit", "date": "2026-11-19", "result": "Blocked", "counts": counts,
     "plain": "Nothing failed. The 14 checks that need real parts, real measurements or current prices are still open, so the design is not approved. This audit read the saved stress runs again. It did not run them again.",
     "quotes": quotes((NEXT, "Counts: {'PASS': 208, 'FAIL': 0, 'BLOCKED': 14, 'ERROR': 0}"),
                      (REPORT, "Manufactured fit and physical qualification: BLOCKED. Engineering release is not approved."))},
    {"id": "v2", "name": "v2", "date": None, "result": "In development, not qualified", "counts": None,
     "plain": "A later review lists 20 findings. Several question what v1 assumed, for example how the anchors share the load and how the parts touch each other. The new shape is a candidate only.",
     "quotes": quotes((V2, "| A07 | Open: 120 mm anchor pitch cannot represent both transverse axes. Do not treat old interaction screen as qualification. |"),
                      (V2, "| A13 | Open: engaged bilateral FEM restraints omit physical gaps and slip. |"),
                      (V2, "| A14 | Open: coupled assembly/contact and actual load transfer not established. |"),
                      ("V2_PUBLICATION.md", "Full 208-check engineering regression, all 46 unit tests, native CAD rebuild and candidate FEM are not yet verified."))},
]
findings = [{"id": a, "text": b, "open": b.startswith("Open")} for a, b in re.findall(r"^\| (A\d\d) \| (.+) \|$", text(V2), re.M)]
assert len(findings) == 20
limits = {
    "short": "Teaching demo. Not an approved design. Do not build or install from it.",
    "items": [
        {"text": "The supports are treated as perfectly tight. Real gaps, slip and friction are left out.", "quote": quote(FEM, "The actual washer gap, load take-up, friction, sleeve preload and opening contact are unqualified.")},
        {"text": "The thin fit ribs and the pressure of the press fit are left out of the stress model.", "quote": quote(FEM, "Sacrificial ribs and interference preload carry no credited structural load.")},
        {"text": "The load is put straight on the flat end of the plug. In a real assembly the tube presses on the sides of the plug. So stress values right on that end are less certain.", "quote": quote(V2, "| A08 | Open: internal bearing length not established by external load footprint. Validate contact distribution. |")},
        {"text": "The plastic is treated as equally strong and stiff in all directions. Printed layers are not.", "quote": quote(REPORT, "The isotropic PETG model uses E=1400 MPa and nu=0.38.")},
        {"text": "Slow creep, repeated loads, impact and temperature are not covered.", "quote": quote("config/design.json", "Impact, fatigue, temperature, sustained load/creep and actual installation require qualification.")},
        {"text": "The 4.667 MPa limit is 14 MPa divided by 3. 14 MPa is the low end of a typical test of how well printed PETG layers stick together (18 ± 4 MPa). It is not a certified strength.", "quote": quote(REPORT, "The PETG sheet gives interlayer adhesion 18 +/-4 MPa and horizontal tensile modulus 1.5 +/-0.1 GPa. These are typical test results, not a qualified allowable for the actual print.")},
        {"text": "This page adds up saved results. It does not run a new stress analysis. The sum is valid because the model is linear: twice the load gives twice the stress.", "quote": quote(FEM, "Six independent linear cases are applied at the plug tip: three 20 N force axes, 550 N mm torsion, and two 1600 N mm transverse moments.")},
        {"text": "Only the bracket is shown with stress colors. The tube, the washers and the wall are drawn for orientation.", "quote": None},
    ],
}
rule = {
    "text": "The project compares its worst-case bound with the limit. It judges two stress measures, von Mises and largest principal, plus the largest movement.",
    "quotes": quotes((FEM, "Both von Mises stress and maximum absolute principal stress use this bound at nodes and integration points."),
                     (FEM, "The conservative direction bound is the Euclidean norm of the three force-case scalar measures, plus the torsion-case measure, plus the Euclidean norm of the two transverse-moment measures."),
                     (REQ, "Last-two-mesh stress change <=10%; displacement change <=5%; no stress exclusion to manufacture convergence.")),
}
limit = design["bracket"]["strength_reference_MPa"] / design["loads"]["material_safety_factor"]
b, t, a = design["bracket"], design["beam"], design["anchors"]
fit = by_id["geometric_fit:fit:catalogue_tolerance_qualification"]["observed"]
change = {k: abs(meshes[2][k] - meshes[1][k]) / meshes[2][k] for k in ("vm_bound_mpa", "principal_bound_mpa", "displacement_bound_mm")}
for k, key in (("vm_bound_mpa", "max_vm_bound_MPa"), ("principal_bound_mpa", "max_principal_abs_bound_MPa"), ("displacement_bound_mm", "max_displacement_bound_mm")):
    close(change[k], by_id["fem:fem:convergence:bracket:" + key]["observed"]["relative_change"])
runs = sum(1 for c in checks if ":solved:" in c["id"])
assert runs == 20

blob = bytes(blob)
data = {
    "schema": "strong-blocked/1",
    "source": {"repo": REPO, "commit": COMMIT, "name": "MECH-ENG-DNA"},
    "facts": {
        "service_force_n": design["loads"]["service_force_N"], "tube_length_mm": t["length_mm"], "solver": "CalculiX 2.23", "solver_runs": runs,
        "audit_date": summary["completed_at"][:10], "audit_run": summary["run_id"], "unit_tests": summary["unit_tests_run"],
        "stress_limit_mpa": limit, "strength_reference_mpa": b["strength_reference_MPa"], "safety_factor": design["loads"]["material_safety_factor"],
        "displacement_limit_mm": design["acceptance"]["max_displacement_mm"], "plug_mm": fit["nominal_core_mm"], "smallest_opening_mm": sig(fit["minimum_catalogue_opening_mm"], 8),
    },
    "geometry": {
        "axes": "x points out of the wall along the tube, y is sideways (plus is right when you face the wall), z is up. Millimeters.",
        "plate": {"width": b["plate_width_mm"], "height": b["plate_height_mm"], "thickness": b["plate_thickness_mm"], "reinforcement": b["reinforcement_mm"],
                  "reinforcement_taper_half_height": b["reinforcement_taper_half_height_mm"]},
        "plug": {"size": b["plug_core_mm"], "chamfer": b["plug_corner_chamfer_mm"], "root_x": b["plate_thickness_mm"] + b["reinforcement_mm"],
                 "tip_x": b["plate_thickness_mm"] + b["reinforcement_mm"] + b["plug_projection_mm"], "fillet": b["root_fillet_mm"]},
        "bolts": {"z": [b["bolt_pitch_mm"] / 2, -b["bolt_pitch_mm"] / 2], "bore": b["bolt_bore_mm"], "washer": a["washer_od_mm"], "held_radius": a["washer_od_min_mm"] / 2},
        "tube": {"start_x": design["assembly"]["beam_start_x_mm"], "end_x": design["assembly"]["beam_end_x_mm"], "outer": t["outer_mm"], "inner": t["inner_mm"],
                 "outer_radius": t["outer_radius_mm"], "inner_radius": t["inner_radius_mm"]},
        "right_wall_x": design["assembly"]["right_wall_x_mm"],
    },
    "cases": cases,
    "presets": presets,
    "worst": {"vm": {"checked": W["vm", True], "sliders": W["vm", False]}, "principal": {"checked": W["principal", True], "sliders": W["principal", False]}},
    "checked_range": {"force_n": SOLVED[0], "twist_nmm": SOLVED[3], "bend_nmm": SOLVED[4],
                      "plain": "The saved bound covers a total force up to 20 N in any direction, a twist up to 550 N mm and a total bend up to 1600 N mm, all at once."},
    "bound": {"vm_mpa": fine["max_vm_bound_MPa"], "principal_mpa": fine["max_principal_abs_bound_MPa"], "displacement_mm": fine["max_displacement_bound_mm"],
              "plain": "The project’s saved worst-case bound. It adds up the separate cases in a cautious way, so it is not the result of one particular load."},
    "rule": rule,
    "meshes": meshes,
    "mesh_rule": {"change": {k: sig(v, 6) for k, v in change.items()},
                  "limits": {"vm_bound_mpa": design["acceptance"]["stress_convergence_relative"], "principal_bound_mpa": design["acceptance"]["stress_convergence_relative"],
                             "displacement_bound_mm": design["acceptance"]["displacement_convergence_relative"]}},
    "audit": {"counts": counts, "total": len(checks), "release": "BLOCKED", "file": "results/ci_summary.json", "log": LOG2},
    "groups": groups,
    "checks": sorted(checks, key=lambda c: order[c["group"]]),
    "requirements": requirements,
    "reason_kinds": [{"id": k, "title": t} for k, t, _ in KINDS],
    "reasons": reasons,
    "arguments": arguments,
    "history": history,
    "findings": {"file": V2, "items": findings},
    "limits": limits,
    "binary": {"file": "data/strong-blocked-mesh.bin", "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest(), "nodes": len(ids), "corners": len({n for f in faces for n in f[:3]}), "sections": sections},
    "inputs": None,
}
for e in sorted({e["file"] for c in checks for e in c["evidence"] if e["linked"]}):
    assert (SRC / e).is_file()
data["inputs"] = [{"file": p, "sha256": USED[p]} for p in sorted(USED)]
out = json.dumps(data, ensure_ascii=False, indent=1)
out = re.sub(r"\[\s+((?:-?[\d.e+-]+,?\s+)+)\]", lambda m: "[" + " ".join(m[1].split()) + "]", out) + "\n"
assert json.loads(out) == data
(OUT / "strong-blocked.json").write_text(out)
(OUT / "strong-blocked-mesh.bin").write_bytes(blob)
print(f"{len(out.encode()):,} bytes JSON, {len(blob):,} bytes mesh, {len(ids):,} surface nodes")
