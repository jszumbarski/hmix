"""Eksport siatek do ParaView (.vtk) i Inkscape (.svg).

  python scripts/export_mesh.py --n 8 13 18 --out mesh_export

Dla każdego n powstają:
  mesh_n{n}.vtk          - trójkąty P1 (ParaView: Surface With Edges); pole komórkowe 'cell_id'
  mesh_n{n}_p2nodes.vtk  - węzły P2 (wierzchołki + środki krawędzi) jako chmura punktów,
                           pole 'node_type' (1 = wierzchołek/węzeł P1, 2 = środek krawędzi)
  mesh_n{n}_boundary.vtk - krawędzie brzegowe, pole 'tag' (0 = Gamma, 1..4 = S1..S4)
  mesh_n{n}.svg          - siatka wektorowo, osobne warstwy: elements, boundary_Gamma,
                           boundary_S1..S4, p2_midnodes (ukryta); 1 jednostka = SCALE px
Współrzędne bezwymiarowe (szerokość kanału = 1), początek układu w lewym dolnym rogu.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.mesh import Mesh, TAGS

TAGNAME = {v: k for k, v in TAGS.items()}
SVGCOL = {"Gamma": "#000000", "S1": "#0000ff", "S2": "#0000ff", "S3": "#ff0000", "S4": "#ff0000"}


def write_vtk_tri(fn, X, tri, title):
    with open(fn, "w") as f:
        f.write(f"# vtk DataFile Version 3.0\n{title}\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(X)} double\n")
        np.savetxt(f, np.column_stack([X, np.zeros(len(X))]), fmt="%.10g")
        f.write(f"CELLS {len(tri)} {4 * len(tri)}\n")
        np.savetxt(f, np.column_stack([np.full(len(tri), 3), tri]), fmt="%d")
        f.write(f"CELL_TYPES {len(tri)}\n")
        np.savetxt(f, np.full(len(tri), 5), fmt="%d")          # VTK_TRIANGLE
        f.write(f"CELL_DATA {len(tri)}\nSCALARS cell_id int 1\nLOOKUP_TABLE default\n")
        np.savetxt(f, np.arange(len(tri)), fmt="%d")


def write_vtk_points(fn, X, typ, title):
    n = len(X)
    with open(fn, "w") as f:
        f.write(f"# vtk DataFile Version 3.0\n{title}\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {n} double\n")
        np.savetxt(f, np.column_stack([X, np.zeros(n)]), fmt="%.10g")
        f.write(f"CELLS {n} {2 * n}\n")
        np.savetxt(f, np.column_stack([np.ones(n, int), np.arange(n)]), fmt="%d")
        f.write(f"CELL_TYPES {n}\n")
        np.savetxt(f, np.ones(n, int), fmt="%d")              # VTK_VERTEX
        f.write(f"POINT_DATA {n}\nSCALARS node_type int 1\nLOOKUP_TABLE default\n")
        np.savetxt(f, typ, fmt="%d")


def write_vtk_lines(fn, X, seg, tag, title):
    with open(fn, "w") as f:
        f.write(f"# vtk DataFile Version 3.0\n{title}\nASCII\nDATASET UNSTRUCTURED_GRID\n")
        f.write(f"POINTS {len(X)} double\n")
        np.savetxt(f, np.column_stack([X, np.zeros(len(X))]), fmt="%.10g")
        f.write(f"CELLS {len(seg)} {3 * len(seg)}\n")
        np.savetxt(f, np.column_stack([np.full(len(seg), 2), seg]), fmt="%d")
        f.write(f"CELL_TYPES {len(seg)}\n")
        np.savetxt(f, np.full(len(seg), 3), fmt="%d")          # VTK_LINE
        f.write(f"CELL_DATA {len(seg)}\nSCALARS tag int 1\nLOOKUP_TABLE default\n")
        np.savetxt(f, tag, fmt="%d")


def write_svg(fn, m, scale, margin=10.0, lw=0.4, blw=1.5):
    X = m.X1
    W, H = X[:, 0].max() * scale + 2 * margin, X[:, 1].max() * scale + 2 * margin
    px = lambda p: (margin + p[0] * scale, H - margin - p[1] * scale)

    # unikalne krawędzie wnętrza (bez dublowania wspólnych boków trójkątów)
    e = np.sort(np.vstack([m.tri[:, [0, 1]], m.tri[:, [1, 2]], m.tri[:, [2, 0]]]), axis=1)
    e = np.unique(e, axis=0)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" '
           f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
           f'width="{W:.1f}" height="{H:.1f}" viewBox="0 0 {W:.1f} {H:.1f}">',
           f'<!-- H-shaped duct, mesh n={m.n}, h=1/{m.n}, {m.nel} elements; '
           f'1 unit = {scale} px, origin at lower-left corner -->']

    def layer(name, body, style, hidden=False):
        vis = ' style="display:none"' if hidden else ""
        out.append(f'<g inkscape:groupmode="layer" inkscape:label="{name}" id="{name}"{vis}>')
        out.append(f'<path style="{style}" d="{body}"/>')
        out.append("</g>")

    d = " ".join("M%.2f,%.2f L%.2f,%.2f" % (*px(X[a]), *px(X[b])) for a, b in e)
    layer("elements", d, f"fill:none;stroke:#000000;stroke-width:{lw};stroke-linecap:round")
    for t in sorted(set(m.btag)):
        name = TAGNAME[t]
        segs = m.bedges[m.btag == t][:, :2]
        d = " ".join("M%.2f,%.2f L%.2f,%.2f" % (*px(X[a]), *px(X[b])) for a, b in segs)
        layer(f"boundary_{name}", d,
              f"fill:none;stroke:{SVGCOL[name]};stroke-width:{blw};stroke-linecap:round")
    mid = m.X2[m.nv:]
    r = 0.6 * lw + 0.3
    d = " ".join("M%.2f,%.2f m-%.2f,0 a%.2f,%.2f 0 1,0 %.2f,0 a%.2f,%.2f 0 1,0 -%.2f,0"
                 % (*px(p), r, r, r, 2 * r, r, r, 2 * r) for p in mid)
    layer("p2_midnodes", d, "fill:#808080;stroke:none", hidden=True)
    out.append("</svg>")
    with open(fn, "w") as f:
        f.write("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[8, 13, 18])
    ap.add_argument("--out", default="mesh_export")
    ap.add_argument("--scale", type=float, default=100.0, help="px na jednostkę długości w SVG")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for n in a.n:
        m = Mesh(n)
        base = os.path.join(a.out, f"mesh_n{n}")
        write_vtk_tri(base + ".vtk", m.X1, m.tri, f"H-duct mesh n={n} (P1 triangles)")
        typ = np.r_[np.ones(m.nv, int), 2 * np.ones(m.ne, int)]
        write_vtk_points(base + "_p2nodes.vtk", m.X2, typ, f"H-duct mesh n={n} (P2 nodes)")
        write_vtk_lines(base + "_boundary.vtk", m.X1, m.bedges[:, :2], m.btag,
                        f"H-duct mesh n={n} (boundary, tag 0=Gamma 1..4=S1..S4)")
        write_svg(base + ".svg", m, a.scale)
        print(m.info())


if __name__ == "__main__":
    main()
