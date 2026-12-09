"""Pliki SVG do rysunku siatek w artykule (do dopracowania w Inkscape).

  python scripts/mesh_figure_svg.py --out mesh_figure

Wymiary w milimetrach, gotowe pod szerokość strony Elsevier (190 mm):
  mesh_full_n8.svg        - cała siatka n=8, 180 x 60 mm (15 mm na jednostkę), ramka obszaru zbliżenia
  mesh_zoom_n13.svg       - zbliżenie złącza (x in [2.5,4.5], y in [0,1.5]), siatka robocza n=13, 90 mm szer.
  mesh_zoom_n18.svg       - to samo dla siatki n=18
  mesh_figure_190mm.svg   - złożenie: (a) cała n=8 u góry, (b) n=13 i (c) n=18 pod spodem

Warstwy (Inkscape: Warstwy i obiekty, Ctrl+Shift+L): elements, boundary_wall, boundary_inlet,
boundary_outlet, zoom_frame, labels. Grubości linii w pt (1 pt = 0.3528 mm).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.mesh import Mesh, TAGS

PT = 0.3528          # mm
TAGNAME = {v: k for k, v in TAGS.items()}
ZOOM = (2.5, 4.5, 0.0, 1.5)
STY = {
    "elements": dict(color="#808080", w=0.15),
    "boundary_wall": dict(color="#000000", w=0.6),
    "boundary_inlet": dict(color="#1f4fb4", w=1.0),
    "boundary_outlet": dict(color="#c0282d", w=1.0),
}
FONT = "font-family:'Latin Modern Roman','CMU Serif','Times New Roman',serif;font-size:2.82px"


def clip(p, q, box):
    """Liang-Barsky: odcinek pq przycięty do prostokąta (x0,x1,y0,y1); None jeśli poza."""
    x0, x1, y0, y1 = box
    d = q - p
    t0, t1 = 0.0, 1.0
    for pk, qk in ((-d[0], p[0] - x0), (d[0], x1 - p[0]), (-d[1], p[1] - y0), (d[1], y1 - p[1])):
        if abs(pk) < 1e-14:
            if qk < -1e-12:
                return None
        else:
            t = qk / pk
            if pk < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    if t0 > t1 + 1e-12:
        return None
    return p + t0 * d, p + t1 * d


class Panel:
    """Fragment rysunku: siatka n w oknie box, skala s [mm/jedn.], przesunięcie (ox, oy) [mm]."""

    def __init__(self, n, box, s, ox=0.0, oy=0.0):
        self.m = Mesh(n)
        self.n, self.box, self.s, self.ox, self.oy = n, box, s, ox, oy
        self.H = (box[3] - box[2]) * s

    def px(self, p):
        return (self.ox + (p[0] - self.box[0]) * self.s, self.oy + self.H - (p[1] - self.box[2]) * self.s)

    def segs(self, pairs):
        X = self.m.X1
        out = []
        for a, b in pairs:
            c = clip(X[a], X[b], self.box)
            if c is not None and np.linalg.norm(c[1] - c[0]) > 1e-9:
                out.append("M%.3f,%.3f L%.3f,%.3f" % (*self.px(c[0]), *self.px(c[1])))
        return " ".join(out)

    def layers(self):
        m = self.m
        e = np.unique(np.sort(np.vstack([m.tri[:, [0, 1]], m.tri[:, [1, 2]], m.tri[:, [2, 0]]]), axis=1), axis=0)
        groups = {"elements": self.segs(e)}
        kinds = {"Gamma": "boundary_wall", "S1": "boundary_inlet", "S2": "boundary_inlet",
                 "S3": "boundary_outlet", "S4": "boundary_outlet"}
        for t in sorted(set(m.btag)):
            k = kinds[TAGNAME[t]]
            groups[k] = groups.get(k, "") + " " + self.segs(m.bedges[m.btag == t][:, :2])
        return groups


def svg(fn, W, H, panels, extra):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" '
           f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
           f'width="{W:.2f}mm" height="{H:.2f}mm" viewBox="0 0 {W:.3f} {H:.3f}">']
    for name in ("elements", "boundary_wall", "boundary_inlet", "boundary_outlet"):
        st = STY[name]
        out.append(f'<g inkscape:groupmode="layer" inkscape:label="{name}" id="{name}">')
        for i, p in enumerate(panels):
            d = p.layers().get(name, "").strip()
            if d:
                out.append(f'<path id="{name}_{i}" style="fill:none;stroke:{st["color"]};'
                           f'stroke-width:{st["w"] * PT:.4f};stroke-linecap:round;stroke-linejoin:round" d="{d}"/>')
        out.append("</g>")
    for name, body in extra:
        out.append(f'<g inkscape:groupmode="layer" inkscape:label="{name}" id="{name}">')
        out += body
        out.append("</g>")
    out.append("</svg>")
    with open(fn, "w") as f:
        f.write("\n".join(out))


def text(x, y, s, anchor="middle", sub=None, italic=True):
    st = FONT + (";font-style:italic" if italic else "") + f";text-anchor:{anchor}"
    if sub:
        s = f'{s}<tspan style="font-style:normal;font-size:2.12px" dy="0.7">{sub}</tspan>'
    return f'<text x="{x:.2f}" y="{y:.2f}" style="{st}">{s}</text>'


def frame(p, box, dash=True):
    (x0, y0), (x1, y1) = p.px((box[0], box[3])), p.px((box[1], box[2]))
    da = ";stroke-dasharray:1.2,0.8" if dash else ""
    return (f'<rect x="{x0:.3f}" y="{y0:.3f}" width="{x1 - x0:.3f}" height="{y1 - y0:.3f}" '
            f'style="fill:none;stroke:#000000;stroke-width:{0.5 * PT:.4f}{da}"/>')


def labels_full(p):
    t = []
    for (x, y, s, sub, anc) in ((-0.15, 0.5, "S", "1", "end"), (-0.15, 3.5, "S", "2", "end"),
                                (12.15, 3.5, "S", "3", "start"), (12.15, 0.5, "S", "4", "start")):
        X, Y = p.px((x, y))
        t.append(text(X, Y + 1.0, s, anchor=anc, sub=sub))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="mesh_figure")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    full_box = (0.0, 12.0, 0.0, 4.0)

    # (a) cała siatka n=8: 15 mm/jedn. -> 180 x 60 mm, margines 5 mm
    p = Panel(8, full_box, 15.0, ox=5.0, oy=3.0)
    svg(os.path.join(a.out, "mesh_full_n8.svg"), 190.0, 66.0, [p],
        [("zoom_frame", [frame(p, ZOOM)]), ("labels", labels_full(p))])

    # (b,c) zbliżenia: 2 x 1.5 jedn., 45 mm/jedn. -> 90 x 67.5 mm
    for n in (13, 18):
        q = Panel(n, ZOOM, 45.0, ox=0.0, oy=0.0)
        svg(os.path.join(a.out, f"mesh_zoom_n{n}.svg"), 90.0, q.H, [q],
            [("zoom_frame", [frame(q, ZOOM, dash=False)]), ("labels", [])])

    # złożenie 190 mm: u góry (a), niżej (b) i (c) po 42 mm/jedn. (84 x 63 mm)
    pa = Panel(8, full_box, 15.0, ox=5.0, oy=6.0)
    pb = Panel(13, ZOOM, 42.0, ox=5.0, oy=6.0 + 60.0 + 12.0)
    pc = Panel(18, ZOOM, 42.0, ox=5.0 + 84.0 + 12.0, oy=6.0 + 60.0 + 12.0)
    lab = labels_full(pa) + [
        text(5.0, 4.0, "(a)", anchor="start", italic=False),
        text(5.0, 6.0 + 60.0 + 10.0, "(b)", anchor="start", italic=False),
        text(5.0 + 84.0 + 12.0, 6.0 + 60.0 + 10.0, "(c)", anchor="start", italic=False),
    ]
    frames = [frame(pa, ZOOM), frame(pb, ZOOM, dash=False), frame(pc, ZOOM, dash=False)]
    svg(os.path.join(a.out, "mesh_figure_190mm.svg"), 190.0, 6.0 + 60.0 + 12.0 + 63.0 + 3.0,
        [pa, pb, pc], [("zoom_frame", frames), ("labels", lab)])
    for n in (8, 13, 18):
        print(Mesh(n).info())


if __name__ == "__main__":
    main()
