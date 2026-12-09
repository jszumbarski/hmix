"""Pliki BLN (Golden Software Surfer, Base Map) z siatek obliczeniowych.

  python scripts/mesh_bln.py --n 8 13 18 --out mesh_bln

Dla każdej siatki n powstają pliki (współrzędne bezwymiarowe, jednostka = H):
  mesh_n{n}_triangles.bln   - każdy element jako zamknięty poligon (4 punkty), jak w instrukcji
  mesh_n{n}_edges.bln       - każda krawędź siatki raz, jako odcinek (2 punkty); linie nie dublują się,
                              więc grubość i kolor wychodzą równo - zalecane do rysunku
  mesh_n{n}_wall.bln        - ścianki (Gamma), połączone w łamane
  mesh_n{n}_inlet.bln       - wloty S1, S2
  mesh_n{n}_outlet.bln      - wyloty S3, S4
Siatka jest geometrycznie ta sama dla P1 i P2 (Taylor-Hood): rysujemy trójkąty, bez węzłów środkowych.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from hmix.mesh import Mesh, TAGS

FMT = "{:.6f},{:.6f}\n"


def write_blocks(path, blocks, flag=0):
    with open(path, "w", encoding="ascii", newline="\r\n") as f:   # CRLF - Surfer jest programem Windows
        for pts in blocks:
            f.write(f"{len(pts)},{flag}\n")
            for x, y in pts:
                f.write(FMT.format(x, y))
    return len(blocks)


def chains(segs):
    """Łączy odcinki (a,b) w łamane."""
    from collections import defaultdict
    adj = defaultdict(list)
    for a, b in segs:
        adj[a].append(b); adj[b].append(a)
    used = set(); out = []
    starts = [v for v in adj if len(adj[v]) == 1] + list(adj)
    for s in starts:
        for nb in adj[s]:
            e = frozenset((s, nb))
            if e in used:
                continue
            path = [s, nb]; used.add(e)
            while True:
                cur, prev = path[-1], path[-2]
                nxt = [v for v in adj[cur] if v != prev and frozenset((cur, v)) not in used]
                if len(adj[cur]) != 2 or not nxt:
                    break
                used.add(frozenset((cur, nxt[0]))); path.append(nxt[0])
            out.append(path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[8, 13, 18])
    ap.add_argument("--out", default="mesh_bln")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for n in a.n:
        m = Mesh(n)
        X = m.X1
        tri = [[X[i] for i in (t[0], t[1], t[2], t[0])] for t in m.tri]
        k = write_blocks(os.path.join(a.out, f"mesh_n{n}_triangles.bln"), tri)
        E = np.sort(np.vstack([m.tri[:, [0, 1]], m.tri[:, [1, 2]], m.tri[:, [2, 0]]]), axis=1)
        E = np.unique(E, axis=0)
        write_blocks(os.path.join(a.out, f"mesh_n{n}_edges.bln"), [[X[i], X[j]] for i, j in E])
        groups = {"wall": ["Gamma"], "inlet": ["S1", "S2"], "outlet": ["S3", "S4"]}
        for g, names in groups.items():
            mask = np.isin(m.btag, [TAGS[s] for s in names if s in TAGS])
            segs = [tuple(e) for e in m.bedges[mask][:, :2]]
            write_blocks(os.path.join(a.out, f"mesh_n{n}_{g}.bln"), [[X[i] for i in c] for c in chains(segs)])
        print(f"n={n}: {k} elementów, {len(E)} krawędzi")


if __name__ == "__main__":
    main()
