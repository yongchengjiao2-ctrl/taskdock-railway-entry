"""A rail planner for anonymous 60 km squares.

Input consists solely of population cells and a list of peaks. A structural
search produces the core. Geometric passes merge common approaches, curve
the lines and build feeders into neighbourhoods left out by the core.
"""

import os

# Keep numerical kernels single-threaded on both laptops and small runners.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import json
import math
import sys
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.sparse.csgraph import shortest_path


def edge(i, j):
    return (min(i, j), max(i, j))


def tours(dist):
    """Deterministic multi-start cycle construction, followed by 2-opt."""
    n = len(dist)
    i, j = np.triu_indices(n, 2)
    keep = (i != 0) | (j != n - 1)
    i, j = i[keep], j[keep]
    ii = i + 1
    jj = (j + 1) % n
    for start in range(n):
        seen = np.zeros(n, bool)
        order = np.empty(n, dtype=int)
        cur = start
        for s in range(n):
            order[s] = cur
            seen[cur] = True
            cur = int(np.argmin(np.where(seen, np.inf, dist[cur])))
        for _ in range(3 * n):
            if not i.size:
                break
            saving = (
                dist[order[i], order[ii]]
                + dist[order[j], order[jj]]
                - dist[order[i], order[j]]
                - dist[order[ii], order[jj]]
            )
            a = int(np.argmax(saving))
            if saving[a] < 1e-8:
                break
            l, r = ii[a], j[a] + 1
            order[l:r] = order[l:r][::-1]
        yield tuple(sorted(edge(int(a), int(b)) for a, b in zip(order, np.roll(order, 1))))


def paths(d, links):
    A = np.zeros_like(d)
    for i, j in links:
        A[i, j] = A[j, i] = d[i, j]
    return shortest_path(A, directed=False, method="FW")


def pair_mass(d, weights):
    z = np.zeros_like(d)
    np.divide(weights[:, None] * weights[None, :], d, out=z, where=d > 0)
    return z / max(1e-12, np.sum(z * d))


def chord_choices(d):
    i, j = np.triu_indices(len(d), 1)
    k = np.sort(d, axis=1)[:, min(6, len(d) - 1)]
    ok = d[i, j] <= 1.13 * np.maximum(k[i], k[j])
    return i[ok], j[ok], d[i[ok], j[ok]]


def improve(d, links, masses, chords, goal):
    """Add short chords at the highest reduction in passenger detour per km."""
    h = paths(d, links)
    while True:
        costs = (masses * h).sum(axis=(1, 2))
        val = costs.max()
        if val < goal:
            break
        a, b, dist = chords
        use = h[a, b] > dist * 1.015
        if not use.any():
            break
        a, b, dist = a[use], b[use], dist[use]
        one = h[a, :, None] + h[b, None, :] + dist[:, None, None]
        after = np.minimum(h, np.minimum(one, one.swapaxes(1, 2)))
        benefit = np.zeros(len(a))
        for m, avg in zip(masses, costs):
            new = (after * m).sum(axis=(1, 2))
            benefit += (avg - new) * (0.6 if avg < goal else 1.0)
        first = np.argmax(benefit / (dist**1.05))
        links.add((int(a[first]), int(b[first])))
        h = after[first]
    return links, val


def backbone(P, city):
    n = len(P)
    d = cdist(P, P)
    weight = city.density(P)
    weights = np.clip(np.sqrt(weight / max(1, np.median(weight))), 0.25, 2)
    masses = np.stack([pair_mass(d, np.ones(n)), pair_mass(d, weights)])
    chords = chord_choices(d)
    unique = sorted(set(tours(d)), key=lambda t: (sum(d[i, j] for i, j in t), t))
    best = None
    for t in unique[:9]:
        links, val = improve(d, set(t), masses, chords, 1.335)
        L = sum(d[i, j] for i, j in sorted(links))
        quality = L + max(0, val - 1.35) * 400
        if best is None or best[0] > quality:
            best = (quality, sorted(links), val)
    return best[1], best[2]


class City:
    def __init__(self, people):
        A = np.asarray(people, dtype=float)
        self.X = A[:, :2].copy()
        self.w = A[:, 2].copy()
        self.total = self.w.sum()
        self.tree = cKDTree(self.X)
        _, idx = self.tree.query(self.X, k=min(8, len(self.X)))
        delta = np.abs(self.X[idx] - self.X[:, None, :])
        spacing = [
            np.median(
                np.min(
                    np.where(
                        (delta[:, :, i] > 0.30) & (delta[:, :, 1 - i] < 0.12),
                        delta[:, :, i],
                        np.inf,
                    ),
                    axis=1,
                )
            )
            for i in [0, 1]
        ]
        cell_area = np.prod(spacing)
        if not np.isfinite(cell_area):
            cell_area = 0.8
        self.cell_area = float(np.clip(cell_area, 0.30, 1))
        density = float(self.w @ self.w / self.total) / self.cell_area
        # Population-weighted density gives a placement budget for the
        # catchment, with a ceiling to avoid chasing very sparse outskirts.
        self.target = float(
            np.clip(0.690 + 0.11 * math.log(max(0.1, density / 4800)), 0.60, 0.765)
        )

    def density(self, P):
        return np.array([self.w[k].sum() for k in self.tree.query_ball_point(P, 2.0)])


# Keep some slack relative to the sampled 1 km distance in the contest metric.
R = 0.9994


def near(pts, a, b):
    """One row of covered residents per candidate segment."""
    dx = b - a
    div = np.maximum(1e-10, (dx * dx).sum(axis=-1))
    t = np.clip(np.sum((pts - a) * dx, axis=-1) / div, 0.0, 1.0)
    d = (pts - a) - t[..., None] * dx
    return (d * d).sum(axis=-1) < R * R


def covered(city, p, q):
    dist = math.dist(p, q)
    possible = np.asarray(city.tree.query_ball_point(0.5 * (p + q), 1 + 0.5 * dist), dtype=int)
    return possible[near(city.X[possible], p, q)]


def bend(P, links, city):
    # Spend a little of each trunk's directness margin on gentle curves.
    pts = list(P)
    edges = set(links)
    hit = np.zeros(len(city.X), int)
    hit_edges = {}
    for a, b in links:
        hit_edges[a, b] = covered(city, P[a], P[b])
        hit[hit_edges[a, b]] += 1
    fractions = np.linspace(0.20, 0.80, 9)
    ratio = np.linspace(-0.138, 0.138, 31)
    uv = np.array(
        [
            (u, v)
            for u in fractions
            for v in ratio
            if 0.001 < abs(v) and math.hypot(u, v) + math.hypot(1 - u, v) < 1.037
        ]
    )
    order = sorted(links, key=lambda e: -math.dist(P[e[0]], P[e[1]]))
    for a, b in order:
        p, q = pts[a], pts[b]
        v = q - p
        length = math.dist(p, q)
        if length < 1.6:
            continue
        mid = np.clip(
            p + uv[:, 0, None] * v + uv[:, 1, None] * np.array([-v[1], v[0]]), -30.45, 30.45
        )
        old = hit_edges[a, b]
        hit[old] -= 1
        ids = np.array(city.tree.query_ball_point((p + q) * 0.5, 1.02 + 0.52 * length), int)
        ids = ids[hit[ids] == 0]
        X = city.X[ids]
        before = city.w[old[hit[old] == 0]].sum()
        reach = near(X, p, mid[:, None, :]) | near(X, q, mid[:, None, :])
        extra = np.linalg.norm(mid - p, axis=1) + np.linalg.norm(mid - q, axis=1) - length
        w = reach @ city.w[ids] - before - 0.55 * extra * city.total / 420
        g = int(np.argmax(w))
        if w[g] <= 0 or hit.astype(bool) @ city.w >= city.target * city.total:
            hit[old] += 1
            continue
        m = len(pts)
        pts.append(mid[g])
        edges.remove((a, b))
        for e in ((a, m), (b, m)):
            edges.add(e)
            hit[covered(city, pts[e[0]], pts[e[1]])] += 1
    return pts, edges, hit > 0


def options(city):
    # A station on the intersection of two catchments can serve both cells.
    X = city.X
    a, b = city.tree.query_pairs(2 * 0.993, output_type="ndarray").T
    keep = np.minimum(city.w[a], city.w[b]) > city.total / 13500
    p = X[a[keep]]
    q = X[b[keep]]
    d = q - p
    norm2 = (d * d).sum(axis=1, keepdims=True)
    shift = np.column_stack((-d[:, 1], d[:, 0])) * np.sqrt(
        np.maximum(0, 0.997**2 / np.maximum(1e-9, norm2) - 0.25)
    )
    mid = (p + q) * 0.5
    samples = np.clip(np.vstack([mid - shift, mid + shift]), -30.4, 30.4)
    return samples, a[keep], b[keep]


def stations(pts, edges):
    loc = []
    owner = []
    for a, b in sorted(edges):
        n = math.ceil(math.dist(pts[a], pts[b]) / 0.25)
        loc.extend(np.linspace(pts[a], pts[b], max(n, 1), endpoint=False))
        owner.extend([(a, b)] * max(n, 1))
    return np.array(loc), owner


def feeders(pts, edges, hit, city):
    """Serve as many previously uncovered people as possible per added km."""
    samples, i, j = options(city)
    cutoff = city.target * city.total
    # Anchors always lie on an existing line, with an actual graph junction.
    for _ in range(300):
        if city.w[hit].sum() >= cutoff:
            break
        loc, owner = stations(pts, edges)
        tree = cKDTree(np.vstack((loc, pts)))
        not_hit = np.flatnonzero(~hit)
        high = not_hit[np.argsort(-city.w[not_hit], kind="stable")[:500]]
        d, ix = tree.query(city.X[high])
        pos = tree.data[ix]
        aims = city.X[high] + (pos - city.X[high]) * (0.996 / np.maximum(d, 0.997))[:, None]
        pairgood = (~hit[i]) & (~hit[j])
        remaining = samples[np.r_[pairgood, pairgood]]
        if len(remaining) > 3700:
            val = city.w[i] + city.w[j]
            score = np.tile(val[pairgood], 2)
            remaining = remaining[np.argsort(-score, kind="stable")[:3700]]
        ends = np.vstack((aims, remaining))
        ds, ix = tree.query(ends)
        ok = (ds >= 0.20) & (ds <= 8)
        if not ok.any():
            ok = ds > 0.003
        if not ok.any():
            break
        ends, ds, ix = ends[ok], ds[ok], ix[ok]
        starts = tree.data[ix]
        best = -1
        merit = -1.0
        for low, highd in ((0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.1), (8.1, 100.0)):
            sub = np.where((ds > low) & (ds <= highd))[0]
            if not sub.size:
                continue
            mid = (starts[sub] + ends[sub]) * 0.5
            radius = 1 + ds[sub] * 0.5
            matches = city.tree.query_ball_point(mid, radius)
            sizes = np.fromiter((len(s) for s in matches), int, count=len(sub))
            row = np.repeat(sub, sizes)
            if not row.size:
                continue
            cols = np.concatenate(matches).astype(int)
            keep = ~hit[cols]
            row, cols = row[keep], cols[keep]
            ok = near(city.X[cols], starts[row], ends[row])
            gain = np.bincount(row[ok], weights=city.w[cols[ok]], minlength=len(ends))
            score = gain / (ds + 0.22)
            pick = int(np.argmax(score))
            if score[pick] > merit:
                merit = score[pick]
                best = pick
        if best < 0 or merit <= 0:
            break
        start = starts[best]
        end = ends[best]
        anchor = int(ix[best])
        if anchor < len(loc):
            a, b = owner[anchor]
            if math.dist(pts[a], start) < 1e-6:
                parent = a
            else:
                edges.remove((a, b))
                parent = len(pts)
                pts.append(start)
                edges.update([(a, parent), (b, parent)])
        else:
            parent = anchor - len(loc)
        edges.add((parent, len(pts)))
        pts.append(end)
        hit[covered(city, start, end)] = True
    return pts, sorted(edges)


def optimize(P, city, initial, rounds=35000, seed=415):
    """Search for a shorter set of connected inter-peak lines.

    Score changes using shortest paths on the peak graph, actual population
    gains along the lines, and the length of vulnerable connectors. A fixed
    proposal count makes the search independent of the speed of the host.
    """
    import random

    n = len(P)
    rng = random.Random(seed)
    d = cdist(P, P)
    candidates = set(initial)
    for a in range(n):
        for b in np.argsort(d[a], kind="stable")[1:8]:
            candidates.add(edge(a, int(b)))
    pairs = sorted(candidates)
    E = len(pairs)
    incident = [[] for i in range(n)]
    for k, (a, b) in enumerate(pairs):
        incident[a].append(k)
        incident[b].append(k)
    rows = [covered(city, P[a], P[b]) for a, b in pairs]
    length = [d[a, b] for a, b in pairs]
    w = city.density(P)
    intensity = np.clip(np.sqrt(w / np.maximum(1, np.median(w))), 0.33, 2.0)
    masses = np.stack((pair_mass(d, np.ones(n)), pair_mass(d, intensity)))
    area = city.cell_area * np.searchsorted(
        np.cumsum(np.sort(city.w)[::-1]), city.target * city.total
    )
    # Sparse regions can spend a little more of their network on radial
    # links. Large conurbations demand almost continuous redundancy.
    extra = math.exp(-max(0, city.total / 1e6 - 2.6) * 1.45)
    limit = 1.342 + 0.086 * extra
    risk = 0.004 + 0.219 * extra
    credit = 0.55 * area
    value = np.minimum(city.w, np.percentile(city.w, 92) * 1.4) * credit / city.total
    used = [pairs.index(e) for e in initial]
    chosen = [False] * E
    count = np.zeros(len(city.w), np.int32)
    degree = np.zeros(n, np.int32)
    for j in used:
        chosen[j] = True
        count[rows[j]] += 1
        a, b = pairs[j]
        degree[a] += 1
        degree[b] += 1

    def evaluate(edges):
        adj = [[] for i in range(n)]
        matrix = np.zeros_like(d)
        km = 0.0
        for j in edges:
            a, b = pairs[j]
            adj[a].append(b)
            adj[b].append(a)
            matrix[a, b] = matrix[b, a] = length[j]
            km += length[j]
        disc = [-1] * n
        timer = 0
        fragile = 0.0

        def visit(x, parent):
            nonlocal timer, fragile
            low = disc[x] = timer
            timer += 1
            for y in adj[x]:
                if y == parent:
                    continue
                if disc[y] < 0:
                    child = visit(y, x)
                    if child > disc[x]:
                        fragile += matrix[x, y]
                    low = min(low, child)
                else:
                    low = min(low, disc[y])
            return low

        visit(0, -1)
        if timer < n:
            return 1.0e9, False
        kmcost = km + max(0.0, fragile - risk * km) * 3.2
        if fragile - risk * km > 45:
            return 5.0e4 + kmcost, False
        h = shortest_path(matrix, method="FW", directed=False, overwrite=True)
        detour = (masses * h).sum(axis=(1, 2)).max()
        kmcost += max(0.0, detour - limit) * 770 + 13 * (detour - 1.0)
        kmcost -= value[count > 0].sum()
        return kmcost, bool(detour <= limit + 0.006 and fragile <= risk * km + 0.25)

    cost, okay = evaluate(used)
    best = cost if okay else np.inf
    saved = used[:]
    for step in range(rounds):
        if step in (rounds // 2, rounds * 3 // 4):
            used = saved[:]
            chosen = [False] * E
            count.fill(0)
            degree.fill(0)
            for j in used:
                chosen[j] = True
                count[rows[j]] += 1
                a, b = pairs[j]
                degree[a] += 1
                degree[b] += 1
            cost, _ = evaluate(used)
        heat = 1.75 * math.exp(-3.85 * step / rounds) + 0.018
        r = rng.random()
        p = rng.randrange(len(used))
        old = used[p] if r < 0.88 else None
        if old is not None:
            a, b = pairs[old]
            if r < 0.16:
                new = None
            elif degree[a] == 1 or degree[b] == 1:
                new = rng.choice(incident[a if degree[a] == 1 else b])
            elif rng.random() < 0.83:
                new = rng.choice(incident[rng.choice((a, b))])
            else:
                new = rng.randrange(E)
        else:
            new = rng.randrange(E)
        if new is not None and chosen[new]:
            continue
        if old is not None:
            if (degree[a] == 1 and (new is None or a not in pairs[new])) or (
                degree[b] == 1 and (new is None or b not in pairs[new])
            ):
                continue
            count[rows[old]] -= 1
        trial = used[:]
        if old is not None:
            trial.pop(p)
        if new is not None:
            trial.append(new)
            count[rows[new]] += 1
        nxt, ok = evaluate(trial)
        if nxt < best and ok:
            saved = trial[:]
            best = nxt
        if nxt < cost or (
            nxt - cost < 15 * heat and rng.random() < math.exp((cost - nxt) / heat)
        ):
            used = trial
            cost = nxt
            if old is not None:
                chosen[old] = False
                degree[a] -= 1
                degree[b] -= 1
            if new is not None:
                chosen[new] = True
                a, b = pairs[new]
                degree[a] += 1
                degree[b] += 1
        else:
            if old is not None:
                count[rows[old]] += 1
            if new is not None:
                count[rows[new]] -= 1
    return best, sorted(pairs[j] for j in saved)


def share_routes(P, edges, city):
    """Allow nearby services to use a shared trunk to a free-position junction.

    Evaluate each change against the same all-pairs and high-demand detour
    targets as the topology search. A pair may share only part of the
    theoretical best joint approach when directness is tight.
    """
    import networkx as nx
    import itertools

    points = list(P)
    trunk = set(edges)
    n = len(P)
    d = cdist(P, P)
    weight = city.density(P)
    w = np.clip(np.sqrt(weight / max(1, np.median(weight))), 0.33, 2.0)
    masses = np.stack([pair_mass(d, np.ones(n)), pair_mass(d, w)])
    extra = math.exp(-max(0, city.total / 1e6 - 2.6) * 1.45)
    risk = 0.005 + 0.22 * extra
    limit = 1.352 + 0.086 * extra
    value = (
        0.55
        * city.cell_area
        * np.searchsorted(np.cumsum(np.sort(city.w)[::-1]), city.target * city.total)
        / city.total
    )
    credit = value * np.minimum(city.w, np.percentile(city.w, 93))
    hit = np.zeros(len(city.X), int)
    for a, b in sorted(trunk):
        hit[covered(city, points[a], points[b])] += 1

    def feasible(pts, es):
        locations = np.asarray(pts)
        hops = paths(cdist(locations, locations), es)
        if (masses * hops[:n, :n]).sum(axis=(1, 2)).max() > limit:
            return False
        g = nx.Graph()
        g.add_edges_from(sorted(es))
        total = sum(math.dist(pts[x], pts[y]) for x, y in sorted(es))
        return sum(math.dist(pts[x], pts[y]) for x, y in nx.bridges(g)) < total * risk + 0.3

    def neighbours(i):
        return sorted(a + b - i for a, b in trunk if a == i or b == i)

    # Acute angles have the greatest potential to share an approach.
    for _ in range(20):
        j = len(points)
        potential = []
        for x in range(j):
            nbr = neighbours(x)
            if len(nbr) < 2:
                continue
            for a, b in itertools.combinations(nbr, 2):
                p, q, r = points[x], points[a], points[b]
                u, v = q - p, r - p
                lu, lv = np.linalg.norm(u), np.linalg.norm(v)
                cos = float(u @ v / (lu * lv))
                if cos < -0.28:
                    continue
                # Fermat point obtained by weighted geometric median updates.
                tri = np.stack([p, q, r])
                z = tri.mean(axis=0)
                for k in range(11):
                    inv = 1.0 / np.maximum(1.0e-7, np.linalg.norm(tri - z, axis=1))
                    z = inv @ tri / inv.sum()
                length = lu + lv
                gain = length - np.linalg.norm(tri - z, axis=1).sum()
                if gain < 0.075:
                    continue
                potential.append((-gain, x, a, b, z))
        potential.sort(key=lambda it: it[:4])
        candidate = None
        for neg, x, a, b, z in potential[:30]:
            if candidate is not None and -neg < candidate[0] * 0.75:
                break
            old = {edge(x, a), edge(x, b)}
            p, q, r = points[x], points[a], points[b]
            length = math.dist(p, q) + math.dist(p, r)
            for frac in (1.0, 0.68, 0.38, 0.16):
                mid = p + (z - p) * frac
                savings = length - sum(math.dist(mid, k) for k in (p, q, r))
                if savings < 0.045:
                    continue
                added = {(x, j), (a, j), (b, j)}
                es = trunk.difference(old).union(added)
                newpts = points + [mid]
                if not feasible(newpts, es):
                    continue
                cnt = hit.copy()
                for i, k in sorted(old):
                    cnt[covered(city, points[i], points[k])] -= 1
                for i, k in sorted(added):
                    cnt[covered(city, newpts[i], newpts[k])] += 1
                score = savings + credit[cnt > 0].sum() - credit[hit > 0].sum()
                if score > 0.04 and (candidate is None or score > candidate[0]):
                    candidate = score, newpts, es, cnt
        if candidate is None:
            break
        _, points, trunk, hit = candidate
    return np.array(points), sorted(trunk)


def tighten(pts, links, n, city):
    """Shorten unused feeder tails and flatten optional bends.

    Distances never increase along the existing routes. The original peaks
    remain fixed even when their surrounded population is already covered.
    """
    import networkx as nx

    pts = [p.copy() for p in pts]
    g = nx.Graph()
    g.add_edges_from(links)
    hits = np.zeros(len(city.X), int)
    cells = {}
    for u, v in links:
        s = covered(city, pts[u], pts[v])
        cells[edge(u, v)] = s
        hits[s] += 1
    for _ in range(3):
        for i in reversed(range(n, len(pts))):
            if i not in g or g.degree(i) > 2:
                continue
            nbr = sorted(g[i])
            if not nbr:
                continue
            p = pts[i]
            a = pts[nbr[0]]
            old = np.concatenate([cells[edge(i, j)] for j in nbr])
            np.add.at(hits, old, -1)
            alone = old[hits[old] == 0]
            if len(nbr) == 1:
                if city.w[hits > 0].sum() >= city.total * city.target:
                    g.remove_node(i)
                    continue
                if not alone.size:
                    g.remove_node(i)
                    continue
                direction = p - a
                length = np.linalg.norm(direction)
                direction /= max(1.0e-9, length)
                angles = np.linspace(-0.9, 0.9, 61)
                unit = direction * np.cos(angles[:, None]) + np.array(
                    [-direction[1], direction[0]]
                ) * np.sin(angles[:, None])
                proj = unit @ (city.X[alone] - a).T
                off2 = np.maximum(0, np.sum((city.X[alone] - a) ** 2, axis=1) - proj**2)
                along = np.sqrt(np.maximum(0, R**2 - off2))
                ok = ((off2 < R**2) & (proj + along >= 0)).all(axis=1)
                cost = np.where(ok, np.max(proj - along, axis=1) + 0.0001, np.inf)
                best = np.argmin(cost)
                if cost[best] < length and cost[best] > 0.01:
                    q = a + unit[best] * cost[best]
                    if np.max(abs(q)) < 30.48:
                        pts[i] = q
            else:
                b = pts[nbr[1]]
                if np.linalg.norm(a - b) > 0.04:
                    goals = (a + b) * 0.5 + np.linspace(0, 1, 13)[:, None] * (p - (a + b) * 0.5)
                    feasible = near(city.X[alone], a, goals[:, None, :]) | near(
                        city.X[alone], b, goals[:, None, :]
                    )
                    pts[i] = (
                        goals[np.argmax(feasible.all(axis=1))]
                        if feasible.all(axis=1).any()
                        else p
                    )
            covered_now = [covered(city, pts[i], pts[j]) for j in nbr]
            if alone.size and not np.isin(alone, np.concatenate(covered_now)).all():
                pts[i] = p
                covered_now = [cells[edge(i, j)] for j in nbr]
            for j, ix in zip(nbr, covered_now):
                cells[edge(i, j)] = ix
                hits[ix] += 1
    keep = sorted(g.nodes)
    remap = {i: j for j, i in enumerate(keep)}
    return np.array([pts[i] for i in keep]), sorted(
        edge(remap[i], remap[j]) for i, j in g.edges
    )


def paths_mst(P):
    from scipy.sparse.csgraph import minimum_spanning_tree

    T = minimum_spanning_tree(cdist(P, P)).tocoo()
    return sorted(edge(int(i), int(j)) for i, j in zip(T.row, T.col))


def solve(data):
    P = np.asarray(data["peaks"], dtype=float)
    n = len(P)
    if n < 2:
        raise ValueError("Two or more distinct population peaks are required.")
    if n == 2:
        return dict(nodes=P.tolist(), links=[[0, 1]], peaks=list(range(n)))
    city = City(data["people"])
    links, det = backbone(P, city)
    tree = paths_mst(P)
    options = [
        optimize(P, city, links),
        optimize(P, city, tree, rounds=45000, seed=184),
        optimize(P, city, tree, rounds=41000, seed=6184),
    ]
    shortest = math.inf
    for loss, edges in sorted(options):
        if not math.isfinite(loss):
            continue
        junctions, shared = share_routes(P, edges, city)
        pts, links2, hit = bend(junctions, shared, city)
        pts, links2 = feeders(pts, links2, hit, city)
        pts, links2 = tighten(pts, links2, n, city)
        net_length = sum(math.dist(pts[u], pts[v]) for u, v in links2)
        if net_length < shortest:
            shortest = net_length
            net = dict(
                nodes=pts.tolist(), links=[list(e) for e in links2], peaks=list(range(n))
            )
    if math.isinf(shortest):
        pts, links, hit = bend(P, links, city)
        pts, links = feeders(pts, links, hit, city)
        return dict(
            nodes=np.asarray(pts).tolist(), links=[list(e) for e in links], peaks=list(range(n))
        )
    return net


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        data = json.load(f)
    layout = solve(data)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(layout, f, separators=(",", ":"))
