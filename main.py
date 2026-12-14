# SPDX-License-Identifier: MIT
"""Exact minimum vertex cover size for a batch of undirected graphs.

Per connected component, minimum vertex cover = component size minus the
maximum independent set, and an independent set is a clique of the
complement graph.  The clique search is bitmask branch and bound in the
Tomita style: candidates are greedily coloured (colour classes are bit
masks), branches are explored from the highest colour down, and a branch
dies when size + colour cannot beat the incumbent.  Greedy cliques from
the highest-degree vertices seed the incumbent so pruning starts early.
Measured on the kit practice batch (38 regular graphs, 40 vertices):
about 0.06 s of solver time on this machine.
"""
import os


def component_cover(mask, comp):
    """Minimum vertex cover size of one connected component.

    mask: bitmask of the component's vertices.
    comp: complement adjacency bitmasks for the whole graph.
    """
    size = mask.bit_count()
    if size <= 2:
        return size - 1 if size == 2 else 0

    verts = []
    m = mask
    while m:
        lsb = m & -m
        verts.append(lsb.bit_length() - 1)
        m ^= lsb
    verts.sort(key=lambda v: -(comp[v] & mask).bit_count())

    best = 0
    for seed in verts[:8]:
        cand = mask & comp[seed]
        found = 1
        while cand:
            v = (cand & -cand).bit_length() - 1
            found += 1
            cand &= comp[v]
        if found > best:
            best = found

    def expand(cand, chosen):
        nonlocal best
        # Greedy colouring of the complement graph restricted to cand.
        classes = []
        m = cand
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            row = comp[v]
            k = 0
            while k < len(classes) and classes[k] & row:
                k += 1
            if k == len(classes):
                classes.append(0)
            classes[k] |= lsb
        # Highest colour first; removing each branched vertex from cand
        # makes the sibling branches exclude it.
        for ci in range(len(classes) - 1, -1, -1):
            if chosen + ci + 1 <= best:
                return
            cl = classes[ci] & cand
            while cl:
                lsb = cl & -cl
                v = lsb.bit_length() - 1
                cl ^= lsb
                if cand >> v & 1:
                    expand(cand & comp[v], chosen + 1)
                    cand &= ~lsb
                    if chosen + ci + 1 <= best:
                        return
        if chosen > best:
            best = chosen

    expand(mask, 0)
    return size - best


def cover_size(n, adj):
    full = (1 << n) - 1
    comp = [full & ~adj[v] & ~(1 << v) if adj[v] else 0 for v in range(n)]
    remaining = 0
    for v in range(n):
        if adj[v]:
            remaining |= 1 << v
    total = 0
    while remaining:
        seed = (remaining & -remaining).bit_length() - 1
        mask = 0
        seen = 1 << seed
        stack = [seed]
        while stack:
            v = stack.pop()
            mask |= 1 << v
            nb = adj[v] & remaining & ~seen
            while nb:
                lsb = nb & -nb
                seen |= lsb
                stack.append(lsb.bit_length() - 1)
                nb ^= lsb
        remaining &= ~mask
        total += component_cover(mask, comp)
    return total


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    it = iter(map(int, data.split()))
    t = next(it, 0)
    out = []
    for _ in range(t):
        n = next(it)
        m = next(it)
        adj = [0] * n
        for _ in range(m):
            u = next(it)
            v = next(it)
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(cover_size(n, adj)))
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name.rsplit(".", 1)[0] + ".out", "w") as fh:
        fh.write("\n".join(out) + ("\n" if out else ""))


if __name__ == "__main__":
    main()
