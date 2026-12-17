# Minimum vertex cover, exact and fast: bipartite graphs via
# Konig matching, otherwise complement max clique with MCS
# coloring bound per component. Three greedy seeds only; the
# bound does the work, seeds just warm the lower bound.
import os
import sys

sys.setrecursionlimit(10000)


def max_clique(cadj, verts):
    best = 0
    cand = sorted(verts, key=lambda v: -cadj[v].bit_count())
    for seed in cand[:3]:
        size = 1
        pool = cadj[seed]
        while pool:
            m = pool
            bv = -1
            bd = -1
            while m:
                lsb = m & -m
                v = lsb.bit_length() - 1
                m ^= lsb
                d = (cadj[v] & pool).bit_count()
                if d > bd:
                    bd = d
                    bv = v
            size += 1
            pool &= cadj[bv]
        if size > best:
            best = size
    full = 0
    for v in verts:
        full |= 1 << v

    def expand(size, pool):
        nonlocal best
        order = []
        bounds = []
        color = 0
        uncolored = pool
        while uncolored:
            color += 1
            avail = uncolored
            uncolored = 0
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                avail ^= lsb
                order.append(v)
                bounds.append(color)
                uncolored |= avail & cadj[v]
                avail &= ~cadj[v]
        for i in range(len(order) - 1, -1, -1):
            if size + bounds[i] <= best:
                return
            v = order[i]
            new_pool = pool & cadj[v]
            if new_pool:
                expand(size + 1, new_pool)
            elif size + 1 > best:
                best = size + 1
            pool &= ~(1 << v)

    expand(0, full)
    return best


def bipartite_cover(adj, n):
    color = [-1] * n
    left = []
    for s in range(n):
        if color[s] != -1:
            continue
        color[s] = 0
        stack = [s]
        while stack:
            v = stack.pop()
            if color[v] == 0:
                left.append(v)
            m = adj[v]
            while m:
                lsb = m & -m
                u = lsb.bit_length() - 1
                m ^= lsb
                if color[u] == -1:
                    color[u] = color[v] ^ 1
                    stack.append(u)
                elif color[u] == color[v]:
                    return None
    match_r = [-1] * n

    def try_k(u, seen):
        m = adj[u]
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            if seen[v]:
                continue
            seen[v] = True
            if match_r[v] == -1 or try_k(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    total = 0
    for u in left:
        if try_k(u, [False] * n):
            total += 1
    return total


def cover_size(adj, n):
    if n == 0:
        return 0
    bip = bipartite_cover(adj, n)
    if bip is not None:
        return bip
    # connected components on non-isolated vertices
    seen = 0
    total = 0
    for s in range(n):
        if adj[s] == 0 or (seen >> s) & 1:
            continue
        comp = []
        stack = [s]
        seen |= 1 << s
        while stack:
            v = stack.pop()
            comp.append(v)
            m = adj[v] & ~seen
            while m:
                lsb = m & -m
                u = lsb.bit_length() - 1
                m ^= lsb
                seen |= lsb
                stack.append(u)
        if len(comp) == 1:
            continue
        comp_mask = 0
        for v in comp:
            comp_mask |= 1 << v
        cadj = [0] * n
        for v in comp:
            cadj[v] = comp_mask & ~adj[v] & ~(1 << v)
        total += len(comp) - max_clique(cadj, comp)
    return total


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out = []
    for _ in range(nums[0]):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        for _ in range(m):
            u = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if u != v:
                adj[u] |= 1 << v
                adj[v] |= 1 << u
        out.append(str(cover_size(adj, n)))
    return "\n".join(out) + "\n"


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as f:
        data = f.read()
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + name.rsplit(".", 1)[0] + ".out", "w") as f:
        f.write(solve(data))


if __name__ == "__main__":
    main()
