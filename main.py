"""Exact nonnegative shortest paths with grouped, early-stopping searches."""
import os
import gc
from heapq import heappop, heappush
from itertools import islice

gc.disable()


def solve(data):
    it = iter(map(int, data.split()))
    n, m, q = next(it), next(it), next(it)
    if not m:
        return '\n'.join('0' if s == t else '-1' for s, t in zip(it, it))
    # Pack the vertex into low bits; distance order remains exact.
    shift = (n-1).bit_length()
    mask = (1 << shift) - 1
    graph = [[] for _ in range(n)]
    edge_tokens = islice(it, 3*m)
    for u, v, w in zip(edge_tokens, edge_tokens, edge_tokens):
        if u != v:
            graph[u].append((w << shift) | v)
    groups = {}
    answers = [-1] * q
    for i, (s, t) in enumerate(zip(it, it)):
        if s == t:
            answers[i] = 0
        elif graph[s]:
            groups.setdefault(s, []).append((t, i))
    inf = 10**30
    blank = [inf] * n
    push, pop = heappush, heappop
    for s, queries in groups.items():
        targets = bytearray(n)
        remaining = 0
        for t, _ in queries:
            if not targets[t]:
                targets[t] = 1
                remaining += 1
        dist = blank.copy()
        dist[s] = s
        heap = [s]
        while heap:
            key = pop(heap)
            u = key & mask
            if key != dist[u]:
                continue
            d = key - u
            if targets[u]:
                remaining -= 1
                if not remaining:
                    break
            for edge in graph[u]:
                v = edge & mask
                z = d + edge
                if z < dist[v]:
                    dist[v] = z
                    push(heap, z)
        for t, i in queries:
            d = dist[t]
            if d != inf:
                answers[i] = d >> shift
    return '\n'.join(map(str, answers))


def main():
    root = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    output = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = next(f for f in os.listdir(root) if f.endswith('.in'))
    with open(os.path.join(root, name), 'rb') as f:
        result = solve(f.read())
    with open(os.path.join(output, name[:-3] + '.out'), 'w') as f:
        f.write(result + '\n')


if __name__ == '__main__':
    main()
