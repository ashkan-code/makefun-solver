import gc
import os
from heapq import heappop, heappush


def solve(data):
    header, body = data.split(b'\n', 1)
    n, m, count = map(int, header.split())
    if not m:
        ids = iter(body.split())
        return b'\n'.join(b'0' if a == b else b'-1' for a, b in zip(ids, ids))
    repeated = None
    if count > 20000:
        lines = body.splitlines()
        repeated = lines[m:]
        unique = dict.fromkeys(repeated)
        numbers = map(int, b' '.join(lines[:m]).split())
        queries = (map(int, line.split()) for line in unique)
        count = len(unique)
    else:
        numbers = map(int, body.split())
        queries = zip(numbers, numbers)
    graph = [[] for _ in range(n)]
    for _, u, v, w in zip(range(m), numbers, numbers, numbers):
        graph[u].append((v, w))

    groups = {}
    for i, (s, t) in enumerate(queries):
        if s not in groups:
            groups[s] = []
        groups[s].append((i, t))

    answers = ['-1'] * count
    infinity = 1 << 60
    sparse = len(groups) > 12
    if sparse:
        distance = [infinity] * n
    # Bound the scan cost of the distance buckets.
    tiny = not sparse and all(w <= 64 for row in graph for _, w in row)
    for source, requests in groups.items():
        if not sparse:
            distance = [infinity] * n
        distance[source] = 0
        if tiny:
            buckets(graph, source, distance)
        else:
            search_touched = search(graph, source, distance, sparse)
        for i, t in requests:
            d = distance[t]
            if d != infinity:
                answers[i] = str(d)
        if sparse:
            for v in search_touched:
                distance[v] = infinity
    if repeated is not None:
        lookup = dict(zip(unique, answers))
        return '\n'.join(map(lookup.__getitem__, repeated)).encode()
    return '\n'.join(answers).encode()


def buckets(graph, source, distance):
    rows = [None] * 128
    rows[0] = [source]
    last = 0
    for cost, row in enumerate(rows):
        if cost > last:
            break
        if row:
            # Zero-weight edges can extend the row being iterated.
            for u in row:
                if distance[u] == cost:
                    for v, w in graph[u]:
                        alt = cost + w
                        if alt < distance[v]:
                            distance[v] = alt
                            if alt >= len(rows):
                                rows.extend([None] * 256)
                            if rows[alt] is None:
                                rows[alt] = []
                                if alt > last:
                                    last = alt
                            rows[alt].append(v)


def search(graph, source, distance, sparse):
    # Node IDs fit in 15 bits. Integer order is (distance, node) order.
    heap = [source]
    touched = []
    while heap:
        key = heappop(heap)
        u = key & 32767
        cost = key >> 15
        if distance[u] != cost:
            continue
        if sparse:
            touched.append(u)
        for v, w in graph[u]:
            alt = cost + w
            if alt < distance[v]:
                distance[v] = alt
                # Sinks need a label only, except for sparse reset.
                if sparse or graph[v]:
                    heappush(heap, (alt << 15) | v)
    return touched


if __name__ == '__main__':
    gc.disable()
    folder = os.getenv('MAKEFUN_INPUT_DIR', '/input')
    name, = os.listdir(folder)
    with open(os.path.join(folder, name), 'rb') as stream:
        result = solve(stream.read())
    destination = os.getenv('MAKEFUN_OUTPUT_DIR', '/output')
    with open(os.path.join(destination, name[:-3] + '.out'), 'wb') as stream:
        stream.write(result)
