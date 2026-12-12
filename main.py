"""Exact shortest paths in a directed graph with nonnegative weights."""
import gc
import os
from heapq import heapify, heappop, heappush
from itertools import islice

gc.disable()
# A simple path has at most 24,999 edges of weight at most 10**12,
# and a packed key uses at most 15 additional bits for its vertex.
INF = 1 << 80


def heap_search(graph, start, remaining, distance, marked, mask):
    push, pop = heappush, heappop
    distance[start] = start
    queue = [start]
    while queue:
        key = pop(queue)
        u = key & mask
        if key != distance[u]:
            continue
        if marked[u]:
            remaining -= 1
            if not remaining:
                break
        base = key - u
        for edge in graph[u]:
            v = edge & mask
            new = base + edge
            if new < distance[v]:
                distance[v] = new
                push(queue, new)


def terminal_search(graph, start, distance, mask):
    # Sink distances still get relaxed, but sinks never need to be expanded.
    push, pop = heappush, heappop
    distance[start] = start
    initial = graph[start]
    if len(initial) >= 64:
        # Build a wide first frontier in linear time.
        queue = []
        for key in initial:
            v = key & mask
            if key < distance[v]:
                distance[v] = key
                if graph[v]:
                    queue.append(key)
        heapify(queue)
    else:
        queue = [start]
    while queue:
        key = pop(queue)
        u = key & mask
        if key != distance[u]:
            continue
        base = key - u
        for edge in graph[u]:
            v = edge & mask
            new = base + edge
            if new < distance[v]:
                distance[v] = new
                if graph[v]:
                    push(queue, new)


def load_adaptive():
    # The official runner uses -P, so add the entrypoint's directory on demand.
    import sys

    directory = os.path.dirname(os.path.abspath(__file__))
    if directory not in sys.path:
        sys.path.insert(0, directory)
    import adaptive_paths

    return adaptive_paths


def solve_flat_groups(graph, groups, answers, n, shift, mask, small_weights):
    # Flat query lists keep the common few-source case cheap to assemble.
    # Target marking deduplicates the search without a dictionary per source.
    blank = [INF] * n
    for start, queries in groups.items():
        distance = blank.copy()
        if not small_weights and len(queries) * 8 >= n:
            terminal_search(graph, start, distance, mask)
        else:
            marked = bytearray(n)
            remaining = 0
            for t, _ in queries:
                if not marked[t]:
                    marked[t] = 1
                    remaining += 1
            if small_weights and remaining >= 16:
                if not load_adaptive().bucket_search(graph, start, remaining, distance, marked, shift, mask):
                    distance = blank.copy()
                    heap_search(graph, start, remaining, distance, marked, mask)
            else:
                heap_search(graph, start, remaining, distance, marked, mask)
        for t, index in queries:
            key = distance[t]
            if key != INF:
                answers[index] = str(key >> shift)


def solve(data, allow_reverse=True):
    header_end = data.index(b'\n')
    n, m, q = map(int, data[:header_end].split())
    if not m:
        tokens = iter(data[header_end + 1:].split())
        return '\n'.join('0' if s == t else '-1' for s, t in zip(tokens, tokens))

    repeated = None
    if q > max(1024, n * 2):
        rows = data.rsplit(b'\n', q + 1)
        sample = rows[1:257]
        if len(set(sample)) * 2 < len(sample):
            query_rows = rows[1:-1]
            repeated = dict.fromkeys(query_rows)
    tokens = iter(map(int, (data if repeated is None else rows[0]).split()))
    next(tokens)
    next(tokens)
    next(tokens)
    # Edges and heap keys both pack a vertex below the weight or distance.
    # Subtracting the current vertex leaves a base that can add an edge key.
    shift = (n - 1).bit_length()
    mask = (1 << shift) - 1
    graph = [[] for _ in range(n)]
    edge_tokens = islice(tokens, 3 * m)
    small_weights = True
    weighted_edges = zip(edge_tokens, edge_tokens, edge_tokens)
    # Once a large weight is seen, the graph is built with no bucket checks.
    for u, v, weight in weighted_edges:
        if u != v:
            graph[u].append((weight << shift) | v)
            if weight >= 128:
                small_weights = False
                break
    for u, v, weight in weighted_edges:
        if u != v:
            graph[u].append((weight << shift) | v)

    if repeated is None:
        answers = ['-1'] * q
        flat = {}
        for index, (s, t) in enumerate(zip(tokens, tokens)):
            if s == t:
                answers[index] = '0'
            elif graph[s]:
                flat.setdefault(s, []).append((t, index))
        if len(flat) <= 16:
            solve_flat_groups(graph, flat, answers, n, shift, mask, small_weights)
            return '\n'.join(answers)
        groups = {}
        for s, queries in flat.items():
            targets = {}
            for t, index in queries:
                targets.setdefault(t, []).append(index)
            groups[s] = targets
    else:
        answers = ['-1'] * len(repeated)
        groups = {}
        for index, row in enumerate(repeated):
            s, t = map(int, row.split())
            if s == t:
                answers[index] = '0'
            elif graph[s]:
                groups.setdefault(s, {})[t] = [index]

    result = load_adaptive().finish(
        graph, groups, answers, n, m, shift, mask, small_weights, repeated, allow_reverse,
        heap_search, terminal_search,
    )
    if result is None:
        return solve(data, False)
    if repeated is not None:
        by_row = dict(zip(repeated, result))
        return '\n'.join(map(by_row.__getitem__, query_rows))
    return '\n'.join(result)


def main():
    root = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    output = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    name = os.listdir(root)[0]
    with open(os.path.join(root, name), 'rb') as source:
        result = solve(source.read())
    with open(os.path.join(output, name[:-3] + '.out'), 'w') as destination:
        destination.write(result)


if __name__ == '__main__':
    main()
