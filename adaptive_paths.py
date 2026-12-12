"""Adaptive shortest-path searches for small weights or many queries."""
from heapq import heappop, heappush

INF = 1 << 80


def sparse_search(graph, start, targets, distance, marked, mask):
    push, pop = heappush, heappop
    remaining = len(targets)
    distance[start] = start
    touched = [start]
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
            old = distance[v]
            if new < old:
                if old == INF:
                    touched.append(v)
                distance[v] = new
                push(queue, new)
    return touched


def bounded_search(graph, start, targets, distance, marked, mask, budget):
    push, pop = heappush, heappop
    remaining = len(targets)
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
                return True
        base = key - u
        edges = graph[u]
        budget[0] -= len(edges) + 1
        if budget[0] < 0:
            return False
        for edge in edges:
            v = edge & mask
            new = base + edge
            if new < distance[v]:
                distance[v] = new
                push(queue, new)
    return True


def bucket_search(graph, start, remaining, distance, marked, shift, mask):
    # An edge weighs at most 127 here. Zero-weight relaxations extend the
    # current bucket while its list iterator is still consuming it.
    buckets = [[] for _ in range(128)]
    bucket = buckets[0]
    bucket.append(start)
    distance[start] = start
    pending = 1
    current = 0
    step = 1 << shift
    empty_budget = max(1024, len(graph))
    while pending:
        if not bucket:
            empty_budget -= 1
            if not empty_budget:
                return False
        for u in bucket:
            if current + u != distance[u]:
                continue
            if marked[u]:
                remaining -= 1
                if not remaining:
                    return True
            for edge in graph[u]:
                v = edge & mask
                new = current + edge
                if new < distance[v]:
                    distance[v] = new
                    buckets[(new >> shift) & 127].append(v)
                    pending += 1
        pending -= len(bucket)
        bucket.clear()
        current += step
        bucket = buckets[(current >> shift) & 127]
    return True


def reverse_graph(graph, mask):
    reverse = [[] for _ in graph]
    for u, edges in enumerate(graph):
        for edge in edges:
            v = edge & mask
            reverse[v].append(edge - v + u)
    return reverse


def reverse_groups(graph, groups, mask):
    # Consider reversing only when the number of search roots drops sharply.
    if len(groups) <= 16:
        return graph, groups, False
    flipped = {}
    for s, targets in groups.items():
        for t, positions in targets.items():
            if t not in flipped:
                flipped[t] = {}
                if len(flipped) * 4 > len(groups):
                    return graph, groups, False
            flipped[t][s] = positions
    return reverse_graph(graph, mask), flipped, True


def bidirectional(graph, reverse, s, t, n, mask, shift, budget):
    forward_distance = [INF] * n
    reverse_distance = [INF] * n
    forward_distance[s], reverse_distance[t] = s, t
    forward_queue, reverse_queue = [s], [t]
    best = INF
    remaining = n // 2
    while forward_queue and reverse_queue:
        forward_key, reverse_key = forward_queue[0], reverse_queue[0]
        if (forward_key >> shift) + (reverse_key >> shift) >= best:
            break
        if forward_key <= reverse_key:
            queue, adjacency = forward_queue, graph
            distance, opposite = forward_distance, reverse_distance
        else:
            queue, adjacency = reverse_queue, reverse
            distance, opposite = reverse_distance, forward_distance
        key = heappop(queue)
        u = key & mask
        if key != distance[u]:
            continue
        edges = adjacency[u]
        work = len(edges) + 1
        remaining -= work
        budget[0] -= work
        if remaining < 0 or budget[0] < 0:
            return None
        base = key - u
        for edge in edges:
            v = edge & mask
            new = base + edge
            if new < distance[v]:
                distance[v] = new
                heappush(queue, new)
                if opposite[v] != INF:
                    candidate = (new >> shift) + (opposite[v] >> shift)
                    if candidate < best:
                        best = candidate
    return best


def finish(graph, groups, answers, n, m, shift, mask, small_weights, repeated, allow_reverse,
           heap_search, terminal_search):
    if groups and repeated is not None and n >= 1024 and len(repeated) <= 96:
        pair_budget = [2 * n]
        reverse = reverse_graph(graph, mask)
        for s, targets in list(groups.items()):
            if pair_budget[0] <= 0:
                break
            for t, positions in list(targets.items()):
                best = bidirectional(graph, reverse, s, t, n, mask, shift, pair_budget)
                if best is None:
                    break
                if best != INF:
                    value = str(best)
                    for index in positions:
                        answers[index] = value
                del targets[t]
            if not targets:
                del groups[s]

    if allow_reverse:
        graph, groups, reversed_search = reverse_groups(graph, groups, mask)
    else:
        reversed_search = False
    budget = [min(160000, 2 * (n + m))] if reversed_search else None
    reused = len(groups) > 16
    distance = [INF] * n
    marked = bytearray(n)
    for start, targets in groups.items():
        if not reused:
            distance = [INF] * n
        full_search = (not reused and not reversed_search and not small_weights
                       and len(targets) * 8 >= n)
        if not full_search:
            for t in targets:
                marked[t] = 1
        if reversed_search:
            distance = [INF] * n if reused else distance
            if not bounded_search(graph, start, targets, distance, marked, mask, budget):
                return None
        elif reused:
            touched = sparse_search(graph, start, targets, distance, marked, mask)
        elif small_weights and len(targets) >= 16:
            if not bucket_search(graph, start, len(targets), distance, marked, shift, mask):
                distance = [INF] * n
                heap_search(graph, start, len(targets), distance, marked, mask)
        elif full_search:
            terminal_search(graph, start, distance, mask)
        else:
            heap_search(graph, start, len(targets), distance, marked, mask)
        for t, positions in targets.items():
            if not full_search:
                marked[t] = 0
            key = distance[t]
            if key != INF:
                value = str(key >> shift)
                for index in positions:
                    answers[index] = value
        if reused and not reversed_search:
            for u in touched:
                distance[u] = INF
    return answers
