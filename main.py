import gc
import os
from heapq import heappop, heappush


def solve(data):
    numbers = map(int, data.split())
    n, m, count = next(numbers), next(numbers), next(numbers)
    graph = [[] for _ in range(n)]
    for _ in range(m):
        graph[next(numbers)].append((next(numbers), next(numbers)))

    groups = {}
    for index, (s, t) in enumerate(zip(numbers, numbers)):
        groups.setdefault(s, []).append((index, t))

    answers = ['-1'] * count
    infinity = 1 << 60
    for source, requests in groups.items():
        distance = [infinity] * n
        distance[source] = 0
        queue = [(0, source)]
        while queue:
            cost, u = heappop(queue)
            if cost != distance[u]:
                continue
            for v, weight in graph[u]:
                candidate = cost + weight
                if candidate < distance[v]:
                    distance[v] = candidate
                    heappush(queue, (candidate, v))
        for index, target in requests:
            if distance[target] != infinity:
                answers[index] = str(distance[target])
    return '\n'.join(answers).encode()


if __name__ == '__main__':
    gc.disable()
    folder = os.getenv('MAKEFUN_INPUT_DIR', '/input')
    name, = os.listdir(folder)
    with open(os.path.join(folder, name), 'rb') as stream:
        result = solve(stream.read())
    destination = os.getenv('MAKEFUN_OUTPUT_DIR', '/output')
    with open(os.path.join(destination, name[:-3] + '.out'), 'wb') as stream:
        stream.write(result)
