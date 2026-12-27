"""Rational packing and exact single-source fractional broadcast on a finite hypergraph."""
from fractions import Fraction as Q
from heapq import heappop, heappush


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(type(value) in (int, float, str, Q), "expected a rational number")
    return Q(str(value))


def dot(a, b):
    return sum((x*y for x, y in zip(a, b, strict=True)), Q(0))


def pack(capacities, columns):
    """Maximize total nonnegative rate under resource budgets, with exact dual prices.

    Each column is the resource cost of delivering one payload byte. Start at
    the all-slack basis. Bland's rule handles ties and zero-capacity ports.
    """
    n, m = len(columns), len(capacities)
    require(all(len(c) == m and min(c) >= 0 for c in columns), "invalid column")
    require(min(capacities) >= 0, "negative capacity")
    rows = [[number(c[i]) for c in columns] + [Q(i == j) for j in range(m)]
            + [number(cap)] for i, cap in enumerate(capacities)]
    obj = [Q(-1)]*n + [Q(0)]*(m+1)
    basis = list(range(n, n+m))
    while True:
        j = next((j for j in range(n+m) if obj[j] < 0), None)
        if j is None:
            break
        candidates = [(r[-1]/r[j], basis[i], i) for i, r in enumerate(rows) if r[j] > 0]
        require(candidates, "unbounded delivery rate")
        _, _, i = min(candidates)
        pivot = rows[i]
        pivot = [x/pivot[j] for x in pivot]
        for row in [*rows, obj]:
            if row is not rows[i] and row[j]:
                row[:] = [x-row[j]*y for x, y in zip(row, pivot)]
        basis[i] = j
        rows[i] = pivot
    rates = [Q(0)]*n
    for j, row in zip(basis, rows):
        if j < n:
            rates[j] = row[-1]
    return rates, obj[n:n+m]


def graph(model):
    """An operation delivers one copy to every listed receiver, charging all its listed resources."""
    n = model["nodes"]
    require(type(n) is int and n > 1, "need at least two nodes")

    def bit(i):
        require(type(i) is int and 0 <= i < n, "invalid node")
        return 1 << i

    start = bit(model["source"])
    goal = sum({bit(i) for i in model.get("targets", range(n))})
    require(goal & ~start, "need a non-source receiver")
    budgets = model["resources"]
    capacities = [number(v) for v in budgets.values()]
    require(capacities and min(capacities) >= 0, "invalid budget")
    arcs = []
    for op in model["operations"]:
        cost = op["cost"]
        require(cost.keys() <= budgets.keys(), "unknown resource")
        vector = [number(cost.get(p, 0)) for p in budgets]
        require(min(vector) >= 0 and any(vector), "invalid cost")
        heads = sum({bit(i) for i in op["receivers"]})
        require(heads, "empty receiver set")
        arcs.append((bit(op["sender"]), heads, vector))
    return start, goal, capacities, arcs


def cheapest_delivery(start, goal, arcs, prices):
    """Dijkstra on the set of informed nodes. Worst case exponential in node count."""
    weights = [dot(cost, prices) for _, _, cost in arcs]
    best = {start: Q(0)}
    queue = [(Q(0), start)]
    previous = {}
    while queue:
        value, known = heappop(queue)
        if value != best[known]:
            continue
        if known & goal == goal:
            path = []
            while known != start:
                known, j = previous[known]
                path.append(j)
            return value, path[::-1]
        for j, (sender, heads, _) in enumerate(arcs):
            if not known & sender or not heads & ~known:
                continue
            after = known | heads
            candidate = value + weights[j]
            if after not in best or candidate < best[after]:
                best[after] = candidate
                previous[after] = known, j
                heappush(queue, (candidate, after))
    return None, []


def delivery_load(start, goal, arcs, path, width):
    use = [Q(0)]*width
    known = start
    for j in path:
        require(type(j) is int and 0 <= j < len(arcs), "invalid operation")
        sender, heads, vector = arcs[j]
        require(known & sender, "sender does not have the piece")
        known |= heads
        use = [x+y for x, y in zip(use, vector)]
    require(known & goal == goal, "incomplete broadcast")
    return use


def solve_graph(model):
    start, goal, capacities, arcs = graph(model)
    plans, columns = [], []
    while True:
        rates, prices = pack(capacities, columns)
        cost, path = cheapest_delivery(start, goal, arcs, prices)
        if cost is None or cost >= 1:
            break
        plans.append(path)
        columns.append(delivery_load(start, goal, arcs, path, len(capacities)))
    answer = dict(model=model, rate=str(sum(rates)), prices=dict(zip(model['resources'], map(str, prices))),
                  streams=[dict(rate=str(r), steps=p) for p, r in zip(plans, rates) if r])
    verify_graph(answer)
    return answer


def verify_graph(answer):
    """Verify an exact certificate without trusting a cut value or the restricted master."""
    model = answer["model"]
    start, goal, caps, arcs = graph(model)
    prices = [number(answer["prices"][p]) for p in model["resources"]]
    require(min(prices) >= 0, "negative price")
    loads = [Q(0)]*len(caps)
    rate = Q(0)
    for stream in answer["streams"]:
        usage = delivery_load(start, goal, arcs, stream["steps"], len(caps))
        r = number(stream["rate"])
        require(r > 0, "invalid stream rate")
        rate += r
        loads = [x+r*y for x, y in zip(loads, usage)]
    require(all(x <= c for x, c in zip(loads, caps)), "capacity exceeded")
    cost, _ = cheapest_delivery(start, goal, arcs, prices)
    require(cost is None or cost >= 1, "a cheaper complete broadcast exists")
    require(number(answer["rate"]) == rate == dot(caps, prices), "bound mismatch")
    return rate
