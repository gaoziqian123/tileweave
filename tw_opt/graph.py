"""Timed event graph of a periodic schedule.

Node   : something that occupies one engine once per iteration.  `zero` nodes always take no time (submit, wait).
Edge   : u -> v with d tokens: v of iteration c + d starts after u of iteration c has ended.
Engine : its nodes form a chain in execution order, closed by an edge with 1 token.

criterion(): every directed cycle has tokens >= number of engines it uses with a node that can take time.
             Exactly then the self-timed period equals the load of the busiest engine for every choice of durations.
"""
import heapq
from dataclasses import dataclass, field


@dataclass
class Graph:
    name: str
    nodes: list = field(default_factory=list)       # (label, engine, zero)
    edges: list = field(default_factory=list)       # (u, v, tokens, kind, detail)

    def node(self, label, engine, zero=False):
        self.nodes.append((label, engine, zero))
        return len(self.nodes) - 1

    def edge(self, u, v, d, kind, detail=""):
        self.edges.append((u, v, d, kind, detail))

    def chain(self, order, kind="chain"):
        for a, b in zip(order, order[1:]):
            self.edge(a, b, 0, kind)
        if order:
            self.edge(order[-1], order[0], 1, kind)

    # ---- criterion -------------------------------------------------------------------------------------------
    def adjacency(self):
        best = {}
        for k, (u, v, d, *_) in enumerate(self.edges):
            if (u, v) not in best or d < self.edges[best[u, v]][2]:
                best[u, v] = k
        adj = [[] for _ in self.nodes]
        for (u, v), k in best.items():
            adj[u].append((v, self.edges[k][2], k))
        return adj

    def bits(self, submits_cost=False):
        ids = {e: i for i, e in enumerate(sorted({e for _, e, _ in self.nodes}))}
        return [0 if z and not (submits_cost and l.startswith("submit")) else 1 << ids[e] for l, e, z in self.nodes]

    def violations(self, stop_at_first=False, submits_cost=False):
        """Worst closed walk through each start node: [(deficit, tokens, engines, [edge ids])], deduplicated.
        Shortest paths over (node, set of engines used); exact.  Returns None if a cycle has no token (deadlock)."""
        if any(d < 0 for _, _, d, *_ in self.edges) or self.deadlock():
            return None
        adj, bit = self.adjacency(), self.bits(submits_cost)
        found = {}
        for s in range(len(self.nodes)):
            if not bit[s]:
                continue
            start = (s, bit[s])
            dist, prev, heap = {start: 0}, {}, [(0, s, bit[s])]
            while heap:
                d, u, m = heapq.heappop(heap)
                if dist[u, m] < d:
                    continue
                for v, w, k in adj[u]:
                    e = bin(m).count("1")
                    if v == s and d + w < e:
                        path, state = [k], (u, m)
                        while state != start:
                            state, kk = prev[state]
                            path.append(kk)
                        key = frozenset(path)
                        if key not in found:
                            found[key] = (e - d - w, d + w, e, path[::-1])
                        if stop_at_first:
                            return list(found.values())
                    key = (v, m | bit[v])
                    if d + w < dist.get(key, 1 << 30):
                        dist[key] = d + w
                        prev[key] = ((u, m), k)
                        heapq.heappush(heap, (d + w,) + key)
        return sorted(found.values(), key=lambda x: (-x[0], len(x[3])))

    def criterion(self):
        v = self.violations(stop_at_first=True)
        return v is not None and not v

    def topological(self):
        """Nodes in an order where every 0-token edge goes forward, or None."""
        into = [0] * len(self.nodes)
        out = [[] for _ in self.nodes]
        for u, v, d, *_ in self.edges:
            if d == 0:
                into[v] += 1
                out[u].append(v)
        ready, order = [n for n, k in enumerate(into) if not k], []
        while ready:
            u = ready.pop()
            order.append(u)
            for v in out[u]:
                into[v] -= 1
                if not into[v]:
                    ready.append(v)
        return order if len(order) == len(self.nodes) else None

    def deadlock(self):
        return self.topological() is None

    # ---- periods ---------------------------------------------------------------------------------------------
    def loads(self, t):
        """Work of each engine per iteration; t: per-node durations (numbers or arrays)."""
        total = {}
        for (label, e, zero), x in zip(self.nodes, t):
            if not zero:
                total[e] = total.get(e, 0) + x
        return total

    def cycles(self, limit=2_000_000):
        """All simple cycles as (tuple of nodes, tokens)."""
        adj = self.adjacency()
        n = len(self.nodes)
        # nodes that can come back to s through nodes >= s
        out = []
        for s in range(n):
            back, stack, rev = {s}, [s], [[] for _ in range(n)]
            for u in range(s, n):
                for v, *_ in adj[u]:
                    if v >= s:
                        rev[v].append(u)
            while stack:
                for u in rev[stack.pop()]:
                    if u not in back:
                        back.add(u)
                        stack.append(u)
            path, on = [s], {s}

            def go(u, tok):
                for v, d, _ in adj[u]:
                    if v == s:
                        out.append((tuple(path), tok + d))
                        if len(out) > limit:
                            raise OverflowError("too many cycles")
                    elif v in back and v not in on:
                        path.append(v)
                        on.add(v)
                        go(v, tok + d)
                        path.pop()
                        on.discard(v)
            go(s, 0)
        return out

    def describe(self, violation):
        deficit, tokens, engines, path = violation
        steps = []
        for k in path:
            u, v, d, kind, detail = self.edges[k]
            steps.append(f"{self.nodes[u][0]} -[{kind}{':' + detail if detail else ''},{d}]-> {self.nodes[v][0]}")
        used = sorted({self.nodes[self.edges[k][0]][1] for k in path if not self.nodes[self.edges[k][0]][2]})
        return dict(tokens=tokens, engines=used, deficit=deficit, kinds=sorted({self.edges[k][3] for k in path}), cycle=steps)
