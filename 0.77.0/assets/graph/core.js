// Copyright 2026 Marvin van Aalst, Anna Matuszyńska
//
// Query core of the MxlPy dependency graph viewer. Pure functions, no DOM.
// Mirrors scripts/mxlgraph/queries.py; tests/test_graph_tool.py runs both against
// tests/assets/graph/queries.json. Loaded as a classic script (works from file://)
// and exposes `globalThis.MxlGraphCore`.
(function () {
  "use strict";

  const EDGE_TYPES = [
    "contains", "imports", "calls", "uses_type", "inherits", "implements", "provides",
    "requires_capability", "tested_by", "documented_in", "part_of", "blocks",
  ];
  const DEP_EDGES = ["calls", "uses_type", "inherits", "implements", "requires_capability", "imports"];
  const IMPACT_EDGES = DEP_EDGES.filter((e) => e !== "imports");
  const CALLABLE = new Set(["function", "method", "class"]);

  const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);

  /** Decode the compact edge encoding of the docs snapshot (see model.py). */
  function decode(graph) {
    if (!graph.edge_types) return graph;
    for (const n of graph.nodes) {
      if (!n.name) n.name = n.kind === "test" ? n.id.slice(5) : n.id.replace(/^mxlpy\./, "");
      if (n.kind === "test" && !n.file) n.file = n.id.slice(5).split("::")[0];
    }
    const ids = graph.nodes.map((n) => n.id);
    const edges = graph.edges.map((r) => {
      const e = { source: ids[r[0]], target: ids[r[1]], type: graph.edge_types[r[2]] };
      if (r[3]) e.role = r[3];
      if (r[4] === "p") e.status = "planned";
      return e;
    });
    return { meta: graph.meta, nodes: graph.nodes, edges };
  }

  function buildIndex(graph) {
    graph = decode(graph);
    const nodes = new Map();
    for (const n of graph.nodes) nodes.set(n.id, n);
    const out = new Map();
    const inc = new Map();
    for (const e of graph.edges) {
      if (!out.has(e.source)) out.set(e.source, []);
      if (!inc.has(e.target)) inc.set(e.target, []);
      out.get(e.source).push(e);
      inc.get(e.target).push(e);
    }
    return { graph, nodes, out, inc };
  }

  function parseEdges(spec, dflt = DEP_EDGES) {
    if (!spec) return new Set(dflt);
    if (spec === "all") return new Set(EDGE_TYPES);
    const types = spec.split(",").map((s) => s.trim()).filter(Boolean);
    const unknown = types.filter((t) => !EDGE_TYPES.includes(t));
    if (unknown.length) throw new Error(`unknown edge types: ${unknown.sort().join(", ")}`);
    return new Set(types);
  }

  function* stepOut(idx, n, edges) {
    for (const e of idx.out.get(n) || []) if (edges.has(e.type)) yield [e.target, e];
    if (edges.has("requires_capability") && idx.nodes.get(n).kind === "capability") {
      for (const e of idx.inc.get(n) || []) if (e.type === "provides") yield [e.source, e];
    }
  }

  function* stepIn(idx, n, edges) {
    for (const e of idx.inc.get(n) || []) if (edges.has(e.type)) yield [e.source, e];
    if (edges.has("requires_capability")) {
      for (const e of idx.out.get(n) || []) if (e.type === "provides") yield [e.target, e];
    }
  }

  function resolve(idx, query) {
    let q = query.trim();
    if (/^#\d+$/.test(q)) q = `issue:${q.slice(1)}`;
    if (/^\d+$/.test(q) && idx.nodes.has(`issue:${q}`)) return [`issue:${q}`];
    for (const c of [q, `mxlpy.${q}`, `cap:${q}`]) if (idx.nodes.has(c)) return [c];
    const all = [...idx.nodes.values()];
    const exact = all
      .filter((n) => n.name === q || (n.aliases || []).includes(q) || (n.aliases || []).includes(`mxlpy.${q}`))
      .map((n) => n.id)
      .sort(cmp);
    if (exact.length) return exact;
    const suffix = `.${q}`;
    return all
      .filter((n) => n.id.endsWith(suffix) || (n.name || "").endsWith(suffix) || (n.aliases || []).some((a) => a.endsWith(suffix)))
      .map((n) => n.id)
      .sort(cmp);
  }

  function statusOk(idx, n, status) {
    if (status === "all") return true;
    const node = idx.nodes.get(n);
    if (node.kind === "capability" || node.kind === "issue") return true;
    return (node.status || "code") === status;
  }

  function bfs(idx, start, edges, depth, reverse) {
    const dist = new Map([[start, 0]]);
    const used = [];
    const todo = [start];
    const step = reverse ? stepIn : stepOut;
    for (let i = 0; i < todo.length; i++) {
      const n = todo[i];
      if (depth !== null && dist.get(n) >= depth) continue;
      for (const [m, e] of step(idx, n, edges)) {
        if (!idx.nodes.has(m)) continue;
        used.push(e);
        if (!dist.has(m)) {
          dist.set(m, dist.get(n) + 1);
          todo.push(m);
        }
      }
    }
    return [dist, used];
  }

  function result(idx, start, dist, used, status) {
    const keep = new Set([...dist.keys()].filter((n) => n !== start && statusOk(idx, n, status)));
    const nodes = [...keep].sort((a, b) => dist.get(a) - dist.get(b) || cmp(a, b));
    const allowed = new Set([...keep, start]);
    const seen = new Map();
    for (const e of used) {
      if (!allowed.has(e.source) || !allowed.has(e.target)) continue;
      const key = [e.source, e.target, e.type, e.role || ""];
      seen.set(key.join("\u0000"), key);
    }
    const edges = [...seen.values()]
      .sort((a, b) => cmp(a[0], b[0]) || cmp(a[1], b[1]) || cmp(a[2], b[2]) || cmp(a[3], b[3]))
      .map(([source, target, type, role]) => (role ? { source, target, type, role } : { source, target, type }));
    return { root: start, nodes: nodes.map((id) => ({ id, depth: dist.get(id) })), edges };
  }

  function deps(idx, node, edges = new Set(DEP_EDGES), depth = 1, status = "all") {
    const [dist, used] = bfs(idx, node, edges, depth, false);
    return result(idx, node, dist, used, status);
  }

  function rdeps(idx, node, edges = new Set(DEP_EDGES), depth = 1, status = "all") {
    const [dist, used] = bfs(idx, node, edges, depth, true);
    return result(idx, node, dist, used, status);
  }

  function impact(idx, node, status = "all") {
    const [dist, used] = bfs(idx, node, new Set(IMPACT_EDGES), null, true);
    const res = result(idx, node, dist, used, status);
    const tests = new Set();
    const notebooks = new Set();
    for (const n of dist.keys()) {
      for (const e of idx.out.get(n) || []) {
        if (e.type === "tested_by") tests.add(e.target);
        else if (e.type === "documented_in") notebooks.add(e.target);
      }
    }
    res.tests = [...tests].sort(cmp);
    res.notebooks = [...notebooks].sort(cmp);
    return res;
  }

  function path(idx, a, b, edges = new Set(DEP_EDGES)) {
    const prev = new Map([[a, null]]);
    const todo = [a];
    for (let i = 0; i < todo.length; i++) {
      const n = todo[i];
      if (n === b) break;
      for (const [m, e] of stepOut(idx, n, edges)) {
        if (!prev.has(m) && idx.nodes.has(m)) {
          prev.set(m, [n, e]);
          todo.push(m);
        }
      }
    }
    if (!prev.has(b)) return { root: a, nodes: [], edges: [] };
    const chain = [b];
    const used = [];
    let cur = b;
    let p;
    while ((p = prev.get(cur)) !== null) {
      cur = p[0];
      used.push(p[1]);
      chain.push(cur);
    }
    chain.reverse();
    used.reverse();
    return {
      root: a,
      nodes: chain.map((id, i) => ({ id, depth: i })).filter((r) => r.id !== a),
      edges: used.map((e) => (e.role ? { source: e.source, target: e.target, type: e.type, role: e.role } : { source: e.source, target: e.target, type: e.type })),
    };
  }

  function missing(idx, target) {
    const start = idx.nodes.get(target).kind === "issue"
      ? (idx.inc.get(target) || []).filter((e) => e.type === "part_of").map((e) => e.source)
      : [target];
    const seen = new Set(start);
    const todo = [...start];
    const caps = new Map();
    const edges = new Set(DEP_EDGES.filter((e) => e !== "requires_capability"));
    while (todo.length) {
      const n = todo.pop();
      for (const e of idx.out.get(n) || []) {
        const t = idx.nodes.get(e.target);
        if (e.type === "requires_capability" && t.status !== "implemented") {
          if (!caps.has(e.target)) caps.set(e.target, new Set());
          caps.get(e.target).add(n);
        } else if (edges.has(e.type) && !seen.has(e.target) && t.status === "planned") {
          seen.add(e.target);
          todo.push(e.target);
        }
      }
    }
    const rows = [...caps.keys()].sort(cmp).map((c) => {
      const providers = (idx.inc.get(c) || []).filter((e) => e.type === "provides").map((e) => e.source).sort(cmp);
      const issues = [...new Set(providers.map((p) => idx.nodes.get(p).issue).filter((i) => i != null))].sort((x, y) => x - y);
      return {
        capability: c,
        status: idx.nodes.get(c).status,
        providers,
        issues,
        required_by: [...caps.get(c)].sort(cmp),
      };
    });
    return { root: target, missing: rows };
  }

  function untested(idx, prefix = "", includePrivate = false) {
    const out = [];
    for (const n of idx.nodes.values()) {
      if ((n.status || "code") !== "code" || !CALLABLE.has(n.kind)) continue;
      if (n.private && !includePrivate) continue;
      const last = n.id.split(".").pop();
      if (last.startsWith("__") || (last.startsWith("_") && !includePrivate)) continue;
      if (prefix && !(n.id.startsWith(prefix) || (n.name || "").startsWith(prefix))) continue;
      if (!(idx.out.get(n.id) || []).some((e) => e.type === "tested_by")) out.push(n.id);
    }
    return out.sort(cmp);
  }

  /**
   * Layers of a dependency graph given as [dependent, dependency] pairs: strongly connected
   * components (import cycles), longest-path ranks (0 = depends on nothing in `ids`, members of a
   * cycle share a rank) and the transitive reduction (pairs not implied by a longer path; pairs
   * inside a cycle are kept).
   */
  function layers(ids, pairs) {
    const succ = new Map([...ids].sort(cmp).map((id) => [id, new Set()]));
    for (const [a, b] of pairs) if (a !== b && succ.has(a) && succ.has(b)) succ.get(a).add(b);
    // Tarjan; emits each component after all components it depends on
    const comp = new Map();
    const index = new Map();
    const low = new Map();
    const stack = [];
    const onStack = new Set();
    const comps = [];
    const visit = (v) => {
      index.set(v, index.size);
      low.set(v, index.get(v));
      stack.push(v);
      onStack.add(v);
      for (const w of succ.get(v)) {
        if (!index.has(w)) {
          visit(w);
          low.set(v, Math.min(low.get(v), low.get(w)));
        } else if (onStack.has(w)) low.set(v, Math.min(low.get(v), index.get(w)));
      }
      if (low.get(v) !== index.get(v)) return;
      const members = [];
      let w;
      do {
        w = stack.pop();
        onStack.delete(w);
        comp.set(w, comps.length);
        members.push(w);
      } while (w !== v);
      comps.push(members.sort(cmp));
    };
    for (const id of succ.keys()) if (!index.has(id)) visit(id);
    const csucc = comps.map(() => new Set());
    for (const [a, bs] of succ) for (const b of bs) if (comp.get(a) !== comp.get(b)) csucc[comp.get(a)].add(comp.get(b));
    const crank = [];
    const reach = [];
    comps.forEach((_, c) => {
      crank[c] = Math.max(-1, ...[...csucc[c]].map((d) => crank[d])) + 1;
      reach[c] = new Set(csucc[c]);
      for (const d of csucc[c]) for (const x of reach[d]) reach[c].add(x);
    });
    const implied = (c, d) => [...csucc[c]].some((w) => w !== d && reach[w].has(d));
    const reduced = [];
    for (const [a, bs] of succ) {
      for (const b of [...bs].sort(cmp)) {
        const c = comp.get(a);
        const d = comp.get(b);
        if (c === d || !implied(c, d)) reduced.push([a, b]);
      }
    }
    const rank = {};
    for (const id of succ.keys()) rank[id] = crank[comp.get(id)];
    return { rank, cycles: comps.filter((m) => m.length > 1).sort((x, y) => cmp(x[0], y[0])), reduced };
  }

  /** Parse `deps fit.Noise --depth 2 --edge calls` into a query object. */
  function parseQuery(text) {
    const tokens = text.trim().split(/\s+/).filter(Boolean);
    const q = { name: null, args: [], edge: null, depth: "1", status: "all", private: false };
    for (let i = 0; i < tokens.length; i++) {
      const t = tokens[i];
      if (t === "--edge") q.edge = tokens[++i];
      else if (t === "--depth") q.depth = tokens[++i];
      else if (t === "--status") q.status = tokens[++i];
      else if (t === "--private") q.private = true;
      else if (q.name === null) q.name = t;
      else q.args.push(t);
    }
    return q;
  }

  globalThis.MxlGraphCore = {
    EDGE_TYPES, DEP_EDGES, IMPACT_EDGES, decode, buildIndex, parseEdges, resolve,
    deps, rdeps, impact, path, missing, untested, parseQuery, layers,
  };
})();
