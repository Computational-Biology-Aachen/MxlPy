// Copyright 2026 Marvin van Aalst, Anna Matuszyńska
//
// Interactive viewer of the MxlPy dependency graph (docs page `dev/graph.md` and
// `scripts/graph.py serve`). Looks for `<div id="mxlgraph" data-graph="...">`,
// loads Cytoscape + ELK on demand (unless already inlined) and renders query
// results as subgraphs. Queries run in core.js (same semantics as the CLI).
(function () {
  "use strict";

  const LIBS = [
    {
      global: "cytoscape",
      src: "https://cdn.jsdelivr.net/npm/cytoscape@3.30.4/dist/cytoscape.min.js",
      integrity: "sha384-H3uzGzTfGHUAumB8+s4GEdfFwzAceN9wCCndN8AXubWKFIPuBSWKKtWDx7RhSf/z",
    },
    {
      global: "ELK",
      src: "https://cdn.jsdelivr.net/npm/elkjs@0.9.3/lib/elk.bundled.js",
      integrity: "sha384-KO35c6PFq7tFxAEx6FtATwL9vOBOmCzQYr7GM0iTr3oO22s7Jc9OkclOH4AV7jwK",
    },
    {
      global: "cytoscapeElk",
      src: "https://cdn.jsdelivr.net/npm/cytoscape-elk@2.2.0/dist/cytoscape-elk.js",
      integrity: "sha384-2kn1Dn9ABocPd1Sy3vo1Df4fl4mW7zyR9V15SruidezT1rmZL5i8b/BAFMBNddKT",
    },
  ];
  const MAX_RENDER = 400;
  const COMMANDS = ["node", "deps", "rdeps", "impact", "path", "missing", "untested", "overview", "dsm", "capabilities", "issues", "lint"];
  const CYCLE_COLOR = "#d64545";

  const EDGE_COLORS = {
    calls: "#5b8def", uses_type: "#9b6bd6", imports: "#8a8f98", inherits: "#d9822b",
    implements: "#d9822b", provides: "#2fa36b", requires_capability: "#d64545",
    tested_by: "#7a9e3b", documented_in: "#3aa7b8", contains: "#b0b4ba", part_of: "#b0b4ba",
    blocks: "#d64545", aggregate: "#8a8f98",
  };
  const KIND_SHAPES = {
    module: "round-rectangle", class: "rectangle", function: "ellipse", method: "ellipse",
    type_alias: "tag", capability: "diamond", issue: "hexagon", test: "triangle",
    notebook: "barrel", group: "round-rectangle",
  };
  const KIND_COLORS = {
    module: "#6b7a8f", class: "#4e79a7", function: "#59a14f", method: "#8cd17d",
    type_alias: "#b07aa1", test: "#9c755f", notebook: "#76b7b2", group: "#6b7a8f",
  };
  const CAP_COLORS = { implemented: "#2fa36b", planned: "#e0a526", none: "#d64545" };

  function loadScript(lib) {
    return new Promise((resolve, reject) => {
      if (globalThis[lib.global]) return resolve();
      const s = document.createElement("script");
      s.src = lib.src;
      s.integrity = lib.integrity;
      s.crossOrigin = "anonymous";
      s.referrerPolicy = "no-referrer";
      s.onload = () => resolve();
      s.onerror = () => reject(new Error(`failed to load ${lib.src}`));
      document.head.append(s);
    });
  }

  async function loadLibs(base) {
    if (!globalThis.MxlGraphCore) await loadScript({ global: "MxlGraphCore", src: `${base}core.js`, integrity: "" });
    for (const lib of LIBS) await loadScript(lib);
    if (!globalThis.__mxlElk) {
      // cytoscape-elk registers itself when cytoscape is global; registering again is harmless
      try {
        globalThis.cytoscape.use(globalThis.cytoscapeElk);
      } catch (_) { /* already registered */ }
      globalThis.__mxlElk = true;
    }
  }

  function el(tag, attrs = {}, ...children) {
    const e = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") e.className = v;
      else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
      else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? "" : v);
    }
    for (const c of children.flat()) if (c !== null && c !== undefined) e.append(c);
    return e;
  }

  function cssVar(name, fallback) {
    const v = getComputedStyle(document.body).getPropertyValue(name).trim();
    return v || fallback;
  }

  class Viewer {
    constructor(root, graph) {
      this.root = root;
      this.core = globalThis.MxlGraphCore;
      this.idx = this.core.buildIndex(graph);
      this.graph = this.idx.graph;
      this.repo = root.dataset.repo || "";
      this.history = [];
      this.buildUi();
      this.cy = globalThis.cytoscape({ container: this.canvas, wheelSensitivity: 0.3, minZoom: 0.05, maxZoom: 2 });
      this.cy.on("tap", "node", (ev) => this.select(ev.target.id()));
      this.cy.on("dbltap", "node", (ev) => (this.view && this.view.overview ? this.drill(ev.target.id()) : this.expand(ev.target.id())));
      this.cy.on("tap", (ev) => {
        if (ev.target === this.cy) this.unfocus();
      });
      // The container gets its final size after the page layout settles
      new ResizeObserver(() => {
        this.cy.resize();
        this.cy.fit(undefined, 20);
      }).observe(this.canvas);
      new MutationObserver(() => this.restyle()).observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
      matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.restyle());
      const fromHash = () => decodeURIComponent((location.hash.match(/q=([^&]*)/) || [])[1] || "");
      addEventListener("hashchange", () => {
        if (fromHash() && fromHash() !== this.current) this.run(fromHash());
      });
      this.run(fromHash() || "overview");
    }

    // ---------------------------------------------------------------- UI ----
    buildUi() {
      const names = el("datalist", { id: "mxlgraph-names" });
      for (const n of this.graph.nodes) {
        if (n.kind === "test" || n.private) continue;
        names.append(el("option", { value: n.kind === "capability" ? n.id : n.name || n.id }));
      }
      this.input = el("input", {
        type: "search", name: "q", list: "mxlgraph-names", autocomplete: "off", spellcheck: "false",
        "aria-label": "Graph query", placeholder: "deps fit.Noise --depth 2 · rdeps cap:fim · impact identify.fisher_information · missing #266",
      });
      const form = el("form", { class: "mxlgraph-query", role: "search", onsubmit: (ev) => { ev.preventDefault(); this.run(this.input.value); } },
        this.input, el("button", { type: "submit", class: "md-button md-button--primary" }, "Run"));
      const presets = el("div", { class: "mxlgraph-presets" },
        ...["overview", "dsm", "capabilities", "issues", "lint"].map((p) =>
          el("button", { type: "button", class: "md-button", onclick: () => this.run(p) }, p)));
      this.statusBoxes = {};
      const status = el("fieldset", { class: "mxlgraph-filter" }, el("legend", {}, "Show"),
        ...[["code", "code"], ["planned", "planned"], ["private", "private"], ["tests", "tests / notebooks"], ["collapse", "collapse to modules"], ["alledges", "all package edges"]].map(([k, label]) => {
          const box = el("input", { type: "checkbox", checked: k === "code" || k === "planned", onchange: () => this.rerender() });
          this.statusBoxes[k] = box;
          return el("label", {}, box, ` ${label}`);
        }));
      this.edgeBoxes = {};
      const edges = el("fieldset", { class: "mxlgraph-filter" }, el("legend", {}, "Edges"),
        ...this.core.EDGE_TYPES.map((t) => {
          const box = el("input", { type: "checkbox", checked: t !== "contains" && t !== "tested_by" && t !== "documented_in", onchange: () => this.rerender() });
          this.edgeBoxes[t] = box;
          return el("label", { style: `--edge:${EDGE_COLORS[t]}` }, box, el("span", { class: "mxlgraph-swatch" }), ` ${t}`);
        }));
      this.canvas = el("div", { class: "mxlgraph-canvas", role: "img", "aria-label": "Dependency graph; the list in the side panel has the same nodes" });
      this.matrix = el("div", { class: "mxlgraph-matrix", hidden: true });
      this.message = el("p", { class: "mxlgraph-message", "aria-live": "polite" });
      this.details = el("section", { class: "mxlgraph-details", "aria-label": "Selected node" });
      this.list = el("section", { class: "mxlgraph-list", "aria-label": "Result" });
      this.root.replaceChildren(
        el("div", { class: "mxlgraph-toolbar" }, form, presets),
        el("details", { class: "mxlgraph-filters" }, el("summary", {}, "Filters"), status, edges),
        this.message,
        el("div", { class: "mxlgraph-main" }, el("div", { class: "mxlgraph-stage" }, this.canvas, this.matrix), el("aside", { class: "mxlgraph-side" }, this.details, this.list)),
        names,
      );
    }

    say(text) {
      this.message.textContent = text;
    }

    // ----------------------------------------------------------- queries ----
    one(q) {
      const hits = this.core.resolve(this.idx, q);
      if (hits.length === 1) return hits[0];
      if (!hits.length) throw new Error(`no node matches “${q}”`);
      throw new Error(`“${q}” is ambiguous: ${hits.slice(0, 8).join(", ")}${hits.length > 8 ? ", …" : ""}`);
    }

    run(text) {
      text = (text || "").trim() || "overview";
      this.input.value = text;
      if (text !== this.current) history.pushState(null, "", `#q=${encodeURIComponent(text)}`);
      this.current = text;
      const q = this.core.parseQuery(text);
      if (!COMMANDS.includes(q.name)) {
        q.args = [q.name, ...q.args];
        q.name = "node";
      }
      try {
        this.view = this.compute(q);
      } catch (err) {
        this.say(err.message);
        return;
      }
      this.rerender();
      if (this.view.select) this.select(this.view.select);
    }

    compute(q) {
      const c = this.core;
      const edges = q.edge ? c.parseEdges(q.edge) : null;
      const depth = q.depth === "all" ? null : Number(q.depth);
      switch (q.name) {
        case "overview": return this.overview(q.args[0]);
        case "dsm": return this.dsm(q.args[0]);
        case "capabilities": return this.capabilityMap();
        case "issues": return this.issueMap();
        case "lint": return this.lintView();
        case "node": {
          const id = this.one(q.args.join(" "));
          const a = c.deps(this.idx, id, edges || undefined, 1);
          const b = c.rdeps(this.idx, id, edges || undefined, 1);
          return this.fromResult([a, b], id, `${this.label(id)}: direct dependencies and dependents`);
        }
        case "deps":
        case "rdeps": {
          const id = this.one(q.args.join(" "));
          const r = c[q.name](this.idx, id, edges || undefined, depth, q.status);
          return this.fromResult([r], id, `${q.name} of ${this.label(id)}: ${r.nodes.length} nodes`);
        }
        case "impact": {
          const id = this.one(q.args.join(" "));
          const r = c.impact(this.idx, id, q.status);
          const v = this.fromResult([r], id, `impact of ${this.label(id)}: ${r.nodes.length} dependents, ${r.tests.length} tests, ${r.notebooks.length} notebooks`);
          v.extra = { tests: r.tests, notebooks: r.notebooks };
          return v;
        }
        case "path": {
          const a = this.one(q.args[0]);
          const b = this.one(q.args[1]);
          const r = c.path(this.idx, a, b, edges || undefined);
          return this.fromResult([r], a, r.nodes.length ? `path ${this.label(a)} → ${this.label(b)}` : "no path");
        }
        case "missing": {
          const id = this.one(q.args.join(" "));
          const r = c.missing(this.idx, id);
          const ids = new Set([id]);
          for (const row of r.missing) {
            ids.add(row.capability);
            row.providers.forEach((p) => ids.add(p));
            row.required_by.forEach((p) => ids.add(p));
          }
          return { ids, root: id, title: `${r.missing.length} capabilities without a code provider needed by ${this.label(id)}`, missing: r.missing };
        }
        case "untested": {
          const ids = c.untested(this.idx, q.args[0] || "", q.private);
          return { ids: new Set(ids), title: `${ids.length} untested public symbols`, listOnly: true };
        }
        default: throw new Error(`unknown query ${q.name}`);
      }
    }

    fromResult(results, root, title) {
      const ids = new Set([root]);
      const edges = [];
      for (const r of results) {
        r.nodes.forEach((n) => ids.add(n.id));
        edges.push(...r.edges);
      }
      return { ids, edges, root, title, select: root };
    }

    level(focus) {
      // Packages (mxlpy.X); a focus package is split into its modules
      return (id) => {
        const n = this.idx.nodes.get(id);
        const mod = n.kind === "module" ? id : this.moduleOf(id);
        if (!mod || !mod.startsWith("mxlpy")) return null;
        const parts = mod.split(".");
        if (focus && (mod === focus || mod.startsWith(`${focus}.`))) return parts.slice(0, focus.split(".").length + 1).join(".");
        return parts.slice(0, 2).join(".");
      };
    }

    overview(focus) {
      const what = focus ? `modules of ${focus}` : "packages of mxlpy";
      const hint = "basic (left) → high-level (right) by runtime imports; only edges not implied by a longer path (see “all package edges”); click to focus, double-click to drill down; red = import cycle";
      return { group: this.level(focus), title: `${what}: ${hint}`, overview: true, focus };
    }

    dsm(focus) {
      const what = focus ? `modules of ${focus}` : "packages of mxlpy";
      const hint = "row depends on column, sorted basic → high-level; cells above the diagonal (red) go against the layering; click a cell for its edges";
      return { group: this.level(focus), title: `dependency matrix of the ${what}: ${hint}`, dsm: true, focus };
    }

    hasChildren(id) {
      return this.graph.nodes.some((m) => m.kind === "module" && m.id.startsWith(`${id}.`));
    }

    drill(id) {
      if (this.hasChildren(id) && id !== this.view.focus) this.run(`${this.view.dsm ? "dsm" : "overview"} ${id}`);
    }

    capabilityMap() {
      const ids = new Set();
      const edges = [];
      for (const n of this.graph.nodes) if (n.kind === "capability") ids.add(n.id);
      for (const e of this.graph.edges) {
        if ((e.type === "provides" || e.type === "requires_capability") && ids.has(e.target)) {
          ids.add(e.source);
          edges.push(e);
        }
      }
      return { ids, edges, title: "capabilities: providers → capability → requirers (green implemented, amber planned only, red none)", keepAllEdges: true };
    }

    issueMap() {
      const ids = new Set(this.graph.nodes.filter((n) => n.kind === "issue").map((n) => n.id));
      const edges = this.graph.edges.filter((e) => e.type === "blocks");
      return { ids, edges, title: "issues: solid = derived from the planned APIs, dashed = declared in the stubs", keepAllEdges: true };
    }

    lintView() {
      const findings = (this.graph.meta && this.graph.meta.lint) || [];
      return { ids: new Set(), title: `${findings.length} convention findings (lint baseline absorbs today's state; CLI shows new ones)`, lint: findings, listOnly: true };
    }

    moduleOf(id) {
      let cur = id;
      for (let i = 0; i < 6; i++) {
        const parent = (this.idx.inc.get(cur) || []).find((e) => e.type === "contains");
        if (!parent) return null;
        cur = parent.source;
        if (this.idx.nodes.get(cur).kind === "module") return cur;
      }
      return null;
    }

    label(id) {
      const n = this.idx.nodes.get(id);
      return n ? n.name || n.id : id;
    }

    visible(id) {
      const n = this.idx.nodes.get(id);
      const s = this.statusBoxes;
      if (!n) return false;
      if ((n.kind === "test" || n.kind === "notebook") && !s.tests.checked) return false;
      if (n.private && !s.private.checked && id !== this.view.root) return false;
      if (n.kind === "capability" || n.kind === "issue") return true;
      if (n.status === "planned") return s.planned.checked || id === this.view.root;
      return s.code.checked || id === this.view.root;
    }

    // ---------------------------------------------------------- render ----
    rerender() {
      const v = this.view;
      if (!v) return;
      const showEdge = (t) => this.edgeBoxes[t].checked || v.keepAllEdges;
      if (v.overview || v.dsm) v.pg = this.packageGraph(v.group, showEdge);
      this.canvas.hidden = Boolean(v.dsm);
      this.matrix.hidden = !v.dsm;
      if (v.dsm) {
        this.renderList(v);
        this.say(v.title);
        this.renderMatrix(v.pg);
        return;
      }
      let elements;
      if (v.overview) elements = this.overviewElements(v.pg);
      else {
        const ids = [...v.ids].filter((id) => this.visible(id));
        const collapse = this.statusBoxes.collapse.checked && !v.listOnly;
        elements = collapse ? this.groupElements((id) => (v.ids.has(id) ? this.moduleOf(id) || id : null), showEdge, new Set(ids)) : this.plainElements(ids, v.edges || [], showEdge);
      }
      this.renderList(v);
      if (v.listOnly) {
        this.cy.elements().remove();
        this.say(v.title);
        return;
      }
      const nodeCount = elements.filter((e) => !e.data.source).length;
      if (nodeCount > MAX_RENDER) {
        this.cy.elements().remove();
        this.say(`${v.title} — ${nodeCount} nodes are too many to draw; narrow the query (--depth, --edge, filters) or use the list.`);
        return;
      }
      this.say(v.title);
      this.cy.elements().remove();
      this.cy.add(elements);
      this.restyle();
      // Overview: lay out on the reduced acyclic edges only, so ELK's layers are the import ranks
      const laidOut = v.overview ? this.cy.elements().filter((e) => e.isNode() || e.data("layout")) : this.cy.elements();
      laidOut.layout({
        name: "elk", nodeDimensionsIncludeLabels: true, animate: false,
        elk: v.overview
          ? {
            algorithm: "layered", "elk.direction": "LEFT", "elk.separateConnectedComponents": false,
            "elk.layered.layering.strategy": "LONGEST_PATH", "elk.layered.nodePlacement.strategy": "NETWORK_SIMPLEX",
            "elk.layered.spacing.nodeNodeBetweenLayers": 70, "elk.spacing.nodeNode": 16,
          }
          : { algorithm: "layered", "elk.direction": "RIGHT", "elk.layered.spacing.nodeNodeBetweenLayers": 60, "elk.spacing.nodeNode": 18, "elk.edgeRouting": "SPLINES" },
        stop: () => {
          this.cy.resize();
          this.cy.fit(undefined, 20);
        },
      }).run();
    }

    nodeData(id) {
      const n = this.idx.nodes.get(id);
      return {
        id, label: n.name || n.id, kind: n.kind, status: n.status || "code",
        root: this.view && id === this.view.root ? 1 : 0,
      };
    }

    plainElements(ids, edges, showEdge) {
      const keep = new Set(ids);
      const out = ids.map((id) => ({ group: "nodes", data: this.nodeData(id) }));
      const seen = new Set();
      // Result edges + any other edges between shown nodes of an enabled type
      const all = [...edges];
      for (const id of keep) for (const e of this.idx.out.get(id) || []) if (keep.has(e.target)) all.push(e);
      for (const e of all) {
        if (!keep.has(e.source) || !keep.has(e.target) || !showEdge(e.type)) continue;
        const key = `${e.source}|${e.target}|${e.type}`;
        if (seen.has(key)) continue;
        seen.add(key);
        out.push({ group: "edges", data: { id: key, source: e.source, target: e.target, type: e.type, role: e.role || "", status: e.status || "code" } });
      }
      return out;
    }

    groupElements(groupOf, showEdge, only) {
      const groups = new Map();
      const gid = new Map();
      for (const n of this.graph.nodes) {
        if (!only.has(n.id)) continue;
        const g = groupOf(n.id);
        if (!g) continue;
        gid.set(n.id, g);
        if (!groups.has(g)) groups.set(g, { count: 0, planned: 0 });
        const s = groups.get(g);
        s.count++;
        if (n.status === "planned") s.planned++;
      }
      const out = [];
      for (const [g, s] of groups) {
        const n = this.idx.nodes.get(g);
        out.push({ group: "nodes", data: { id: g, label: `${n ? n.name || g : g} (${s.count})`, kind: n ? n.kind : "group", status: s.planned === s.count ? "planned" : "code", root: 0 } });
      }
      const weights = new Map();
      for (const e of this.graph.edges) {
        if (!showEdge(e.type) || e.type === "contains") continue;
        const a = gid.get(e.source);
        const b = gid.get(e.target);
        if (!a || !b || a === b) continue;
        const key = `${a}|${b}|${e.type}`;
        const w = weights.get(key) || { a, b, type: e.type, n: 0, planned: true };
        w.n++;
        if ((e.status || "code") !== "planned") w.planned = false;
        weights.set(key, w);
      }
      for (const [key, w] of weights) {
        out.push({ group: "edges", data: { id: key, source: w.a, target: w.b, type: w.type, weight: w.n, label: w.n > 1 ? String(w.n) : "", status: w.planned ? "planned" : "code" } });
      }
      return out;
    }

    /**
     * Groups (packages or modules) with their aggregated dependencies and layers. Layers come from
     * runtime imports only: merging all edge types makes most packages one big cycle. Planned-only
     * groups have no imports, so they are ranked by what they use.
     */
    packageGraph(groupOf, showEdge) {
      const groups = new Map();
      const gid = new Map();
      for (const n of this.graph.nodes) {
        if (n.kind === "test" || n.kind === "notebook" || n.kind === "capability" || n.kind === "issue") continue;
        // Private members count: a package's imports mostly live in its private modules
        if (!this.statusBoxes[n.status === "planned" ? "planned" : "code"].checked) continue;
        const g = groupOf(n.id);
        if (!g) continue;
        gid.set(n.id, g);
        if (!groups.has(g)) groups.set(g, { count: 0, planned: 0 });
        const s = groups.get(g);
        s.count++;
        if (n.status === "planned") s.planned++;
      }
      const plannedOnly = (g) => groups.get(g).planned === groups.get(g).count;
      const depEdges = new Set(this.core.DEP_EDGES);
      const deps = new Map();
      const layering = new Set();
      for (const e of this.graph.edges) {
        if (e.type === "contains") continue;
        const a = gid.get(e.source);
        const b = gid.get(e.target);
        if (!a || !b || a === b) continue;
        const key = `${a}|${b}`;
        const code = (e.status || "code") !== "planned";
        if ((e.type === "imports" && e.role !== "type_checking" && code) || (plannedOnly(a) && depEdges.has(e.type))) layering.add(key);
        if (!showEdge(e.type)) continue;
        const w = deps.get(key) || { a, b, n: 0, planned: true, edges: [] };
        w.n++;
        w.edges.push(e);
        if (code) w.planned = false;
        deps.set(key, w);
      }
      const pairs = [...layering].map((k) => k.split("|"));
      const succ = new Map([...groups.keys()].map((g) => [g, []]));
      const pred = new Map([...groups.keys()].map((g) => [g, []]));
      for (const [a, b] of pairs) {
        succ.get(a).push(b);
        pred.get(b).push(a);
      }
      return { groups, deps, succ, pred, ...this.core.layers([...groups.keys()], pairs) };
    }

    overviewElements(pg) {
      const inCycle = new Set(pg.cycles.flat());
      const out = [];
      for (const [g, s] of pg.groups) {
        const n = this.idx.nodes.get(g);
        out.push({ group: "nodes", data: { id: g, label: `${n ? n.name || g : g} (${s.count})`, kind: "group", status: s.planned === s.count ? "planned" : "code", root: 0, cycle: inCycle.has(g) ? 1 : 0 } });
      }
      const reduced = new Set(pg.reduced.map(([a, b]) => `${a}|${b}`));
      const keys = this.statusBoxes.alledges.checked ? new Set([...reduced, ...pg.deps.keys()]) : reduced;
      for (const key of keys) {
        const [a, b] = key.split("|");
        const w = pg.deps.get(key);
        const n = w ? w.n : 0;
        const layout = reduced.has(key) && pg.rank[a] > pg.rank[b];
        out.push({ group: "edges", data: { id: key, source: a, target: b, type: "aggregate", weight: n || 1, label: n > 1 ? String(n) : "", status: w && w.planned ? "planned" : "code", layout } });
      }
      // A cycle member gets its layer from the other members, so its own edges may not reach the
      // layer below; tie it there with a hidden layout-only edge
      const pinned = new Set(pg.reduced.filter(([a, b]) => pg.rank[a] === pg.rank[b] + 1).map(([a]) => a));
      for (const cycle of pg.cycles) {
        const below = cycle.flatMap((a) => pg.succ.get(a)).find((b) => pg.rank[b] === pg.rank[cycle[0]] - 1);
        if (!below) continue;
        for (const a of cycle) {
          if (!pinned.has(a)) out.push({ group: "edges", classes: "ghost", data: { id: `ghost:${a}`, source: a, target: below, type: "aggregate", weight: 1, label: "", status: "code", layout: true } });
        }
      }
      return out;
    }

    // Highlight everything a group depends on and everything depending on it, transitively
    focus(id) {
      const pg = this.view.pg;
      if (!pg || !pg.groups.has(id)) return;
      const closure = (adj) => {
        const seen = new Set();
        const todo = [id];
        while (todo.length) {
          for (const m of adj.get(todo.pop())) {
            if (seen.has(m) || m === id) continue;
            seen.add(m);
            todo.push(m);
          }
        }
        return seen;
      };
      const up = closure(pg.succ);
      const down = closure(pg.pred);
      const inUp = (x) => x === id || up.has(x);
      const inDown = (x) => x === id || down.has(x);
      this.cy.batch(() => {
        this.unfocus();
        this.cy.nodes().forEach((n) => {
          const x = n.id();
          if (up.has(x)) n.addClass("up");
          else if (down.has(x)) n.addClass("down");
          else if (x !== id) n.addClass("faded");
        });
        this.cy.edges().forEach((e) => {
          const [a, b] = [e.source().id(), e.target().id()];
          if (!((inUp(a) && inUp(b)) || (inDown(a) && inDown(b)))) e.addClass("faded");
        });
        // Direct dependencies the reduction hides
        const direct = [...pg.succ.get(id).map((b) => [id, b]), ...pg.pred.get(id).map((a) => [a, id])];
        for (const [a, b] of direct) {
          if (this.cy.getElementById(`${a}|${b}`).nonempty()) continue;
          this.cy.add({ group: "edges", classes: "direct", data: { id: `direct:${a}|${b}`, source: a, target: b, type: "aggregate", weight: 1, label: "", status: "code" } });
        }
      });
    }

    unfocus() {
      this.cy.remove(".direct");
      this.cy.elements().removeClass("faded up down");
    }

    renderMatrix(pg) {
      const order = [...pg.groups.keys()].sort((a, b) => pg.rank[a] - pg.rank[b] || this.label(a).localeCompare(this.label(b)));
      const max = Math.max(1, ...[...pg.deps.values()].map((w) => w.n));
      const starts = (i) => i > 0 && pg.rank[order[i]] !== pg.rank[order[i - 1]];
      const header = (g, scope) => el("th", { scope, title: `${this.label(g)} (layer ${pg.rank[g]})` },
        el("button", { type: "button", onclick: () => (this.hasChildren(g) && g !== this.view.focus ? this.run(`dsm ${g}`) : this.select(g)) }, this.label(g)));
      const head = el("tr", {}, el("th", { class: "mxlgraph-corner" }, "row depends on column"),
        ...order.map((g, j) => {
          const th = header(g, "col");
          if (starts(j)) th.classList.add("mxlgraph-layer");
          return th;
        }));
      const rows = order.map((a, i) => {
        const th = header(a, "row");
        const tr = el("tr", { class: starts(i) ? "mxlgraph-layer" : null }, th);
        order.forEach((b, j) => {
          const td = el("td", { class: [starts(j) ? "mxlgraph-layer" : "", i === j ? "mxlgraph-diag" : "", j > i ? "mxlgraph-back" : ""].join(" ").trim() || null });
          const w = pg.deps.get(`${a}|${b}`);
          if (w && i !== j) {
            const types = Object.entries(w.edges.reduce((m, e) => ((m[e.type] = (m[e.type] || 0) + 1), m), {})).map(([k, v]) => `${k} ${v}`).join(", ");
            td.style.setProperty("--w", (Math.log1p(w.n) / Math.log1p(max)).toFixed(2));
            td.append(el("button", { type: "button", title: `${this.label(a)} → ${this.label(b)}: ${types}`, onclick: () => this.showPair(w) }, String(w.n)));
          }
          tr.append(td);
        });
        return tr;
      });
      this.matrix.replaceChildren(el("table", {}, el("thead", {}, head), el("tbody", {}, ...rows)));
    }

    showPair(w) {
      const rows = w.edges.slice(0, 300).map((e) => el("li", {}, this.link(e.source), ` ${e.type}${e.role ? ` (${e.role})` : ""} `, this.link(e.target)));
      this.details.replaceChildren(
        el("h3", {}, `${this.label(w.a)} → ${this.label(w.b)}`),
        el("p", {}, `${w.n} edges`),
        el("ul", { class: "mxlgraph-ids" }, ...rows),
        w.edges.length > 300 ? el("p", {}, `… ${w.edges.length - 300} more`) : null,
      );
    }

    restyle() {
      const fg = cssVar("--md-default-fg-color", "#222");
      const bg = cssVar("--md-default-bg-color", "#fff");
      const accent = cssVar("--md-accent-fg-color", "#e0a526");
      const nodeColor = (ele) => {
        const kind = ele.data("kind");
        if (kind === "capability") return CAP_COLORS[ele.data("status")] || "#888";
        if (kind === "issue") return "#c46ac4";
        return KIND_COLORS[kind] || "#888";
      };
      this.cy.style([
        {
          selector: "node",
          style: {
            label: "data(label)", "font-size": 11, color: fg, "text-valign": "bottom", "text-margin-y": 3,
            "text-background-color": bg, "text-background-opacity": 0.75, "text-background-padding": 1,
            "background-color": nodeColor, shape: (ele) => KIND_SHAPES[ele.data("kind")] || "ellipse",
            width: 18, height: 18, "border-width": 1, "border-color": fg,
          },
        },
        { selector: "node[kind = 'group']", style: { width: 30, height: 22, "font-size": 14 } },
        { selector: "edge[type = 'aggregate']", style: { opacity: 0.55, "curve-style": "straight", "font-size": 8 } },
        { selector: "node[status = 'planned'][kind != 'capability'][kind != 'issue']", style: { "border-style": "dashed", "border-width": 2, "background-opacity": 0.35 } },
        { selector: "node[root = 1]", style: { "border-width": 3, "border-color": accent } },
        { selector: "node:selected", style: { "border-width": 3, "border-color": accent, "overlay-opacity": 0 } },
        {
          selector: "edge",
          style: {
            width: (ele) => Math.min(1 + Math.log2(ele.data("weight") || 1), 6), "curve-style": "bezier",
            "line-color": (ele) => EDGE_COLORS[ele.data("type")] || "#999", "target-arrow-color": (ele) => EDGE_COLORS[ele.data("type")] || "#999",
            "target-arrow-shape": "triangle", "arrow-scale": 0.8, opacity: 0.8,
            label: "data(label)", "font-size": 9, color: fg,
          },
        },
        { selector: "edge[status = 'planned']", style: { "line-style": "dashed" } },
        { selector: "edge[role = 'declared']", style: { "line-style": "dotted" } },
        { selector: "edge[type = 'requires_capability']", style: { "target-arrow-shape": "diamond" } },
        { selector: "node[cycle = 1]", style: { "border-color": CYCLE_COLOR, "border-width": 3 } },
        { selector: "node.up", style: { "border-color": EDGE_COLORS.calls, "border-width": 3 } },
        { selector: "node.down", style: { "border-color": EDGE_COLORS.inherits, "border-width": 3 } },
        { selector: "node:selected", style: { "border-width": 3, "border-color": accent } },
        { selector: "edge.direct", style: { "line-style": "dotted", opacity: 0.9, width: 1.5 } },
        { selector: ".faded", style: { opacity: 0.1, "text-opacity": 0.25 } },
        { selector: "edge.ghost", style: { display: "none" } },
      ]);
    }

    // ------------------------------------------------------ side panel ----
    link(id) {
      return el("a", { href: `#q=${encodeURIComponent(`node ${id}`)}`, onclick: (ev) => { ev.preventDefault(); this.select(id); this.centre(id); } }, this.label(id));
    }

    centre(id) {
      const n = this.cy.getElementById(id);
      if (n.nonempty()) this.cy.animate({ center: { eles: n }, duration: 200 });
    }

    renderList(v) {
      const parts = [el("h3", {}, "Result")];
      if (v.lint) {
        for (const f of v.lint) {
          parts.push(el("details", {}, el("summary", {}, `${f.rule}: ${f.key}`),
            el("ul", {}, ...Object.entries(f.variants).map(([variant, owners]) =>
              el("li", {}, el("code", {}, variant), ` — ${owners.slice(0, 6).join(", ")}${owners.length > 6 ? ` (+${owners.length - 6})` : ""}`)))));
        }
      } else if (v.missing) {
        if (!v.missing.length) parts.push(el("p", {}, "Nothing missing."));
        for (const row of v.missing) {
          parts.push(el("details", { open: true }, el("summary", {}, `${row.capability.slice(4)} (${row.status})`),
            el("p", {}, "providers: ", ...row.providers.flatMap((p, i) => [i ? ", " : "", this.link(p)]), row.providers.length ? "" : "–"),
            el("p", {}, "issues: ", row.issues.map((i) => `#${i}`).join(", ") || "–"),
            el("p", {}, "required by: ", ...row.required_by.flatMap((p, i) => [i ? ", " : "", this.link(p)]))));
        }
      } else if (v.pg) {
        const byRank = [];
        for (const g of [...v.pg.groups.keys()].sort((a, b) => this.label(a).localeCompare(this.label(b)))) (byRank[v.pg.rank[g]] ||= []).push(g);
        parts.push(el("p", {}, el("small", {}, "Layers by runtime imports; layer 0 imports no other package.")));
        parts.push(el("ol", { class: "mxlgraph-layers", start: "0" }, ...byRank.map((gs) => el("li", {}, ...gs.flatMap((g, i) => [i ? ", " : "", this.link(g)])))));
        if (v.pg.cycles.length) {
          parts.push(el("h3", {}, "Import cycles"), el("ul", {}, ...v.pg.cycles.map((c) => el("li", {}, ...c.flatMap((g, i) => [i ? " ↔ " : "", this.link(g)])))));
        }
      } else {
        const ids = [...v.ids].filter((id) => this.visible(id) || v.listOnly).sort((a, b) => this.label(a).localeCompare(this.label(b)));
        parts.push(el("ul", { class: "mxlgraph-ids" }, ...ids.slice(0, 2000).map((id) => el("li", {}, this.link(id), el("small", {}, ` ${this.idx.nodes.get(id).kind}`)))));
        if (ids.length > 2000) parts.push(el("p", {}, `… ${ids.length - 2000} more`));
      }
      if (v.extra) {
        for (const [k, vals] of Object.entries(v.extra)) {
          parts.push(el("details", {}, el("summary", {}, `${vals.length} ${k}`), el("ul", {}, ...vals.map((t) => el("li", {}, el("code", {}, t.replace(/^(test|nb):/, "")))))));
        }
      }
      this.list.replaceChildren(...parts);
    }

    select(id) {
      const n = this.idx.nodes.get(id);
      if (this.view && this.view.overview) this.focus(id);
      if (!n) return;
      this.cy.$(":selected").unselect();
      this.cy.getElementById(id).select();
      const rows = [
        ["kind", n.kind], ["status", n.status], ["id", n.id],
        ["aliases", (n.aliases || []).map((a) => a.replace(/^mxlpy\./, "")).join(", ")],
        ["issue", n.issue != null ? `#${n.issue}` : ""], ["labels", (n.labels || []).join(", ")],
      ].filter(([, v]) => v);
      const out = this.idx.out.get(id) || [];
      const inc = this.idx.inc.get(id) || [];
      const count = (list, key) => list.reduce((m, e) => ((m[e.type] = (m[e.type] || 0) + 1), m), {});
      const fmt = (c) => Object.entries(c).map(([k, v]) => `${k} ${v}`).join(", ");
      const file = n.file ? el("a", { href: this.repo && n.status !== "planned" ? `${this.repo}/blob/main/${n.file}${n.line ? `#L${n.line}` : ""}` : `${this.repo}/blob/main/${n.file}`, target: "_blank", rel: "noopener" }, `${n.file}${n.line ? `:${n.line}` : ""}`) : null;
      const q = (cmd) => el("button", { type: "button", class: "md-button", onclick: () => this.run(`${cmd} ${id}`) }, cmd);
      this.details.replaceChildren(...[
        el("h3", {}, n.name || n.id),
        n.signature ? el("pre", {}, el("code", {}, n.signature)) : null,
        n.doc ? el("p", {}, n.doc) : null,
        el("dl", {}, ...rows.flatMap(([k, v]) => [el("dt", {}, k), el("dd", {}, v)]), file ? [el("dt", {}, "source"), el("dd", {}, file)] : null),
        el("p", {}, el("small", {}, `out: ${fmt(count(out)) || "–"}`), el("br"), el("small", {}, `in: ${fmt(count(inc)) || "–"}`)),
        el("div", { class: "mxlgraph-actions" }, q("deps"), q("rdeps"), q("impact"), n.status === "planned" || n.kind === "issue" ? q("missing") : null,
          n.kind === "module" && this.hasChildren(id) ? q("overview") : null, n.kind === "module" && this.hasChildren(id) ? q("dsm") : null,
          el("button", { type: "button", class: "md-button", onclick: () => this.expand(id) }, "expand")),
      ].filter(Boolean));
    }

    expand(id) {
      if (!this.view || this.view.overview || !this.idx.nodes.has(id)) return;
      const edges = new Set(this.core.EDGE_TYPES.filter((t) => this.edgeBoxes[t].checked));
      const a = this.core.deps(this.idx, id, edges, 1);
      const b = this.core.rdeps(this.idx, id, edges, 1);
      for (const r of [a, b]) {
        r.nodes.forEach((n) => this.view.ids.add(n.id));
        this.view.edges = [...(this.view.edges || []), ...r.edges];
      }
      this.rerender();
      this.select(id);
    }
  }

  async function init() {
    const root = document.getElementById("mxlgraph");
    if (!root || root.dataset.ready) return;
    root.dataset.ready = "1";
    const base = root.dataset.assets || "";
    root.textContent = "Loading graph…";
    try {
      await loadLibs(base);
      const graph = globalThis.MXLGRAPH_DATA || (await (await fetch(root.dataset.graph)).json());
      new Viewer(root, graph);
    } catch (err) {
      root.textContent = `Could not load the graph viewer: ${err.message}`;
    }
  }

  // mkdocs-material instant navigation re-renders pages without reloading scripts
  if (globalThis.document$ && typeof globalThis.document$.subscribe === "function") globalThis.document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
