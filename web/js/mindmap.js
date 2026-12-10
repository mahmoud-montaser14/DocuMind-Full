// Graphical mind map (Studio, option 2) — a real node-link map:
// nodes connected by curves, spreading from the central topic
// node (horizontal tree layout: root left, branches to the
// right). Built from the same tree data the server returns
// (POST /notebooks/{id}/studio/mindmap — {label, children[]}).
// No library, no CDN: hand-rolled SVG layout + DOM nodes, so
// it works offline on a phone and adds no dependency.
//
// Interaction: tap a parent node to collapse/expand its
// subtree (the badge shows the child count); drag/scroll to
// pan (the map lives in a scroll container, so touch scroll
// works natively); zoom buttons scale the map. Labels are
// centred in their nodes, so Arabic (RTL) labels render
// correctly without any direction bookkeeping — the browser
// shapes the text. Text width is ESTIMATED (chars × factor),
// never measured with canvas/getBBox, so the layout is
// identical in a real browser and in jsdom tests.
//
// buildMindmapGraph(tree) returns the map element, or null
// when the tree cannot render (no label) — the caller falls
// back to the old collapsible tree (buildMindmapTree).
const MM_NODE_H = 52;      // one node height (two label lines)
const MM_H_GAP = 80;       // horizontal gap between levels
const MM_V_GAP = 14;       // vertical gap between siblings
const MM_PAD = 16;         // padding around the whole map
const MM_NODE_MIN_W = 84;
const MM_NODE_MAX_W = 220;
const MM_CHAR_W = 7.5;     // estimated px per character (13px font)

function _mmChildren(node) {
  if (!node || !Array.isArray(node.children)) return [];
  return node.children.filter((c) => c && c.label);
}

function _mmEstWidth(text) {
  return String(text || "").length * MM_CHAR_W;
}

// Greedy word wrap into at most two lines that fit maxW px.
function _mmWrap(label, maxW) {
  const words = String(label || "").split(/\s+/).filter(Boolean);
  const lines = [];
  let cur = "";
  for (const word of words) {
    const test = cur ? cur + " " + word : word;
    if (_mmEstWidth(test) <= maxW || !cur) cur = test;
    else { lines.push(cur); cur = word; }
  }
  if (cur) lines.push(cur);
  if (lines.length > 2) {
    lines.length = 2;
    lines[1] = lines[1] + "…";
  }
  if (!lines.length) lines.push("");
  return lines;
}

function _mmNodeWidth(label) {
  const maxW = MM_NODE_MAX_W - 28; // 14px padding each side
  const lines = _mmWrap(label, maxW);
  let w = MM_NODE_MIN_W;
  for (const line of lines) w = Math.max(w, _mmEstWidth(line) + 28);
  return Math.min(MM_NODE_MAX_W, Math.ceil(w));
}

// Tidy horizontal layout: x by depth (each level as wide as
// its widest node), y by leaf order (a parent sits centred
// over its children). `shouldCollapse(data, depth)` decides
// which parents start collapsed — their children take no
// space. One layout function serves the initial render and
// every toggle re-layout.
function _mmLayout(tree, shouldCollapse) {
  const build = (data, depth) => {
    const kids = _mmChildren(data);
    const node = { data, depth, w: _mmNodeWidth(data.label), kids: [], collapsed: false };
    if (kids.length && shouldCollapse(data, depth)) node.collapsed = true;
    if (!node.collapsed) node.kids = kids.map((c) => build(c, depth + 1));
    return node;
  };
  const root = build(tree, 0);
  const maxWByDepth = [];
  const walk = (n) => {
    maxWByDepth[n.depth] = Math.max(maxWByDepth[n.depth] || 0, n.w);
    n.kids.forEach(walk);
  };
  walk(root);
  const xOff = [];
  let acc = MM_PAD;
  for (let d = 0; d < maxWByDepth.length; d++) {
    xOff[d] = acc;
    acc += (maxWByDepth[d] || 0) + MM_H_GAP;
  }
  let slot = 0;
  const place = (n) => {
    n.x = xOff[n.depth];
    if (!n.kids.length) {
      n.y = MM_PAD + slot * (MM_NODE_H + MM_V_GAP);
      slot++;
    } else {
      n.kids.forEach(place);
      n.y = (n.kids[0].y + n.kids[n.kids.length - 1].y) / 2;
    }
  };
  place(root);
  let width = MM_PAD * 2;
  let height = MM_PAD * 2;
  const measure = (n) => {
    width = Math.max(width, n.x + n.w + MM_PAD);
    height = Math.max(height, n.y + MM_NODE_H + MM_PAD);
    n.kids.forEach(measure);
  };
  measure(root);
  return { root, width, height };
}

// Default: expand depth 0-1, collapse deeper parents so a big
// map opens readable instead of a wall of nodes.
function _mmDefaultCollapse(data, depth) {
  return depth >= 2 && _mmChildren(data).length > 0;
}

function _mmSvgEl(tag, attrs) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  if (attrs) for (const k of Object.keys(attrs)) el.setAttribute(k, attrs[k]);
  return el;
}

function buildMindmapGraph(tree) {
  if (!tree || !tree.label) return null;
  const wrap = document.createElement("div");
  wrap.className = "nb-mmg";
  const toolbar = document.createElement("div");
  toolbar.className = "nb-mmg-toolbar";
  const mkBtn = (label, aria) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "secondary";
    b.textContent = label;
    b.setAttribute("aria-label", aria);
    toolbar.appendChild(b);
    return b;
  };
  const zoomOut = mkBtn("−", "Zoom out");
  const zoomLabel = document.createElement("span");
  zoomLabel.className = "nb-mmg-zoom-label";
  toolbar.appendChild(zoomLabel);
  const zoomIn = mkBtn("+", "Zoom in");
  const zoomReset = mkBtn("100%", "Reset zoom");
  wrap.appendChild(toolbar);
  const scroll = document.createElement("div");
  scroll.className = "nb-mmg-scroll";
  wrap.appendChild(scroll);

  let scale = 1;
  // The collapsed set (by data object identity) survives
  // re-layouts: a toggle flips one entry, everything else
  // keeps its state.
  const collapsedData = new Set();
  const collectCollapsed = (n) => {
    if (n.collapsed) collapsedData.add(n.data);
    n.kids.forEach(collectCollapsed);
  };
  let layout = _mmLayout(tree, _mmDefaultCollapse);
  collectCollapsed(layout.root);
  let svg = null;

  const applyZoom = () => {
    zoomLabel.textContent = Math.round(scale * 100) + "%";
    zoomReset.textContent = Math.round(scale * 100) + "%";
    if (svg) {
      svg.style.width = Math.ceil(layout.width * scale) + "px";
      svg.style.height = Math.ceil(layout.height * scale) + "px";
      svg.setAttribute("viewBox", "0 0 " + layout.width + " " + layout.height);
    }
  };

  const render = () => {
    if (svg) svg.remove();
    svg = _mmSvgEl("svg", {
      class: "nb-mmg-svg",
      width: layout.width,
      height: layout.height,
      viewBox: "0 0 " + layout.width + " " + layout.height,
      role: "tree",
      "aria-label": String(tree.label || ""),
    });
    const edges = _mmSvgEl("g", { class: "nb-mmg-edges" });
    const nodes = _mmSvgEl("g", { class: "nb-mmg-nodes" });
    svg.appendChild(edges);
    svg.appendChild(nodes);
    const draw = (n) => {
      for (const k of n.kids) {
        const x1 = n.x + n.w;
        const y1 = n.y + MM_NODE_H / 2;
        const x2 = k.x;
        const y2 = k.y + MM_NODE_H / 2;
        const mx = (x1 + x2) / 2;
        edges.appendChild(_mmSvgEl("path", {
          class: "nb-mmg-edge",
          d: "M " + x1 + " " + y1 + " C " + mx + " " + y1 + ", " + mx + " " + y2 + ", " + x2 + " " + y2,
        }));
        draw(k);
      }
      const kidCount = _mmChildren(n.data).length;
      const g = _mmSvgEl("g", {
        class: "nb-mmg-node" + (n.depth === 0 ? " nb-mmg-root" : ""),
        "data-label": String(n.data.label || ""),
        tabindex: "0",
        role: "treeitem",
        "aria-expanded": kidCount ? String(!n.collapsed) : "false",
        transform: "translate(" + n.x + " " + n.y + ")",
      });
      g.appendChild(_mmSvgEl("rect", {
        class: "nb-mmg-node-rect",
        width: n.w, height: MM_NODE_H, rx: 10,
      }));
      const lines = _mmWrap(n.data.label, n.w - 28);
      const text = _mmSvgEl("text", {
        class: "nb-mmg-node-text",
        x: n.w / 2,
        y: lines.length > 1 ? MM_NODE_H / 2 - 4 : MM_NODE_H / 2 + 5,
        "text-anchor": "middle",
      });
      lines.forEach((line, i) => {
        const ts = _mmSvgEl("tspan", { x: n.w / 2, dy: i === 0 ? 0 : 16 });
        ts.textContent = line;
        text.appendChild(ts);
      });
      g.appendChild(text);
      if (kidCount) {
        const badge = _mmSvgEl("g", { class: "nb-mmg-badge" });
        badge.appendChild(_mmSvgEl("circle", {
          cx: n.w, cy: MM_NODE_H / 2, r: 10,
        }));
        const bt = _mmSvgEl("text", {
          x: n.w, y: MM_NODE_H / 2 + 4, "text-anchor": "middle",
        });
        bt.textContent = (n.collapsed ? "+" : "−") + kidCount;
        badge.appendChild(bt);
        g.appendChild(badge);
      }
      const toggle = () => {
        if (!kidCount) return;
        if (n.collapsed) collapsedData.delete(n.data);
        else collapsedData.add(n.data);
        layout = _mmLayout(tree, (data) => collapsedData.has(data));
        render();
      };
      g.addEventListener("click", toggle);
      g.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); }
      });
      nodes.appendChild(g);
    };
    draw(layout.root);
    scroll.appendChild(svg);
    applyZoom();
  };

  zoomIn.addEventListener("click", () => { scale = Math.min(2, scale + 0.25); applyZoom(); });
  zoomOut.addEventListener("click", () => { scale = Math.max(0.5, scale - 0.25); applyZoom(); });
  zoomReset.addEventListener("click", () => { scale = 1; applyZoom(); });
  render();
  return wrap;
}
