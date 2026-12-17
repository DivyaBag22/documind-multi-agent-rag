import html
import json
import re
from collections import Counter, defaultdict
from typing import Dict, List


def _extract_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, list):
        return "\n".join(
            item.get("text", str(item)) if isinstance(item, dict) else str(item)
            for item in content
        ).strip()
    return str(content).strip()


def _sample_text(docs_by_file: Dict[str, str], max_chars: int = 24_000) -> str:
    combined = "\n\n====================\n\n".join(docs_by_file.values())
    if len(combined) <= max_chars:
        return combined
    step = max(len(combined) // 5, 1)
    slices = [combined[i : i + (max_chars // 5)] for i in range(0, len(combined), step)][:5]
    return "\n\n[...]\n\n".join(slices)


def extract_knowledge_graph(llm, docs_by_file: Dict[str, str], max_triples: int = 20) -> List[Dict[str, str]]:
    """
    Extracts key (source, relation, target, page) triples from the uploaded PDF(s)
    for GraphRAG multi-hop reasoning and visual mind-map exploration.
    """
    preview = _sample_text(docs_by_file)
    prompt = f"""Extract up to {max_triples} of the most important entity-relationship triples from the document below.
Focus on key products, people, organizations, customer segments, features, pricing/metrics, partners, and risks.

Return ONLY a valid JSON array of objects, each with:
- "source": short entity name (2-5 words max)
- "relation": short verb/relationship phrase (1-4 words, e.g. "serves", "partners with", "charges", "faces risk")
- "target": short entity or concept name (2-5 words max)
- "page": page reference string if visible (e.g. "Page 2"), else ""

Document Excerpt:
{preview}

Return ONLY JSON array:"""

    try:
        raw = _extract_text(llm.invoke(prompt))
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return []
        parsed = json.loads(match.group(0))
        triples = []
        seen = set()
        for item in parsed:
            if not isinstance(item, dict):
                continue
            src = str(item.get("source", "")).strip()
            rel = str(item.get("relation", "")).strip()
            tgt = str(item.get("target", "")).strip()
            page = str(item.get("page", "")).strip()
            if src and rel and tgt:
                key = (src.lower(), rel.lower(), tgt.lower())
                if key not in seen:
                    seen.add(key)
                    triples.append(
                        {"source": src, "relation": rel, "target": tgt, "page": page}
                    )
        return triples[:max_triples]
    except Exception:
        return []


def query_knowledge_graph(triples: List[Dict[str, str]], query: str, max_results: int = 8) -> List[Dict[str, str]]:
    """
    Finds directly matching triples + 1-hop connected neighbors for multi-hop reasoning.
    """
    if not triples or not query:
        return []

    q_tokens = {w for w in re.findall(r"\b\w{3,}\b", query.lower())}
    if not q_tokens:
        return []

    # Build adjacency map
    entity_to_triples = defaultdict(list)
    for t in triples:
        entity_to_triples[t["source"].lower()].append(t)
        entity_to_triples[t["target"].lower()].append(t)

    direct_matches = []
    matched_entities = set()
    for t in triples:
        text_tokens = set(re.findall(r"\b\w{3,}\b", f"{t['source']} {t['relation']} {t['target']}".lower()))
        overlap = len(q_tokens & text_tokens)
        if overlap > 0:
            direct_matches.append((overlap, t))
            matched_entities.add(t["source"].lower())
            matched_entities.add(t["target"].lower())

    direct_matches.sort(key=lambda x: x[0], reverse=True)
    selected = [t for _, t in direct_matches]

    # Expand 1-hop neighbors for multi-hop context
    seen = {(t["source"], t["relation"], t["target"]) for t in selected}
    for ent in matched_entities:
        for neighbor in entity_to_triples[ent]:
            key = (neighbor["source"], neighbor["relation"], neighbor["target"])
            if key not in seen:
                seen.add(key)
                selected.append(neighbor)
            if len(selected) >= max_results:
                break
        if len(selected) >= max_results:
            break

    return selected[:max_results]


def format_graph_context(triples: List[Dict[str, str]]) -> str:
    if not triples:
        return ""
    lines = []
    for t in triples:
        page_suffix = f" ({t['page']})" if t.get("page") else ""
        lines.append(f"- {t['source']} --[{t['relation']}]--> {t['target']}{page_suffix}")
    return "\n".join(lines)


def render_graph_html(triples: List[Dict[str, str]], height: int = 480) -> str:
    """
    Generates a self-contained interactive HTML/SVG force-directed mind map (zero external CDNs).
    Users can drag nodes and hover to highlight connected relationships.
    """
    if not triples:
        return "<div style='color:#94a3b8;padding:24px;font-family:sans-serif;'>No graph relationships extracted yet.</div>"

    degree = Counter()
    for t in triples:
        degree[t["source"]] += 1
        degree[t["target"]] += 1

    node_names = list(degree.keys())
    node_idx = {name: i for i, name in enumerate(node_names)}

    nodes_json = json.dumps(
        [{"id": i, "label": name, "deg": degree[name]} for i, name in enumerate(node_names)]
    )
    links_json = json.dumps(
        [
            {
                "source": node_idx[t["source"]],
                "target": node_idx[t["target"]],
                "label": t["relation"],
                "page": t.get("page", ""),
            }
            for t in triples
        ]
    )

    safe_height = int(height)
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  body {{ margin: 0; background: #0f172a; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; overflow: hidden; }}
  #canvas {{ width: 100%; height: {safe_height}px; display: block; cursor: grab; }}
  #canvas:active {{ cursor: grabbing; }}
  .hint {{ position: absolute; bottom: 10px; right: 14px; color: #94a3b8; font-size: 12px; pointer-events: none; }}
</style>
</head>
<body>
<canvas id="canvas"></canvas>
<div class="hint">Drag nodes to explore • Hover to inspect links</div>
<script>
const nodes = {nodes_json};
const links = {links_json};
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');

let W = canvas.width = window.innerWidth || 900;
let H = canvas.height = {safe_height};

// Initialize positions in a circle
nodes.forEach((n, i) => {{
  const angle = (2 * Math.PI * i) / Math.max(nodes.length, 1);
  const r = Math.min(W, H) * 0.32;
  n.x = W / 2 + r * Math.cos(angle);
  n.y = H / 2 + r * Math.sin(angle);
  n.vx = 0;
  n.vy = 0;
  n.radius = Math.min(26, 12 + n.deg * 2.4);
}});

let dragged = null;
let hovered = null;

function step() {{
  // Repulsion
  for (let i = 0; i < nodes.length; i++) {{
    for (let j = i + 1; j < nodes.length; j++) {{
      const a = nodes[i], b = nodes[j];
      let dx = b.x - a.x, dy = b.y - a.y;
      let dist = Math.hypot(dx, dy) || 1;
      let force = 2600 / (dist * dist);
      let fx = (dx / dist) * force, fy = (dy / dist) * force;
      a.vx -= fx; a.vy -= fy;
      b.vx += fx; b.vy += fy;
    }}
  }}
  // Spring attraction along links
  links.forEach(l => {{
    const a = nodes[l.source], b = nodes[l.target];
    let dx = b.x - a.x, dy = b.y - a.y;
    let dist = Math.hypot(dx, dy) || 1;
    let target = 135;
    let force = (dist - target) * 0.018;
    let fx = (dx / dist) * force, fy = (dy / dist) * force;
    a.vx += fx; a.vy += fy;
    b.vx -= fx; b.vy -= fy;
  }});
  // Gentle center gravity + damping
  nodes.forEach(n => {{
    if (n === dragged) return;
    n.vx += (W / 2 - n.x) * 0.002;
    n.vy += (H / 2 - n.y) * 0.002;
    n.vx *= 0.86; n.vy *= 0.86;
    n.x = Math.max(40, Math.min(W - 40, n.x + n.vx));
    n.y = Math.max(35, Math.min(H - 35, n.y + n.vy));
  }});
}}

function draw() {{
  ctx.clearRect(0, 0, W, H);

  // Links
  links.forEach(l => {{
    const a = nodes[l.source], b = nodes[l.target];
    const isActive = hovered && (hovered.id === a.id || hovered.id === b.id);
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.strokeStyle = isActive ? '#38bdf8' : 'rgba(148, 163, 184, 0.35)';
    ctx.lineWidth = isActive ? 2.2 : 1.2;
    ctx.stroke();

    // Relation label at midpoint
    const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
    ctx.font = isActive ? '600 11px sans-serif' : '10px sans-serif';
    ctx.fillStyle = isActive ? '#e0f2fe' : '#94a3b8';
    ctx.textAlign = 'center';
    ctx.fillText(l.label, mx, my - 4);
  }});

  // Nodes
  nodes.forEach(n => {{
    const isHub = n.deg >= 3;
    const isActive = hovered && hovered.id === n.id;
    ctx.beginPath();
    ctx.arc(n.x, n.y, n.radius, 0, Math.PI * 2);
    ctx.fillStyle = isActive ? '#38bdf8' : (isHub ? '#6366f1' : '#0ea5e9');
    ctx.fill();
    ctx.strokeStyle = '#f8fafc';
    ctx.lineWidth = isActive ? 2.5 : 1.2;
    ctx.stroke();

    ctx.font = isHub ? '600 12px sans-serif' : '11px sans-serif';
    ctx.fillStyle = '#f8fafc';
    ctx.textAlign = 'center';
    ctx.fillText(n.label, n.x, n.y + n.radius + 14);
  }});
}}

function loop() {{
  step();
  draw();
  requestAnimationFrame(loop);
}}

function findNode(mx, my) {{
  return nodes.find(n => Math.hypot(n.x - mx, n.y - my) <= n.radius + 6) || null;
}}

canvas.addEventListener('mousedown', e => {{
  const rect = canvas.getBoundingClientRect();
  dragged = findNode(e.clientX - rect.left, e.clientY - rect.top);
}});
canvas.addEventListener('mousemove', e => {{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left, my = e.clientY - rect.top;
  hovered = findNode(mx, my);
  if (dragged) {{ dragged.x = mx; dragged.y = my; dragged.vx = 0; dragged.vy = 0; }}
}});
window.addEventListener('mouseup', () => {{ dragged = null; }});

loop();
</script>
</body>
</html>"""
