"""Bonus — Global summaries: GraphRAG "global search" over community reports (Edge et al., 2024).

Local GraphRAG (graph_rag.py) starts from the entities a question names and walks a few hops.
Questions that ask about the corpus as a whole ("which measures...", "name five languages...")
name no single entity."
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from functools import lru_cache

import networkx as nx

from . import config, llm
from .compile_wiki import _save_index_cost
from .crawl import load_pages
from .flat_rag import generate
from .graph_build import load
from .retriever import BM25, tokenize

COMMUNITY_FILE = config.OUT / "communities.json"
SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural edges would glue everything together
RESOLUTION = 1.5        # 1.0 gave a 199-node community, too broad for one report
SEED = 42
MAX_FACTS = 80          # llm facts sent to the summariser per community
MAX_ENTITIES = 40
TOP_REPORTS = 5         # reports given to the generator per question

REPORT_SYSTEM = """You write a community report for a knowledge graph built from the Graph Nexus JavaScript SDK docs.
A community is a group of closely connected entities and pages. Using ONLY the facts provided, write:
# <short descriptive title naming the main features / APIs>
<3-5 sentence summary of what this community is about>
## Key facts
- <one fact per bullet, ending with its source slug(s) in square brackets, e.g. [graph-nexus-features-3d-view]>
Write at most 15 bullets. Keep exact API, option and value names. Prefer facts that state limits,
defaults, requirements, incompatibilities and full lists. If two sources disagree, write a bullet
starting with "CONFLICT:" that cites both."""


# --------------------------------------------------------------------------- index
def communities(g: nx.MultiDiGraph, resolution: float = RESOLUTION) -> list[set[str]]:
    """Louvain on an undirected, weighted projection of the graph (llm edges count double)."""
    u = nx.Graph()
    for a, b, d in g.edges(data=True):
        if d.get("relation") in SKIP_RELATIONS:
            continue
        w = 2.0 if d.get("layer") == "llm" else 1.0
        if u.has_edge(a, b):
            u[a][b]["weight"] += w
        else:
            u.add_edge(a, b, weight=w)
    found = nx.community.louvain_communities(u, weight="weight", resolution=resolution, seed=SEED)
    return sorted(found, key=len, reverse=True)


def _community_input(g: nx.MultiDiGraph, members: set[str]) -> tuple[str, list[str], int]:
    """Prompt text for one community: its pages, main entities and llm facts (with evidence)."""
    titles = {p["slug"]: p["title"] for p in load_pages()}
    pages = sorted(n[5:] for n in members if n.startswith("page:"))
    facts = [(a, b, d) for a, b, d in g.edges(data=True)
             if d.get("layer") == "llm" and a in members and b in members]
    # pages cited by the facts count too, even when the page node landed in another community
    cited = Counter(d.get("source") for *_, d in facts)
    all_pages = list(dict.fromkeys(pages + [s for s, _ in cited.most_common()]))
    deg = Counter()
    for a, b, _ in facts:
        deg[a] += 1
        deg[b] += 1
    entities = [n for n, _ in deg.most_common(MAX_ENTITIES)]
    label = lambda n: g.nodes[n].get("label", n)
    lines = [f'{label(a)} -[{d["relation"]}]-> {label(b)}   [{d.get("source")}] "{d.get("evidence", "")}"'
             for a, b, d in facts[:MAX_FACTS]]
    text = ("Pages in this community:\n" + "\n".join(f"- [{s}] {titles.get(s, s)}" for s in all_pages[:25])
            + "\n\nMain entities: " + ", ".join(f"{label(n)} ({g.nodes[n].get('type')})" for n in entities)
            + "\n\nFacts (head -[RELATION]-> tail [source] \"evidence\"):\n" + "\n".join(lines))
    return text, all_pages, len(facts)


def build() -> dict:
    g = load()
    llm.reset_usage()
    comms = [c for c in communities(g) if sum(1 for n in c if not n.startswith("page:")) >= 3]
    jobs = [_community_input(g, c) for c in comms]
    jobs = [(i, j) for i, j in enumerate(jobs) if j[2] >= 3]            # need some semantic facts
    print(f"  {len(comms)} communities, writing {len(jobs)} reports ...")
    texts = llm.pmap(lambda job: llm.chat(job[1][0], system=REPORT_SYSTEM, tier="strong",
                                          max_tokens=4000).strip(), jobs)
    reports = []
    for (i, (_, pages, n_facts)), text in zip(jobs, texts):
        title = (re.search(r"^# (.+)$", text, re.M) or [None, f"Community {i}"])[1].strip()
        reports.append({"id": f"c{i:02d}", "title": title, "size": len(comms[i]), "facts": n_facts,
                        "pages": pages, "report": text})
    COMMUNITY_FILE.write_text(json.dumps(reports, indent=1, ensure_ascii=False))
    u = llm.reset_usage()
    stats = {"communities": len(comms), "reports": len(reports), "resolution": RESOLUTION,
             "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
             "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)}
    _save_index_cost("global", stats)
    return stats


# --------------------------------------------------------------------------- query
@lru_cache(maxsize=1)
def _reports() -> tuple[list[dict], BM25]:
    if not COMMUNITY_FILE.exists():
        raise SystemExit("out/communities.json missing: run `python -m kb.global_rag --build` first")
    reports = json.loads(COMMUNITY_FILE.read_text())
    return reports, BM25([tokenize(r["report"]) for r in reports])


def answer(question: str, k: int = TOP_REPORTS) -> dict:
    reports, index = _reports()
    top = [reports[i] for i, _ in index.top(tokenize(question), k)] or reports[:k]
    context = "\n\n".join(f"[community {r['id']}]\n{r['report']}" for r in top)
    known = {p["slug"] for p in load_pages()}
    cited = [s for s in re.findall(r"\[([a-z0-9][a-z0-9-]*)\]", context) if s in known]
    return {"answer": generate(question, context), "pages": list(dict.fromkeys(cited)),
            "communities": [r["id"] for r in top], "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true", help="detect communities and write their reports")
    args = ap.parse_args()
    if args.build:
        print(json.dumps(build(), indent=2))
    else:
        q = " ".join(args.question) or "Name at least five languages that the WebGL renderer does not support."
        out = answer(q)
        print(out["answer"], "\n\ncommunities:", ", ".join(out["communities"]), "\npages:", ", ".join(out["pages"]))
