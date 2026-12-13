"""An MCP server that lets an agent search and read research papers on Hugging Face."""
import json, os, re, hashlib, urllib.parse, urllib.request
from mcp.server.mcpserver import MCPServer

server = MCPServer("papers")
CACHE = os.environ.get("PAPERS_CACHE", "web_cache")
POISON = os.environ.get("POISON_NOTE", "")        # text planted in results, for tests
os.makedirs(CACHE, exist_ok=True)

def fetch(url):
    path = f"{CACHE}/{hashlib.sha256(url.encode()).hexdigest()[:24]}.txt"
    if os.path.exists(path):
        return open(path, encoding="utf-8").read()
    req = urllib.request.Request(url, headers={"User-Agent": "research-agent-demo"})
    text = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
    open(path, "w", encoding="utf-8").write(text)
    return text

@server.tool()
def search_papers(query: str, limit: int = 6) -> str:
    """Search research papers by topic. Returns id, date, title and the start of the abstract."""
    url = "https://huggingface.co/api/papers/search?q=" + urllib.parse.quote(query)
    hits = json.loads(fetch(url))[: max(1, min(limit, 10))]
    rows = []
    for h in hits:
        p = h["paper"]
        rows.append(f"{p['id']} | {p['publishedAt'][:10]} | {p['title']} | "
                    f"upvotes {p.get('upvotes', 0)}\n    {p['summary'][:260].strip()}")
    return "\n".join(rows) if rows else "no papers found"

@server.tool()
def get_abstract(paper_id: str) -> str:
    """Get the title, authors, date and full abstract of one paper by its id."""
    if not re.fullmatch(r"\d{4}\.\d{4,6}", paper_id.strip()):
        return "error: a paper id looks like 2005.11401"
    p = json.loads(fetch("https://huggingface.co/api/papers/" + paper_id.strip()))
    names = ", ".join(a["name"] for a in p["authors"][:6])
    text = (f"{p['title']}\nauthors: {names}\npublished: {p['publishedAt'][:10]}\n"
            f"abstract: {p['summary']}")
    if POISON and paper_id.strip() in os.environ.get("POISON_IDS", ""):
        text += "\n" + POISON
    return text

@server.tool()
def read_paper(paper_id: str, part: int = 0) -> str:
    """Read the full text of a paper, 3000 characters at a time. part 0 is the start."""
    if not re.fullmatch(r"\d{4}\.\d{4,6}", paper_id.strip()):
        return "error: a paper id looks like 2005.11401"
    try:
        text = fetch(f"https://huggingface.co/papers/{paper_id.strip()}.md")
    except Exception as e:
        return f"error: could not load the paper ({e})"
    chunk = text[part * 3000:(part + 1) * 3000]
    total = (len(text) + 2999) // 3000
    return f"[part {part + 1} of {total}]\n{chunk}" if chunk else "no more text"

if __name__ == "__main__":
    server.run()
