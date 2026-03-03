"""
get_neighbors.py
----------------
Builds a knowledge graph around a Wikipedia article using LIVE Wikipedia APIs.
No Neo4j or Elasticsearch required.

APIs used:
  - Wikipedia Search API   : fuzzy title matching
  - Wikipedia Revisions API: wikitext parsing for first-link (parent) extraction
  - Wikipedia LinksHere API: finding comparable and child articles
  - Wikimedia Pageviews API: real monthly page-view counts
"""

import re
import os
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

# ── API endpoints ─────────────────────────────────────────────────────────────

WIKI_API      = "https://en.wikipedia.org/w/api.php"
PAGEVIEWS_API = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
HEADERS       = {"User-Agent": "KnowledgeSearch/2.0 (academic project; python-requests)"}


# ── Network class ─────────────────────────────────────────────────────────────

class Network():
    """
    Mirrors the original interface but powered entirely by Wikipedia REST APIs.

    Attributes
    ----------
    article           : str           – matched Wikipedia title
    parent_article    : (str, int)    – (title, views) of the parent article
    comprable_articles: [(str, int)]  – up to 3 sibling articles
    child_articles    : [(str, int)]  – up to 5 child articles
    """

    def __init__(self, search_term):
        self.search_term       = search_term
        self.article           = self.fuzzy_match_title()
        self.parent_article    = self.get_parent_article()
        self.comprable_articles = self.get_comprable_articles()
        self.child_articles    = self.get_child_articles()

    # ── 1. Title matching (replaces Elasticsearch) ───────────────────────────

    def fuzzy_match_title(self):
        """
        Return the Wikipedia article title that best matches the search term.
        Uses Wikipedia's full-text search API (equivalent to Elasticsearch fuzzy).
        """
        params = {
            "action"    : "query",
            "list"      : "search",
            "srsearch"  : self.search_term,
            "srnamespace": 0,
            "srlimit"   : 10,
            "format"    : "json",
        }
        try:
            r       = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=10)
            results = r.json().get("query", {}).get("search", [])
            if not results:
                return self.search_term
            # Prefer a result whose title contains no comma (matches original behaviour)
            for result in results:
                if "," not in result["title"]:
                    return result["title"]
            return results[0]["title"]
        except Exception:
            return self.search_term

    # ── 2. First-link extraction (replaces Neo4j) ────────────────────────────

    def _get_first_wikilink(self, title):
        """
        Extract the first main-namespace wikilink from the introductory section
        of a Wikipedia article. This replicates the 'first-link' graph used in
        the original research project.
        """
        params = {
            "action"       : "query",
            "titles"       : title,
            "prop"         : "revisions",
            "rvprop"       : "content",
            "rvsection"    : "0",   # intro section only — faster
            "rvslots"      : "main",
            "format"       : "json",
            "formatversion": "2",
        }
        try:
            r     = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=10)
            pages = r.json().get("query", {}).get("pages", [])
            if not pages:
                return None
            content = pages[0].get("revisions", [{}])[0].get("slots", {}) \
                               .get("main", {}).get("content", "")

            # Walk every [[Link]] or [[Link|Label]] pattern
            for m in re.finditer(r'\[\[([^\]|#\n]{1,120})(?:\|[^\]]+)?\]\]', content):
                link = m.group(1).strip()
                # Skip special namespaces: File:, Image:, Category:, etc.
                if ":" in link or not link:
                    continue
                return link
        except Exception:
            pass
        return None

    # ── 3. Page views  ───────────────────────────────────────────────────────

    def _get_views(self, title):
        """
        Return the total page-view count for the most recent full month using
        the Wikimedia Pageviews REST API.
        """
        try:
            slug = requests.utils.quote(title.replace(" ", "_"), safe="")
            url  = (f"{PAGEVIEWS_API}/en.wikipedia/all-access/all-agents/"
                    f"{slug}/monthly/20241101/20241130")
            r     = requests.get(url, headers=HEADERS, timeout=8)
            items = r.json().get("items", [])
            if items:
                return items[0].get("views", 0)
        except Exception:
            pass
        return 0

    def _get_views_parallel(self, titles):
        """Fetch page views for a list of titles concurrently."""
        results = {}
        with ThreadPoolExecutor(max_workers=6) as executor:
            futures = {executor.submit(self._get_views, t): t for t in titles}
            for future in as_completed(futures):
                t = futures[future]
                try:
                    results[t] = future.result()
                except Exception:
                    results[t] = 0
        return results

    # ── 4. LinksHere helper  ─────────────────────────────────────────────────

    def _links_here(self, title, limit=20):
        """
        Return up to `limit` article titles (main namespace) whose Wikipedia
        page contains a link TO `title`.
        """
        params = {
            "action"     : "query",
            "titles"     : title,
            "prop"       : "linkshere",
            "lhnamespace": 0,
            "lhlimit"    : limit,
            "format"     : "json",
        }
        try:
            r     = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=10)
            pages = r.json().get("query", {}).get("pages", {})
            for page in pages.values():
                return [lh["title"] for lh in page.get("linkshere", [])]
        except Exception:
            pass
        return []

    # ── 5. Network queries (mirror original interface) ────────────────────────

    def get_parent_article(self):
        """
        Return (title, views) for the parent article — the article reached by
        following the first wikilink in the intro of self.article.
        """
        parent = self._get_first_wikilink(self.article)
        if not parent:
            parent = self.article
        views = self._get_views(parent)
        return (parent, views)

    def get_comprable_articles(self):
        """
        Return up to 3 (title, views) pairs for articles that share the same
        parent (i.e., they also link to self.parent_article[0]).
        Comparable = siblings in the first-link hierarchy.
        """
        parent_title = self.parent_article[0]
        candidates   = self._links_here(parent_title, limit=15)

        # Filter out the article itself; keep up to 3 siblings
        siblings = [t for t in candidates if t != self.article][:3]
        if not siblings:
            return []

        views_map = self._get_views_parallel(siblings)
        return [(t, views_map.get(t, 0)) for t in siblings]

    def get_child_articles(self):
        """
        Return up to 5 (title, views) pairs for articles that link TO
        self.article — effectively the children in the first-link graph.
        """
        candidates = self._links_here(self.article, limit=15)
        children   = candidates[:5]
        if not children:
            return []

        views_map = self._get_views_parallel(children)
        return [(t, views_map.get(t, 0)) for t in children]

    # ── 6. D3 data builders (unchanged interface) ─────────────────────────────

    def build_json_nodes_views(self):
        """
        Return a list of node dicts for D3-plus:
            [{"title": "cat", "views": 5000, "relationship": "parent"}, ...]
        """
        nodes = []
        nodes.append({
            "title"       : self.parent_article[0],
            "views"       : self.parent_article[1],
            "relationship": "parent",
        })
        for title, views in self.child_articles:
            item = {"title": title, "views": views, "relationship": "child"}
            if item not in nodes:
                nodes.append(item)
        for title, views in self.comprable_articles:
            item = {"title": title, "views": views, "relationship": "similar"}
            if item not in nodes:
                nodes.append(item)
        return nodes

    def build_json_node_connections(self):
        """
        Return a list of edge dicts for D3-plus:
            [{"source": "Piano", "target": "musical instrument"}, ...]
        """
        connections = []
        connections.append({
            "source": self.article,
            "target": self.parent_article[0],
        })
        for title, _ in self.child_articles:
            c = {"source": title, "target": self.article}
            if c not in connections:
                connections.append(c)
        for title, _ in self.comprable_articles:
            c = {"source": title, "target": self.parent_article[0]}
            if c not in connections:
                connections.append(c)
        return connections
