"""Download a public Zendesk Help Center (e.g. the Web of Science Help Center) and convert it to text.

Section 4.2.2: "Zendesk Help Center API using Requests, followed by HTML parsing using BeautifulSoup".

API endpoints used (public help centres need no authentication):
    {base}/api/v2/help_center/{locale}/categories.json
    {base}/api/v2/help_center/{locale}/sections.json
    {base}/api/v2/help_center/{locale}/articles.json      (paginated with next_page)

Output: one JSON line per article in `articles.jsonl`:
    {"doc_id", "article_id", "title", "url", "category", "section", "labels", "updated_at",
     "text", "images": [{"src", "alt"}]}
Images are kept as supporting resources (source URL + alt text) and are not interpreted.

The downloaded articles are third-party content: keep them local (data/wos/ is git-ignored) and cite the
Help Center as the source.
"""
from __future__ import annotations

import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from bs4 import BeautifulSoup, NavigableString, Tag

USER_AGENT = "harag-research-prototype/1.0 (MSc thesis; polite crawler)"


# ------------------------------------------------------------------ HTML -> text

_BLOCK_TAGS = {"p", "div", "section", "article", "blockquote", "figure", "figcaption", "dl", "dd", "dt"}


def _inline_text(node: Tag) -> str:
    parts = []
    for el in node.descendants:
        if isinstance(el, NavigableString):
            parts.append(str(el))
        elif el.name == "br":
            parts.append("\n")
    return re.sub(r"[ \t\r\f\v]+", " ", "".join(parts)).strip()


def html_to_text(html: str) -> tuple[str, list[dict]]:
    """Convert article HTML to Markdown-like plain text. Returns (text, images)."""
    soup = BeautifulSoup(html or "", "html.parser")
    for bad in soup(["script", "style", "noscript", "iframe", "svg"]):
        bad.decompose()
    images = []
    for img in soup.find_all("img"):
        src = img.get("src") or ""
        if src:
            images.append({"src": src, "alt": (img.get("alt") or "").strip()})
        img.decompose()  # images are metadata only, not text

    lines: list[str] = []

    def walk(node: Tag, list_depth: int = 0) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                text = str(child).strip()
                if text:
                    lines.append(text)
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name and re.fullmatch(r"h[1-6]", name):
                text = _inline_text(child)
                if text:
                    lines.append("")
                    lines.append("#" * int(name[1]) + " " + text)
                    lines.append("")
            elif name in ("ul", "ol"):
                walk_list(child, list_depth)
                lines.append("")
            elif name == "table":
                for tr in child.find_all("tr"):
                    cells = [_inline_text(c) for c in tr.find_all(["th", "td"])]
                    if any(cells):
                        lines.append("| " + " | ".join(cells) + " |")
                lines.append("")
            elif name == "pre":
                code = child.get_text("\n").strip()
                if code:
                    lines.append("```")
                    lines.extend(code.splitlines())
                    lines.append("```")
                    lines.append("")
            elif name in _BLOCK_TAGS:
                if child.find(lambda t: isinstance(t, Tag) and (t.name in _BLOCK_TAGS or t.name in
                                                                ("ul", "ol", "table", "pre")
                                                                or re.fullmatch(r"h[1-6]", t.name or ""))):
                    walk(child, list_depth)
                else:
                    text = _inline_text(child)
                    if text:
                        lines.append(text)
                        lines.append("")
            else:
                text = _inline_text(child)
                if text:
                    lines.append(text)

    def walk_list(lst: Tag, depth: int) -> None:
        for i, li in enumerate(lst.find_all("li", recursive=False), start=1):
            marker = f"{i}." if lst.name == "ol" else "-"
            nested = li.find_all(["ul", "ol"], recursive=False)
            for n in nested:
                n.extract()
            text = _inline_text(li)
            if text:
                lines.append("  " * depth + f"{marker} {text}")
            for n in nested:
                walk_list(n, depth + 1)

    walk(soup)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text, images


# ------------------------------------------------------------------ API client

class ZendeskHelpCenter:
    def __init__(self, base_url: str, locale: str = "en-us", delay: float = 0.5, timeout: int = 30,
                 session=None) -> None:
        import requests

        self.base = base_url.rstrip("/")
        self.locale = locale
        self.delay = delay
        self.timeout = timeout
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    def _get(self, url: str) -> dict:
        for attempt in range(5):
            resp = self.session.get(url, timeout=self.timeout)
            if resp.status_code == 429:  # rate limited: respect Retry-After
                time.sleep(float(resp.headers.get("Retry-After", 10)))
                continue
            if resp.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            time.sleep(self.delay)
            return resp.json()
        resp.raise_for_status()
        return {}

    def _paged(self, endpoint: str, key: str) -> Iterable[dict]:
        url = f"{self.base}/api/v2/help_center/{self.locale}/{endpoint}.json?per_page=100"
        while url:
            data = self._get(url)
            yield from data.get(key, [])
            url = data.get("next_page")

    def categories(self) -> list[dict]:
        return list(self._paged("categories", "categories"))

    def sections(self) -> list[dict]:
        return list(self._paged("sections", "sections"))

    def articles(self) -> Iterable[dict]:
        return self._paged("articles", "articles")


def _matches(value: str | int, wanted: list) -> bool:
    if not wanted:
        return True
    return any(str(value).strip().lower() == str(w).strip().lower() for w in wanted)


def fetch_help_center(base_url: str, out_dir: Path, locale: str = "en-us", categories: list | None = None,
                      sections: list | None = None, max_articles: int | None = None,
                      include_outdated: bool = False, exclude_labels: list | None = None,
                      delay: float = 0.5, session=None, progress=None) -> dict:
    """Download and convert articles. `categories`/`sections` filter by name or id (empty = all)."""
    hc = ZendeskHelpCenter(base_url, locale, delay, session=session)
    cats = {c["id"]: c for c in hc.categories()}
    secs = {s["id"]: s for s in hc.sections()}
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], {"draft": 0, "outdated": 0, "filtered": 0, "label": 0, "empty": 0}
    exclude = {l.lower() for l in (exclude_labels or [])}
    with (out_dir / "articles.jsonl").open("w", encoding="utf-8") as f:
        for art in hc.articles():
            sec = secs.get(art.get("section_id"), {})
            cat = cats.get(sec.get("category_id"), {})
            if art.get("draft"):
                skipped["draft"] += 1
                continue
            if art.get("outdated") and not include_outdated:
                skipped["outdated"] += 1
                continue
            if not (_matches(cat.get("name", ""), categories or []) or _matches(cat.get("id", ""), categories or [])):
                skipped["filtered"] += 1
                continue
            if not (_matches(sec.get("name", ""), sections or []) or _matches(sec.get("id", ""), sections or [])):
                skipped["filtered"] += 1
                continue
            if exclude & {l.lower() for l in art.get("label_names", [])}:
                skipped["label"] += 1
                continue
            text, images = html_to_text(art.get("body") or "")
            if not text.strip():
                skipped["empty"] += 1
                continue
            doc = {
                "doc_id": f"wos-{art['id']}", "article_id": art["id"], "title": art.get("title", "").strip(),
                "url": art.get("html_url", ""), "category": cat.get("name", ""), "section": sec.get("name", ""),
                "labels": art.get("label_names", []), "updated_at": art.get("updated_at", ""),
                "text": text, "images": images,
            }
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            rows.append(doc)
            if progress:
                progress(len(rows), doc["title"])
            if max_articles and len(rows) >= max_articles:
                break
    with (out_dir / "articles_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "title", "url", "category", "section", "words", "images", "updated_at"])
        for d in rows:
            w.writerow([d["doc_id"], d["title"], d["url"], d["category"], d["section"], len(d["text"].split()),
                        len(d["images"]), d["updated_at"]])
    meta = {"source": base_url, "locale": locale, "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "articles": len(rows), "words": sum(len(d["text"].split()) for d in rows),
            "images": sum(len(d["images"]) for d in rows), "skipped": skipped,
            "filters": {"categories": categories or [], "sections": sections or [], "max_articles": max_articles,
                        "include_outdated": include_outdated, "exclude_labels": exclude_labels or []}}
    (out_dir / "fetch_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
