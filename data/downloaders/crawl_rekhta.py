"""Polite, resumable crawl of Urdu ghazals and nazms from rekhta.org.

robots.txt (checked 2026-12-23) only disallows ``/home/``, ``/fonts/`` and
``/uploads/``; every page used here is allowed. The crawl is for private
research. It runs in three resumable stages, each caching to
``data/.cache/rekhta_crawl/``:

1. ``index``  - poet index per content type: paginated
   ``/PoetCollection?Info=entitylistbycontenttype&StartsWith=<letter>`` pages,
   giving every poet path (``/poets/<slug>`` or ``/authors/<slug>``) that has
   ghazals or nazms, with Rekhta's own count.
2. ``urls``   - each poet's listing (``/poets/<slug>/<type>``, then its
   ``PoetCollection`` "load more" pages, 50 items each) gives poem URLs.
3. ``poems``  - each poem page embeds the Urdu text as escaped HTML in a hidden
   ``data-hidden`` input; lines are ``<p data-l>`` inside couplet ``<div class=w>``.

Poem URLs already present in the Pranjalya dataset are skipped (pass
``--skip-urls-from``). Output is the standard poetry schema, one file per form:
``data/raw/poetry/rekhta_crawl_{ghazals,nazms}.jsonl``.

Usage::

    python data/downloaders/crawl_rekhta.py index
    python data/downloaders/crawl_rekhta.py urls --workers 3
    python data/downloaders/crawl_rekhta.py poems --workers 3
    python data/downloaders/crawl_rekhta.py export
"""

from __future__ import annotations

import argparse
import gzip
import html
import http.client
import importlib.util
import json
import random
import re
import string
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

_DATA_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_DATA_ROOT))

from common import write_jsonl

_poetry_spec = importlib.util.spec_from_file_location(
    "poetry_common", _DATA_ROOT / "poetry" / "common.py"
)
_poetry = importlib.util.module_from_spec(_poetry_spec)
_poetry_spec.loader.exec_module(_poetry)
to_poem_record = _poetry.to_poem_record

BASE = "https://www.rekhta.org"
TYPES = {"ghazals": "ghazal", "nazms": "nazm"}
USER_AGENT = "Mozilla/5.0 (compatible; urdu-poetry-research-crawler)"
CACHE_DIR = _DATA_ROOT / ".cache" / "rekhta_crawl"
OUTPUT_DIR = _DATA_ROOT / "raw" / "poetry"

_POET_LINK_RE = re.compile(r'href="(/(?:poets|authors)/[^/"?#]+)/(ghazals|nazms)\?lang=ur"')
_POEM_LINK_RE = re.compile(r'href="https://www\.rekhta\.org/(ghazals|nazms)/([^"?#]+)')
_MORE_RE = re.compile(r'data-url="(/PoetCollection\?[^"]*pageNumber=)(\d+)([^"]*)"')
_HIDDEN_RE = re.compile(r'data-hidden="([^"]*class=&#39;pMC&#39;[^"]*)"')
_COUPLET_RE = re.compile(r"<div class='w'[^>]*>([\s\S]*?)</div></div>")
_LINE_RE = re.compile(r"<p data-l='\d+'[^>]*>([\s\S]*?)</p>")
_TAG_RE = re.compile(r"<[^>]+>")


class Fetcher:
    """Rate-limited HTTP GET shared by worker threads, with retry and backoff."""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._next = 0.0
        self.requests = 0

    def _wait_turn(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.min_interval
        time.sleep(max(0.0, start - time.monotonic()))

    def get(self, path: str, retries: int = 5) -> str | None:
        url = path if path.startswith("http") else BASE + path
        for attempt in range(retries):
            self._wait_turn()
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"}
            )
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    self.requests += 1
                    data = resp.read()
                    if resp.headers.get("Content-Encoding") == "gzip":
                        data = gzip.decompress(data)
                    return data.decode("utf-8", errors="replace")
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                backoff = 30 if e.code in (403, 429) else 5
            except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError):
                backoff = 5
            time.sleep(backoff * (2**attempt) + random.random())
        return None


def _append(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:  # torn final line after a kill
                    pass
    return rows


# --- Stage 1: poet index -----------------------------------------------------

def stage_index(fetcher: Fetcher) -> None:
    out = CACHE_DIR / "poets.jsonl"
    done = {(r["type"], r["letter"]) for r in _load(CACHE_DIR / "index_done.jsonl")}
    for ctype in TYPES:
        for letter in string.ascii_lowercase:
            if (ctype, letter) in done:
                continue
            rows, page = [], 1
            while True:
                body = fetcher.get(
                    f"/PoetCollection?lang=3&pageNumber={page}&Info=entitylistbycontenttype"
                    f"&StartsWith={letter}&keyword=&typeID=00000000-0000-0000-0000-000000000000"
                    f"&TypeSlug={ctype}"
                )
                links = set(_POET_LINK_RE.findall(body or ""))
                if not links:
                    break
                rows += [{"type": t, "poet_path": p} for p, t in links if t == ctype]
                page += 1
            _append(out, rows)
            _append(CACHE_DIR / "index_done.jsonl", [{"type": ctype, "letter": letter}])
            print(f"index {ctype} {letter}: {len(rows)} poets", flush=True)


# --- Stage 2: poem URLs per poet --------------------------------------------

def _poet_urls(fetcher: Fetcher, poet_path: str, ctype: str) -> list[str]:
    body = fetcher.get(f"{poet_path}/{ctype}?lang=ur")
    if body is None:
        return []
    urls = {f"{BASE}/{t}/{slug}" for t, slug in _POEM_LINK_RE.findall(body) if t == ctype}
    more = _MORE_RE.search(body)
    if more:
        prefix, page, suffix = more.group(1), int(more.group(2)), more.group(3)
        while True:
            page_body = fetcher.get(html.unescape(f"{prefix}{page}{suffix}"))
            found = {
                f"{BASE}/{t}/{slug}" for t, slug in _POEM_LINK_RE.findall(page_body or "")
                if t == ctype
            }
            if not found - urls:
                break
            urls |= found
            page += 1
    return sorted(urls)


def stage_urls(fetcher: Fetcher, workers: int) -> None:
    poets = {(r["type"], r["poet_path"]) for r in _load(CACHE_DIR / "poets.jsonl")}
    out = CACHE_DIR / "poem_urls.jsonl"
    done_path = CACHE_DIR / "urls_done.jsonl"
    done = {(r["type"], r["poet_path"]) for r in _load(done_path)}
    todo = sorted(poets - done)
    print(f"urls: {len(todo)} poet listings to fetch ({len(done)} done)", flush=True)
    lock = threading.Lock()
    count = [0]

    def work(item: tuple[str, str]) -> None:
        ctype, poet_path = item
        urls = _poet_urls(fetcher, poet_path, ctype)
        with lock:
            _append(out, [{"type": ctype, "poet_path": poet_path, "url": u} for u in urls])
            _append(done_path, [{"type": ctype, "poet_path": poet_path}])
            count[0] += 1
            if count[0] % 100 == 0:
                print(f"urls: {count[0]}/{len(todo)} poets, {fetcher.requests} requests", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))


# --- Stage 3: poem text -----------------------------------------------------

def parse_poem(body: str) -> str:
    """Extract Urdu poem text (one misra per line) from a Rekhta poem page."""
    m = _HIDDEN_RE.search(body)
    if not m:
        return ""
    inner = html.unescape(m.group(1))
    lines = []
    for line_html in _LINE_RE.findall(inner):
        line = html.unescape(_TAG_RE.sub("", line_html))
        line = " ".join(line.split())
        if line:
            lines.append(line)
    return "\n".join(lines)


def _known_urls(paths: list[Path]) -> set[str]:
    """Poem URLs already covered by another source (Pranjalya JSON files)."""
    known: set[str] = set()
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        for items in data.values():
            if isinstance(items, dict):
                known.update(u.split("?")[0] for u in items)
    return known


def stage_poems(fetcher: Fetcher, workers: int, skip_from: list[Path]) -> None:
    rows = _load(CACHE_DIR / "poem_urls.jsonl")
    known = _known_urls(skip_from)
    out = CACHE_DIR / "poems.jsonl"
    done = {r["url"] for r in _load(out)}
    seen: set[str] = set()
    todo = []
    for r in rows:
        if r["url"] in seen or r["url"] in done or r["url"] in known:
            continue
        seen.add(r["url"])
        todo.append(r)
    print(f"poems: {len(todo)} to fetch ({len(done)} done, {len(known)} known from other sources)", flush=True)
    lock = threading.Lock()
    count = [0]

    def work(r: dict) -> None:
        body = fetcher.get(r["url"] + "?lang=ur")
        text = parse_poem(body or "")
        with lock:
            _append(out, [{**r, "text": text, "ok": body is not None}])
            count[0] += 1
            if count[0] % 500 == 0:
                print(f"poems: {count[0]}/{len(todo)}, {fetcher.requests} requests", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))


# --- Stage 4: export --------------------------------------------------------

def iter_records(ctype: str) -> Iterator[dict[str, str]]:
    seen: set[str] = set()
    for r in _load(CACHE_DIR / "poems.jsonl"):
        if r["type"] != ctype or not r.get("text") or r["url"] in seen:
            continue
        seen.add(r["url"])
        poet = r["poet_path"].rsplit("/", 1)[-1]
        yield to_poem_record(poet, r["text"], TYPES[ctype])


def stage_export() -> None:
    for ctype in TYPES:
        out = OUTPUT_DIR / f"rekhta_crawl_{ctype}.jsonl"
        print(f"Wrote {write_jsonl(out, iter_records(ctype))} records to {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["index", "urls", "poems", "export"])
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--min-interval", type=float, default=0.35, help="Seconds between requests, across all workers.")
    parser.add_argument("--skip-urls-from", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    fetcher = Fetcher(args.min_interval)
    if args.stage == "index":
        stage_index(fetcher)
    elif args.stage == "urls":
        stage_urls(fetcher, args.workers)
    elif args.stage == "poems":
        stage_poems(fetcher, args.workers, args.skip_urls_from)
    else:
        stage_export()


if __name__ == "__main__":
    main()
