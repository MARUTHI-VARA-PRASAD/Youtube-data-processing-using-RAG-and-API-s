from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup


@dataclass
class ScrapeResult:
    total_pages: int
    output_file: str
    sources: list[str]
    errors: list[dict]


class WebsiteScraper:
    def __init__(self, output_file: str, max_pages: int, max_depth: int, timeout_seconds: int) -> None:
        self.output_file = Path(output_file)
        self.max_pages = max_pages
        self.max_depth = max_depth
        self.timeout_seconds = timeout_seconds

    def scrape(self, seed_url: str) -> ScrapeResult:
        normalized_seed = self._normalize_url(seed_url)
        if not normalized_seed:
            raise ValueError("A valid seed URL is required.")

        allowed_host = self._host_key(normalized_seed)
        queue: deque[tuple[str, int]] = deque([(normalized_seed, 0)])
        visited: set[str] = set()
        pages: list[dict] = []
        errors: list[dict] = []

        while queue and len(pages) < self.max_pages:
            current_url, depth = queue.popleft()
            if current_url in visited:
                continue
            visited.add(current_url)

            if depth > self.max_depth:
                continue

            try:
                response = requests.get(current_url, timeout=self.timeout_seconds)
                response.raise_for_status()
            except requests.RequestException as exc:
                errors.append({"url": current_url, "error": str(exc)})
                continue

            ctype = (response.headers.get("Content-Type") or "").lower()
            if "text/html" not in ctype:
                continue

            soup = BeautifulSoup(response.text, "html.parser")
            page_text = self._extract_text(soup)
            if not page_text:
                continue

            title = (soup.title.string or "").strip() if soup.title else ""
            pages.append(
                {
                    "url": current_url,
                    "title": title,
                    "depth": depth,
                    "text": page_text,
                }
            )

            if depth == self.max_depth:
                continue

            for link in self._extract_links(current_url, soup):
                if self._host_key(link) != allowed_host:
                    continue
                if link not in visited:
                    queue.append((link, depth + 1))

        self._write_text_corpus(seed_url=normalized_seed, pages=pages)
        return ScrapeResult(
            total_pages=len(pages),
            output_file=str(self.output_file),
            sources=[p["url"] for p in pages],
            errors=errors,
        )

    def _write_text_corpus(self, seed_url: str, pages: list[dict]) -> None:
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"SCRAPED_AT_UTC: {datetime.now(timezone.utc).isoformat()}",
            f"SEED_URL: {seed_url}",
            f"TOTAL_PAGES: {len(pages)}",
            "",
        ]
        for idx, page in enumerate(pages, start=1):
            lines.append(f"=== PAGE {idx} ===")
            lines.append(f"URL: {page.get('url', '')}")
            lines.append(f"TITLE: {page.get('title', '')}")
            lines.append("CONTENT:")
            lines.append(page.get("text", ""))
            lines.append("")
        self.output_file.write_text("\n".join(lines), encoding="utf-8")

    @staticmethod
    def _normalize_url(url: str) -> str:
        url = (url or "").strip()
        if not url:
            return ""
        parsed = urlparse(url)
        if not parsed.scheme:
            parsed = urlparse(f"https://{url}")
        clean = parsed._replace(fragment="", query="")
        return urlunparse(clean).rstrip("/")

    @staticmethod
    def _host_key(url: str) -> str:
        host = urlparse(url).netloc.lower().strip()
        if host.startswith("www."):
            host = host[4:]
        return host

    @staticmethod
    def _extract_links(base_url: str, soup: BeautifulSoup) -> set[str]:
        links = set()
        for tag in soup.find_all("a", href=True):
            href = (tag.get("href") or "").strip()
            if not href or href.startswith("#") or href.startswith("mailto:"):
                continue
            absolute = urljoin(base_url, href)
            parsed = urlparse(absolute)
            if parsed.scheme not in {"http", "https"}:
                continue
            clean = parsed._replace(fragment="", query="")
            links.add(urlunparse(clean).rstrip("/"))
        return links

    @staticmethod
    def _extract_text(soup: BeautifulSoup) -> str:
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        text = re.sub(r"\s+", " ", text).strip()
        return text[:40000]
