"""Build the RAG knowledge base: download -> extract -> clean -> chunk -> embed -> FAISS.

Outputs (committed so the deployed app needs no rebuild):
    knowledge_base/index/chunks.jsonl   text + title + url + section reference
    knowledge_base/index/faiss.index    inner-product index over normalised embeddings
    knowledge_base/index/manifest.json  sources, counts, embedding model, build time
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import requests

from core import config
from knowledge_base.safety import scan_for_instructions
from pipelines.logging_utils import get_logger

log = get_logger(__name__)

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_CHARS = 900
OVERLAP_CHARS = 150
SOURCES_FILE = config.KB_DIR / "sources.json"
UA = {"User-Agent": "aircraft-health-ai-assistant/1.0 (educational project)"}


# ---------------------------------------------------------------- extraction
class _MainText(HTMLParser):
    """Collect headings/paragraph text inside <main> (falls back to <body>)."""

    BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "td", "th", "figcaption"}
    SKIP = {"script", "style", "nav", "header", "footer", "noscript", "form", "button", "svg"}

    def __init__(self):
        super().__init__()
        self.in_main = 0
        self.skip = 0
        self.blocks: list[tuple[str, str]] = []
        self._tag = None
        self._buf: list[str] = []
        self.saw_main = False

    def handle_starttag(self, tag, attrs):
        if tag == "main":
            self.in_main += 1
            self.saw_main = True
        if tag in self.SKIP:
            self.skip += 1
        if tag in self.BLOCK:
            self._flush()
            self._tag = tag

    def handle_endtag(self, tag):
        if tag in self.BLOCK:
            self._flush()
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        if tag == "main" and self.in_main:
            self.in_main -= 1

    def handle_data(self, data):
        if self.skip == 0 and self._tag and (self.in_main or not self.saw_main):
            self._buf.append(data)

    def _flush(self):
        if self._tag and self._buf:
            text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            if text:
                self.blocks.append((self._tag, text))
        self._buf, self._tag = [], None


def extract_html(html: str) -> list[dict]:
    p = _MainText()
    p.feed(html)
    p._flush()
    sections, heading = [], "Introduction"
    for tag, text in p.blocks:
        if tag in {"h1", "h2", "h3", "h4"}:
            heading = text[:120]
            continue
        if len(text) < 25:
            continue
        sections.append({"section": heading, "text": text})
    return sections


_HEADING = re.compile(r"^(?:[IVX]+\.|\d+(?:\.\d+)*\.?|[A-Z]\.)\s+[A-Z][^\n]{2,80}$")


def extract_pdf(path: Path) -> list[dict]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    out, heading = [], ""
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:  # damaged page; skip rather than fail the build
            continue
        for line in text.splitlines():
            ls = line.strip()
            if _HEADING.match(ls) and len(ls) < 90:
                heading = ls
        out.append({"section": f"p. {i}" + (f" - {heading}" if heading else ""), "text": text})
    return out


def extract_text_file(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix == ".md":
        sections, heading, buf = [], "Overview", []
        for line in text.splitlines():
            if line.startswith("#"):
                if buf:
                    sections.append({"section": heading, "text": "\n".join(buf)})
                heading, buf = line.lstrip("# ").strip(), []
            else:
                buf.append(line)
        if buf:
            sections.append({"section": heading, "text": "\n".join(buf)})
        return sections
    return [{"section": "readme", "text": text}]


# ---------------------------------------------------------------- cleaning / chunking
def clean(text: str) -> str:
    text = text.replace("­", "").replace("�", "'")
    text = re.sub(r"-\n(?=[a-z])", "", text)          # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n\n", text)
    text = re.sub(r"(?<![.\n:])\n(?!\n)", " ", text)  # join wrapped lines
    return text.strip()


def chunk(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    text = clean(text)
    if len(text) <= size:
        return [text] if len(text) >= 80 else []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    chunks, cur = [], ""
    for s in sentences:
        if len(cur) + len(s) + 1 > size and cur:
            chunks.append(cur.strip())
            cur = cur[-overlap:] + " " + s
        else:
            cur = f"{cur} {s}" if cur else s
    if len(cur.strip()) >= 80:
        chunks.append(cur.strip())
    return chunks


# ---------------------------------------------------------------- build
def _fetch(src: dict) -> Path | str | None:
    config.KB_RAW_DIR.mkdir(parents=True, exist_ok=True)
    if src["type"] in {"local", "local_raw"}:
        p = config.ROOT / src["path"]
        return p if p.exists() else None
    ext = ".pdf" if src["type"] == "pdf" else ".html"
    dest = config.KB_RAW_DIR / f"{src['id']}{ext}"
    if not dest.exists():
        log.info("Fetching %s", src["url"])
        r = requests.get(src["url"], timeout=90, headers=UA)
        r.raise_for_status()
        dest.write_bytes(r.content)
    return dest


def collect_chunks(sources: list[dict]) -> tuple[list[dict], list[dict]]:
    chunks, status = [], []
    for src in sources:
        try:
            path = _fetch(src)
            if path is None:
                raise FileNotFoundError(src.get("path"))
            if src["type"] == "pdf":
                sections = extract_pdf(Path(path))
            elif src["type"] == "html":
                sections = extract_html(Path(path).read_text(encoding="utf-8", errors="replace"))
            else:
                sections = extract_text_file(Path(path))
            n = 0
            for sec in sections:
                for txt in chunk(sec["text"]):
                    flags = scan_for_instructions(txt)
                    chunks.append({
                        "chunk_id": hashlib.sha1(f"{src['id']}|{sec['section']}|{txt}".encode()).hexdigest()[:12],
                        "source_id": src["id"], "title": src["title"], "url": src["url"],
                        "publisher": src["publisher"], "category": src["category"],
                        "section": sec["section"], "text": txt, "injection_flags": flags,
                    })
                    n += 1
            status.append({"id": src["id"], "ok": True, "chunks": n})
        except Exception as exc:  # unavailable source: document and continue
            log.warning("Source %s unavailable: %s", src["id"], exc)
            status.append({"id": src["id"], "ok": False, "error": str(exc)[:200]})
    return chunks, status


def embed(texts: list[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL, device="cpu")
    vec = model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    return np.asarray(vec, dtype="float32")


def build() -> dict:
    import faiss

    sources = json.loads(SOURCES_FILE.read_text())
    chunks, status = collect_chunks(sources)
    if not chunks:
        raise RuntimeError("no knowledge base chunks could be built")
    vecs = embed([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    config.KB_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.KB_INDEX_DIR / "faiss.index"))
    with open(config.KB_INDEX_DIR / "chunks.jsonl", "w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    manifest = {
        "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embedding_model": EMBED_MODEL, "dimension": int(vecs.shape[1]),
        "n_chunks": len(chunks), "sources": status,
        "flagged_chunks": sum(1 for c in chunks if c["injection_flags"]),
    }
    (config.KB_INDEX_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("Knowledge base built: %d chunks from %d sources", len(chunks), sum(s["ok"] for s in status))
    return manifest


if __name__ == "__main__":
    print(json.dumps(build(), indent=2))
