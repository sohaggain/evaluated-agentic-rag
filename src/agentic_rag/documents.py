"""Turns a file into chunks that keep their headings."""

import io
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import PurePath

MAX_WORDS = 180
SENTENCE = re.compile(r"(?<=[.!?।])\s+(?=[\"'“(\w])")


class Unreadable(ValueError):
    """The file has no text that can be used."""


@dataclass(frozen=True)
class Chunk:
    heading: str
    body: str


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE.split(text) if s.strip()]


class _Html(HTMLParser):
    """Keeps headings as Markdown, and drops scripts, styles and navigation."""

    SKIP = frozenset({"script", "style", "nav", "template", "noscript", "svg"})
    BLOCK = frozenset({"p", "div", "li", "tr", "section", "article", "br", "table", "ul", "ol", "pre", "blockquote"})

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP:
            self.skipping += 1
        elif re.fullmatch("h[1-6]", tag):
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in self.BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP:
            self.skipping = max(0, self.skipping - 1)
        elif re.fullmatch("h[1-6]", tag):
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if not self.skipping:
            self.parts.append(re.sub(r"\s+", " ", data))


def read(name: str, data: bytes) -> str:
    """The text of a .md, .txt, .html or .pdf file."""
    kind = PurePath(name).suffix.lower()
    if kind == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PyPdfError

        try:
            text = "\n\n".join(page.extract_text() for page in PdfReader(io.BytesIO(data)).pages)
        except (PyPdfError, ValueError, KeyError) as exc:
            raise Unreadable(f"{name}: not a readable PDF") from exc
    elif kind in {".md", ".txt", ".html", ".htm"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise Unreadable(f"{name}: not UTF-8 text") from exc
        if kind in {".html", ".htm"}:
            parser = _Html()
            parser.feed(text)
            text = "".join(parser.parts)
    else:
        raise Unreadable(f"{name}: only .md, .txt, .html and .pdf are supported")
    text = text.replace("\x00", "")
    if not text.strip():
        raise Unreadable(f"{name}: no text found. A scanned PDF needs OCR first")
    return text


def split(text: str) -> list[Chunk]:
    """Chunks of up to MAX_WORDS. A chunk never crosses a heading; long sections repeat their last sentence."""
    chunks: list[Chunk] = []
    path: list[tuple[int, str]] = []
    section: list[str] = []

    def close() -> None:
        heading = " > ".join(title for _, title in path)
        current: list[str] = []
        size = 0
        for piece in section:
            words = len(piece.split())
            if current and size + words > MAX_WORDS:
                chunks.append(Chunk(heading, " ".join(current)))
                current = current[-1:] if len(current[-1].split()) < MAX_WORDS // 4 else []
                size = sum(len(p.split()) for p in current)
            current.append(piece)
            size += words
        if current:
            chunks.append(Chunk(heading, " ".join(current)))
        section.clear()

    for block in re.split(r"\n\s*\n|\n(?=#{1,6} )|(?<=\n)(?=[-*] )", text):
        block = block.strip()
        title = re.match(r"(#{1,6}) +(.+)", block)
        if title:
            close()
            level = len(title[1])
            path[:] = [p for p in path if p[0] < level] + [(level, title[2].strip(" #"))]
            block = block[title.end() :].strip()
        for sentence in sentences(" ".join(block.split())):
            words = sentence.split()
            section.extend(" ".join(words[i : i + MAX_WORDS]) for i in range(0, len(words), MAX_WORDS))
    close()
    return chunks
