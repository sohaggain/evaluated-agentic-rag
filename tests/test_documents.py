import io

import pytest
from pypdf import PdfWriter

from agentic_rag.documents import MAX_WORDS, Unreadable, read, split


def test_chunks_keep_their_heading_and_never_cross_one():
    chunks = split(
        "# Guide\nHello there.\n\n## Prices\nA bike costs 5 euros.\n\n## Hours\nOpen all day.\n\n# End\nBye."
    )
    assert [(c.heading, c.body) for c in chunks] == [
        ("Guide", "Hello there."),
        ("Guide > Prices", "A bike costs 5 euros."),
        ("Guide > Hours", "Open all day."),
        ("End", "Bye."),
    ]


def test_long_sections_are_cut_between_sentences_and_overlap_by_one():
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(100))
    chunks = split(text)
    assert all(len(c.body.split()) <= MAX_WORDS for c in chunks)
    assert all(c.body.startswith("Sentence") and c.body.endswith("words.") for c in chunks)
    assert chunks[0].body.split(". ")[-1].rstrip(".") == chunks[1].body.split(". ")[0]
    assert all(f"number {i} " in " ".join(c.body for c in chunks) for i in range(100))


def test_a_sentence_without_end_is_still_cut():
    assert [len(c.body.split()) for c in split("word " * 400)] == [180, 180, 40]


def test_html_loses_scripts_and_keeps_headings():
    page = b"<nav>Menu</nav><h1>Help</h1><script>alert(1)</script><p>Call <b>us</b> today.</p>"
    chunks = split(read("help.html", page))
    assert [(c.heading, c.body) for c in chunks] == [("Help", "Call us today.")]


@pytest.mark.parametrize(
    ("name", "data"),
    [("a.exe", b"MZ"), ("a.txt", b"\xff\xfe\x00"), ("a.md", b"  \n"), ("a.pdf", b"not a pdf")],
)
def test_useless_files_are_refused(name, data):
    with pytest.raises(Unreadable):
        read(name, data)


def test_a_pdf_without_text_asks_for_ocr():
    writer, out = PdfWriter(), io.BytesIO()
    writer.add_blank_page(100, 100)
    writer.write(out)
    with pytest.raises(Unreadable, match="OCR"):
        read("scan.pdf", out.getvalue())
