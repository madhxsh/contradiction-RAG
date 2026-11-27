"""PDF loading tests. Needs `pypdf`; PDF generation needs `reportlab` (tests skip without them).

Run with `python test_pdf.py` (or pytest).
"""
import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from crag import ContradictionRAG, load_corpus, split_sentences, tokenize


def _need():
    try:
        import pypdf  # noqa: F401
        import reportlab  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("pypdf / reportlab not installed")


def _make_pdf(path, pages):
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path))
    for lines in pages:
        y = 800
        for ln in lines:
            c.drawString(50, y, ln)
            y -= 16
        c.showPage()
    c.save()


OLD = [
    "Government College of Engineering",
    "Date: 10 January 2024",
    "Students must maintain at least 75% attendance to appear for the",
    "semester examinations. The examination fee is Rs. 1,200 per semester.",
    "Page 1 of 1",
]
NEW = [
    "Government College of Engineering",
    "Students must maintain at least 65% attendance to appear for the",
    "semester examinations. The examination fee is Rs. 1,500 per semester.",
    "Page 1 of 1",
]


def _college_dir():
    d = Path(tempfile.mkdtemp())
    _make_pdf(d / "circular_a.pdf", [OLD])                    # date from the "Date:" line
    _make_pdf(d / "exam_circular_2024-09-05.pdf", [NEW])      # date from the file name
    return d


# ---- text handling (no PDF libraries needed) -------------------------------------------------

def test_abbreviations_do_not_split_sentences():
    s = split_sentences("The fee is Rs. 1500 per semester. Contact Dr. Rao for details.")
    assert s == ["The fee is Rs. 1500 per semester.", "Contact Dr. Rao for details."]


def test_reflow_joins_wrapped_lines_but_keeps_list_items():
    s = split_sentences("Students must keep at least 75%\nattendance every semester.\n"
                        "1. Bring ID card\n2. Bring hall ticket")
    assert s[0] == "Students must keep at least 75% attendance every semester."
    assert s[1:] == ["Bring ID card", "Bring hall ticket"]           # list numbers dropped


def test_indian_and_western_number_grouping():
    assert "120000" in tokenize("Fees are Rs. 1,20,000 a year")
    assert "85000" in tokenize("Fees are 85,000") and "1000000" in tokenize("1,000,000")
    assert tokenize("Sections 5,10,15") == ["section", "5", "10", "15"] or \
        tokenize("Sections 5,10,15") == ["sections", "5", "10", "15"]


# ---- real PDFs --------------------------------------------------------------------------------

def test_pdf_text_dates_pages_and_noise_removal():
    _need()
    ps = load_corpus(_college_dir())
    assert {p.doc_id for p in ps} == {"circular_a", "exam_circular_2024-09-05"}
    assert {p.date for p in ps if p.doc_id == "circular_a"} == {date(2024, 1, 10)}
    assert {p.date for p in ps if p.doc_id.startswith("exam")} == {date(2024, 9, 5)}
    assert all(p.page == 1 for p in ps)
    assert not any("Page 1 of 1" in p.text for p in ps)               # footer removed
    assert any(p.text == "Students must maintain at least 75% attendance to appear for the "
                         "semester examinations." for p in ps)         # wrapped line rejoined
    assert any("Rs. 1,200" in p.text and p.text.endswith("semester.") for p in ps)


def test_pdf_conflicts_are_found_and_newer_circular_wins():
    _need()
    rag = ContradictionRAG(load_corpus(_college_dir()))
    r = rag.ask("What attendance is required for semester examinations?")
    d = r.disputes[0]
    assert d.top.doc_id == "exam_circular_2024-09-05" and "65%" in d.top.text and d.resolved
    assert [o.doc_id for o, _ in d.dissent] == ["circular_a"]
    out = rag.render(r)
    assert "p.1" in out and "75%" in out

    r = rag.ask("What is the examination fee per semester?")
    assert "1,500" in r.disputes[0].top.text


def test_meta_json_sets_source_date_and_reliability():
    _need()
    d = _college_dir()
    (d / "meta.json").write_text(json.dumps({
        "circular_a.pdf": {"source": "notice board", "reliability": 0.2, "date": "2023-12-01"},
        "exam_circular_2024-09-05.pdf": {"source": "registrar", "reliability": 0.9},
    }))
    ps = load_corpus(d)                                   # meta.json inside a folder
    a = next(p for p in ps if p.doc_id == "circular_a")
    assert (a.source, a.reliability, a.date) == ("notice board", 0.2, date(2023, 12, 1))
    assert next(p for p in ps if p.doc_id.startswith("exam")).reliability == 0.9
    # meta.json passed alongside explicit file paths (this is how the web upload works)
    ps2 = load_corpus([str(d / "circular_a.pdf"), str(d / "meta.json")])
    assert ps2[0].reliability == 0.2


def test_scanned_pdf_gives_clear_error():
    _need()
    d = Path(tempfile.mkdtemp())
    _make_pdf(d / "scan.pdf", [[]])
    try:
        load_corpus(d / "scan.pdf")
        assert False, "should have raised"
    except ValueError as e:
        assert "no selectable text" in str(e) and "OCR" in str(e)


def test_corrupt_and_unsupported_files_give_clear_errors():
    _need()
    d = Path(tempfile.mkdtemp())
    (d / "bad.pdf").write_bytes(b"this is not a pdf")
    (d / "x.docx").write_bytes(b"x")
    for path, needle in ((d / "bad.pdf", "Could not read"), (d / "x.docx", "Unsupported")):
        try:
            load_corpus(path)
            assert False, "should have raised"
        except ValueError as e:
            assert needle in str(e)


def test_multi_page_pdf_repeated_header_removed():
    _need()
    d = Path(tempfile.mkdtemp())
    pages = [["GOVERNMENT COLLEGE HEADER", f"Hostel rule number {i} applies to all residents.",
              f"Page {i} of 3"] for i in range(1, 4)]
    _make_pdf(d / "hostel.pdf", pages)
    ps = load_corpus(d / "hostel.pdf")
    assert [p.page for p in ps] == [1, 2, 3]
    assert not any("HEADER" in p.text for p in ps)


def test_repeated_course_label_is_preserved_and_paired_with_fee():
    _need()
    d = Path(tempfile.mkdtemp())
    pages = [
        ["COLLEGE FEES HEADER", "PG Fees Structure", "Course", "Fees", "MBA",
         "Rs. 1,00,000 / Semester", "Repeated Footer"],
        ["COLLEGE FEES HEADER", "Course Fees", "MBA",
         "Fees ranges from Rs 35,000 to Rs 65,000 per semester", "Repeated Footer"],
        ["COLLEGE FEES HEADER", "2025-2026 Admission", "MBA",
         "Fees ranges from Rs 28,000 to Rs 75,000 per semester", "Repeated Footer"],
    ]
    _make_pdf(d / "fees.pdf", pages)
    ps = load_corpus(d / "fees.pdf")

    assert any(p.page == 1 and "MBA: Rs. 1,00,000 / Semester" in p.text for p in ps)
    assert any(p.page == 2 and "MBA: Fees ranges from Rs 35,000 to Rs 65,000" in p.text
               for p in ps)
    assert all("COLLEGE FEES HEADER" not in p.text and "Repeated Footer" not in p.text
               for p in ps)
    result = ContradictionRAG(ps).ask("MBA fees per semester")
    assert {p.page for p, _ in result.hits if "MBA" in p.text} == {1, 2, 3}


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    done = 0
    for t in tests:
        try:
            t()
            print("ok  ", t.__name__)
            done += 1
        except unittest.SkipTest as e:
            print("skip", t.__name__, f"({e})")
    print(f"{done} passed, {len(tests) - done} skipped")
