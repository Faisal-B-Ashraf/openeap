"""The draft EAP as a Word file: what Word would cut off, break or lose without a word."""
import errno
import re
import zipfile
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Inches
from PIL import Image

from openeap import computer, mistakes, plain
from openeap.eap import build, flowchart, word_file, words
from openeap.plain import outside

FOOT = "Lake Needwood Dam (MD00046)  |  Emergency Action Plan  |  Revision 0, draft of 2026-12-25"


@pytest.fixture
def picture(tmp_path):
    def make(name, wide, high):
        Image.new("RGB", (wide, high), "white").save(tmp_path / name)
        return tmp_path / name

    return make


@pytest.fixture
def written(tmp_path):
    def make(*parts):
        return Document(str(word_file.write([(n, b, i > 0) for i, (n, b) in enumerate(parts)], tmp_path / "EAP_draft.docx", "Emergency Action Plan\nLake Needwood Dam", "DRAFT", [["Dam", "Lake Needwood Dam"]], FOOT, "J. Doe")))

    return make


def pages_of(doc):
    """The sections of the file, each with the pictures in it: (section, [(paragraph, width, height)])."""
    out, now = [], []
    for e in doc.element.body.iterchildren():
        for x in e.iter(qn("wp:extent")):
            now.append((e, x.get("cx"), x.get("cy")))
        if e.tag == qn("w:sectPr") or e.find(f"{qn('w:pPr')}/{qn('w:sectPr')}") is not None:
            out.append(now)
            now = []
    return list(zip(doc.sections, out, strict=True))


def test_a_map_sheet_fits_its_page_with_the_words_below_it(written, picture):
    """Word cuts off what is higher than the page: the first drafts lost the title block of every 11 x 17 sheet, and its caption stood alone on the next page."""
    sheets = [("img", picture(f"s{i}.jpg", 1100, 1700), f"Sheet {i}") for i in (1, 2)]
    doc = written(("1. Notification Flowcharts", [("p", "Call in the order shown."), ("img", picture("c.png", 1300, 1000), "Emergency Level 3")]), ("7. Inundation Maps", [("p", "The limits."), *sheets, ("p", "Critical locations.")]))
    seen = 0
    for section, pictures in pages_of(doc):
        room = section.page_height - section.top_margin - section.bottom_margin
        for p, wide, high in pictures:
            assert int(wide) <= section.page_width - section.left_margin - section.right_margin and int(high) <= room - Inches(0.4), "the picture and the line below it"
            assert p.find(f"{qn('w:pPr')}/{qn('w:keepNext')}") is not None
            seen += 1
    assert seen == 3
    large = [p for _, pics in pages_of(doc) for p, w, h in pics if int(h) > 1.2 * int(w)]
    assert [p.find(f"{qn('w:pPr')}/{qn('w:pageBreakBefore')}") is not None for p in large] == [False, True]  # the first begins a section of its own, the second only a page
    assert not doc.element.body.findall(f".//{qn('w:br')}[@{qn('w:type')}='page']")[1:], "a page break of its own leaves an empty page behind a full one"
    assert doc.sections[-1].left_margin == Inches(1)


def test_every_page_says_which_draft_it_belongs_to(written, picture):
    doc = written(("7. Inundation Maps", [("img", picture("s.jpg", 1100, 1700), "Sheet 1"), ("p", "After it.")]))
    assert len(doc.sections) == 3
    for s in doc.sections:
        assert s.footer.paragraphs[0].text.startswith(FOOT)
        assert [e.text.strip() for e in s.footer._element.iter(qn("w:instrText"))] == ["PAGE", "NUMPAGES"]


def test_the_contents_lead_to_every_heading_and_map(written, picture):
    doc = written(("1. Notification Flowcharts", [("img", picture("c.png", 1300, 1000), "Emergency Level 3")]), ("8. Appendices", [("h3", "Appendix A"), ("p", "x"), ("h3", "Appendix B"), ("p", "y")]))
    names = {e.get(qn("w:name")): "".join(t.text for t in e.getparent().iter(qn("w:t"))) for e in doc.element.body.iter(qn("w:bookmarkStart"))}
    links = [(e.get(qn("w:anchor")), "".join(t.text for t in e.iter(qn("w:t")))) for e in doc.element.body.iter(qn("w:hyperlink")) if e.get(qn("w:anchor"))]
    assert [t for _, t in links] == ["1. Notification Flowcharts", "Emergency Level 3", "8. Appendices", "Appendix A", "Appendix B"]
    assert all(names[a] == t for a, t in links)
    assert [e.text.strip().split()[0] for e in doc.element.body.iter(qn("w:instrText"))] == ["TOC"]


def test_a_column_is_as_wide_as_its_longest_word():
    rows = [["Condition", "Level 1", "Why"], ["Reservoir level / spillway flow", "Flow in the emergency spillway (pool above 51.9 ft)", "extraordinarily " * 12]]
    for total in (4.0, 6.5):
        got = word_file.widths(rows, total, 9.0)
        assert sum(got) == pytest.approx(total)
        for j, w in enumerate(got):
            assert w >= max(len(x) for r in rows for x in r[j].split()) * word_file.LETTER * 9.0
    assert max(word_file.widths(rows, 6.5, 9.0)) == word_file.widths(rows, 6.5, 9.0)[2]  # the long text gets the rest of the page
    a, b = word_file.widths([["Sign-off", "Finding"], ["", "word " * 200]], 6.5, 9.0)
    assert a > len("Sign-off") * word_file.LETTER * 9.0  # not broken at its hyphen


def test_tables_repeat_their_head_and_forms_have_room_to_write(written):
    doc = written(("8. Appendices", [("table", ["Fact", "Value"], [[f"Fact {i}", f"{i}.5 ft"] for i in range(60)]), ("form", ["Place", "Posted by", "Date"], [["", "", ""]] * 3), ("table", ["Input", "Source"], [["Dam height", "x " * 40]])]))
    facts, form, sources = doc.tables[1:]
    assert all(t.rows[0]._tr.trPr.find(qn("w:tblHeader")) is not None for t in (facts, form, sources))
    assert all(r._tr.trPr.find(qn("w:cantSplit")) is not None for t in (facts, form, sources) for r in t.rows)
    assert all(r.height >= Inches(0.3) for r in form.rows[1:]) and form.rows[0].height is None
    assert min(form.columns[0].width, form.columns[1].width) > Inches(2) and Inches(0.8) < form.columns[2].width < Inches(1.6)
    assert sum(c.width for c in facts.columns) < Inches(3.6) < sum(c.width for c in form.columns)  # a small table is not stretched over the page
    assert facts.rows[1].cells[1].paragraphs[0].alignment is not None and facts.rows[1].cells[0].paragraphs[0].alignment is None  # numbers stand at the right
    dry = written(("8", [("table", ["Place", "Arrival (h:mm)", "Remark"], [["Mill Rd", "-", ""], ["Elm St", "-", ""]])])).tables[-1].rows[1].cells
    assert [c.paragraphs[0].alignment is not None for c in dry] == [False, True, False]  # so do the dashes of a flood that arrives nowhere


def test_web_addresses_are_shown_by_their_host_and_lead_to_the_page(written):
    doc = written(("Appendix E", [("table", ["Fact", "Source"], [["Dam height", "USACE National Inventory of Dams (https://nid.sec.usace.army.mil/api/dams/MD00046/inventory)"]])]))
    assert doc.tables[1].rows[1].cells[1].text == "USACE National Inventory of Dams (nid.sec.usace.army.mil)"
    assert "https://nid.sec.usace.army.mil/api/dams/MD00046/inventory" in [r.target_ref for r in doc.part.rels.values() if r.is_external]


# ------------------------------------------------------------------ what somebody wrote into the last draft


def run_in(folder, blocks=(("p", "The draft."),)):
    return SimpleNamespace(outdir=folder, project=SimpleNamespace(dam=SimpleNamespace(name="Lake Needwood Dam", nid_id="MD00046", river="Rock Creek", county="Montgomery", state="Maryland", latitude=39.114, longitude=-77.1295, owner=None,
                                                                                      hazard_class=SimpleNamespace(value="High")), project=SimpleNamespace(prepared_by="J. Doe", pe_of_record=None))), {"purpose": list(blocks)}


def test_what_somebody_wrote_into_the_draft_is_kept(tmp_path):
    """The first versions wrote the next draft over it."""
    first, said = build.write_draft(*run_in(tmp_path))
    assert first.name == "EAP_draft.docx" and said == "" and not word_file.changed(first)
    assert build.write_draft(*run_in(tmp_path)) == (first, "") and len(list(tmp_path.glob("*.docx"))) == 1  # nobody touched it
    mine = Document(str(first))
    mine.add_paragraph("Gate valve sticks: use the wheel in the shed.")
    mine.core_properties.revision, mine.core_properties.last_modified_by = 2, "Jane Doe"
    mine.save(str(first))
    again, said = build.write_draft(*run_in(tmp_path))
    kept, = tmp_path.glob("EAP_draft_changed_*.docx")
    assert kept.name in said and "sticks" in Document(str(kept)).paragraphs[-1].text and again == first and not word_file.changed(first)


def test_a_draft_of_an_older_openeap_is_not_taken_for_a_changed_one(tmp_path):
    f = tmp_path / "EAP_draft.docx"
    assert not word_file.changed(f)
    Document().save(str(f))
    assert not word_file.changed(f)
    d = Document(str(f))
    d.core_properties.modified = d.core_properties.modified.replace(year=2026)  # Word that is told to leave out names writes none, but its date
    d.save(str(f))
    assert word_file.changed(f)
    f.write_text("no Word file")
    assert word_file.changed(f)


def test_a_draft_that_is_open_in_word_does_not_stop_the_run(tmp_path, monkeypatch):
    first, _ = build.write_draft(*run_in(tmp_path))
    before, real = first.read_bytes(), word_file.whole

    def held(path, write):
        if path.name == "EAP_draft.docx":
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        real(path, write)

    monkeypatch.setattr(word_file, "whole", held)
    new, said = build.write_draft(*run_in(tmp_path))
    assert re.fullmatch(r"EAP_draft_\d{4}-\d\d-\d\d_\d{4}\.docx", new.name) and new.exists() and first.read_bytes() == before
    assert "open, probably Word" in said and new.name in said


@pytest.mark.parametrize("e,says", [
    (PermissionError(errno.EACCES, "Permission denied", "C:/Dams/out/profiles.csv"), "Another program has profiles.csv open, probably Excel. Close it and run again."),
    (PermissionError(errno.EACCES, "Permission denied", "C:/Dams/out/maps/inundation_maps.pdf"), "probably a PDF reader"),
    (OSError(errno.ENOSPC, "No space left on device", "/home/x/out/openeap.hdf"), "The disk is full, so openeap.hdf could not be written. Make room on it and run again."),
    (OSError("Unable to synchronously write (file write failed: errno = 28, error message = 'No space left on device')"), "The disk is full. Make room"),
    (OSError(errno.ENAMETOOLONG, "File name too long", "/home/x/" + "a" * 300), "is too long for this computer"),
    (MemoryError(), "needs more memory than this computer has free"),
])
def test_what_stands_in_the_way_on_the_computer_is_no_mistake_of_openeap(e, says, tmp_path, monkeypatch):
    """A file open in Excel, or a full disk, was called a mistake of OpenEAP's own, with the wish to report it."""
    monkeypatch.setenv("OPENEAP_HOME", str(tmp_path))
    monkeypatch.delenv("OPENEAP_DEBUG", raising=False)
    said = mistakes.own(e, "openeap run")
    assert says in said and "mistake" not in said and not (tmp_path / "error.txt").exists()


def test_the_program_that_has_a_file_open_is_named(monkeypatch):
    """Windows knows it. Before, OpenEAP could only guess from the end of the file's name."""
    e = PermissionError(errno.EACCES, "Permission denied", "C:/Dams/out/profiles.csv")
    for has, says in ((["LibreOffice Calc"], "LibreOffice Calc has profiles.csv open. Close it there and run again."), (["A", "B"], "A and B have profiles.csv open. Close it there and run again.")):
        monkeypatch.setattr(plain, "who_has", lambda path, has=has: has)
        assert outside(e) == says


def test_a_disk_without_room_is_told_whatever_the_error_says(tmp_path, monkeypatch):
    """Two whole trials broke off on a full disk. What wrote the map said "Write failed", and what read HEC-RAS's results "Unable to synchronously open object". OpenEAP called both a mistake of its own."""
    monkeypatch.setenv("OPENEAP_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OPENEAP_DEBUG", raising=False)
    (tmp_path / "dams").mkdir()
    free = {tmp_path: 40e9, tmp_path / "dams": 12.4e6}
    monkeypatch.setattr(computer.shutil, "disk_usage", lambda p: SimpleNamespace(free=free.get(Path(p), 40e9)))
    monkeypatch.setattr(mistakes.sys, "argv", ["openeap", "run", "--through", "eap"])
    e = KeyError("Unable to synchronously open object (len not positive after adjustment for EOA)")
    assert "a mistake of its own" in mistakes.own(e, "openeap run")  # the project's disk is not known, and this one has room
    said = mistakes.own(e, "page 2", tmp_path / "dams" / "gone" / "project.yaml")
    assert said.startswith(f"The disk with {tmp_path / 'dams'} is full: 12 MB of it are free. ") and "len not positive" in said and "Make room on that disk and run again" in said and "mistake" not in said
    monkeypatch.setattr(mistakes.sys, "argv", ["openeap", "run", str(tmp_path / "dams" / "project.yaml")])
    assert mistakes.own(e, "openeap run") == said


def test_the_fullest_disk_counts_and_one_that_is_gone_does_not(tmp_path, monkeypatch):
    def usage(p):
        if Path(p) == tmp_path / "gone":
            raise OSError("The device is not ready")
        return SimpleNamespace(free=1e9 if Path(p) == tmp_path else 5e9)

    (tmp_path / "gone").mkdir()
    monkeypatch.setattr(computer.shutil, "disk_usage", usage)
    monkeypatch.chdir(tmp_path / "gone")
    assert computer.room(tmp_path / "gone") == (5000.0, Path(computer.tempfile.gettempdir()))
    assert computer.room(tmp_path / "gone", tmp_path / "a" / "b" / "c.yaml", "no\0path") == (1000.0, tmp_path) and computer.full(tmp_path) == ""


def test_other_errors_stay_mistakes_of_openeap(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEAP_HOME", str(tmp_path))
    monkeypatch.delenv("OPENEAP_DEBUG", raising=False)
    assert outside(ValueError("x")) is None and outside(FileNotFoundError(errno.ENOENT, "No such file", "a.txt")) is None
    assert "a mistake of its own" in mistakes.own(ValueError("x"), "openeap run") and (tmp_path / "error.txt").exists()


# ------------------------------------------------------------------ the flowcharts and the words


def person(role, phone="301-555-0100", notifies=(), levels=(1, 2, 3), **k):
    return SimpleNamespace(role=role, phone=phone, notifies=list(notifies), levels=list(levels), organization=k.get("organization", ""), name=k.get("name", ""), alt_phone=k.get("alt_phone"))


def drawn(monkeypatch, tmp_path, *people, level=3):
    """The texts of the chart: (text, size in points, x, y from the top)."""
    said = []
    monkeypatch.setattr(flowchart.plt, "close", lambda fig: said.extend((t.get_text().replace(flowchart.NO_BREAK, " "), t.get_fontsize(), *t.get_position()) for t in fig.axes[0].texts))
    flowchart.draw(people, level, tmp_path / "c.png", "Lake Needwood Dam")
    monkeypatch.undo()
    flowchart.plt.close("all")
    return said


def test_the_flowchart_gives_the_order_of_the_calls_and_numbers_to_read(tmp_path, monkeypatch):
    people = [person("Dam Owner", notifies=["911 Dispatch", "State Dam Safety"]), person("911 Dispatch", "911", ["County"]), person("State Dam Safety", "410-555-0102", ["County"], alt_phone="410-555-0199"), person("County", None)]
    said = drawn(monkeypatch, tmp_path, *people)
    at = {t: (x, y) for t, _, x, y in said}
    assert at["Dam Owner"][0] < at["911 Dispatch"][0] == at["State Dam Safety"][0] < at["County"][0] and at["911 Dispatch"][1] < at["State Dam Safety"][1]  # from left to right, and the first to call on top
    assert [t for t, *_ in said if t in ("1", "2", "3")] == ["1", "2", "1"]
    assert {"or 410-555-0199", "PHONE MISSING", "Also calls County"} <= set(at)
    sizes = {t: s for t, s, *_ in said}
    assert sizes["301-555-0100"] >= 12 and min(sizes.values()) >= 8  # points on paper: the picture is as wide as the text of the page
    with Image.open(tmp_path / "c.png") as im:
        assert im.width / 200 == pytest.approx(word_file.PAGE[0] - 2 * word_file.MARGIN, abs=0.01)


def test_only_those_who_are_called_at_a_level_stand_on_its_chart(tmp_path, monkeypatch):
    people = [person("Dam Owner", notifies=["911 Dispatch", "County"]), person("911 Dispatch", "911", levels=[3]), person("County", "301-555-0101")]
    assert not {"911 Dispatch"} & {t for t, *_ in drawn(monkeypatch, tmp_path, *people, level=1)} and "911 Dispatch" in {t for t, *_ in drawn(monkeypatch, tmp_path, *people)}


def test_an_empty_flowchart_says_why_it_is_empty(tmp_path, monkeypatch):
    """The first draft on a PC had three charts with a title and a colored bar, and nothing under them."""
    said = lambda *people: [t for t, *_ in drawn(monkeypatch, tmp_path, *people, level=1)]  # noqa: E731
    assert said()[-1] == "Nobody to call has been entered yet (Guided setup, Notification contacts)." and said(person("911 Dispatch", "911", levels=[3]))[-1] == "Nobody on the list of contacts is called at this level."
    assert not any("Nobody" in t for t in said(person("Dam Owner")))


def test_everyone_with_a_part_signs_the_plan():
    p = SimpleNamespace(dam=SimpleNamespace(owner="Water District"), project=SimpleNamespace(pe_of_record=None), contacts=[person("Dam Owner / Operator"), person("911 Emergency Dispatch"), person("County Emergency Management", organization="Montgomery County", name="J. Smith")])
    head, rows = words.signatures(p)[1][1:]
    assert head[-2:] == ["Signature", "Date"] and [r[:2] for r in rows] == [["Dam owner", "Water District"], ["Professional Engineer of record", ""], ["County Emergency Management", "Montgomery County J. Smith"]]
    p.dam.owner = "CATTARAUGUS COUNTY;Cattaraugus County; Conewango Watershed Commission"  # New York: one field of the inventory, and one line to sign
    assert [r[:2] for r in words.signatures(p)[1][2]][:2] == [["Dam owner", "Cattaraugus County"], ["Dam owner", "Conewango Watershed Commission"]]
    p.dam.owner = None
    assert words.signatures(p)[1][2][0][:2] == ["Dam owner", ""]


def test_where_an_input_came_from_reads_as_a_sentence():
    got = [words.input_source(x) for x in ("nid: National Inventory of Dams MD00046", "user: demo project", "assumed: CN 75", "USGS StreamStats: basin", "file:plan.pdf, page 3", "")]
    assert got == ["National Inventory of Dams MD00046", "Given by the user: demo project", "Assumed: CN 75", "USGS StreamStats: basin", "From a file: plan.pdf, page 3", ""]
    assert [words.fact_name(k) for k in ("fema.lettered_xs", "fema.base_flood", "nid.fema_region")] == ["FEMA: lettered cross sections", "FEMA: base flood", "NID: FEMA region"]


def test_a_place_in_the_south_or_the_east_is_not_put_into_maryland():
    d = SimpleNamespace(county="Tutuila", state="American Samoa", latitude=-14.3, longitude=-170.7)
    assert build._place(d).replace("\u00a0", " ") == "Tutuila County, American Samoa (14.3000° S, 170.7000° W)"
    assert build._place(SimpleNamespace(county=None, state=None, latitude=13.4, longitude=144.7)).replace("\u00a0", " ") == "13.4000° N, 144.7000° E"


def test_the_file_has_the_date_of_the_draft(tmp_path):
    path, _ = build.write_draft(*run_in(tmp_path))
    d = Document(str(path))
    assert d.core_properties.created.year >= 2026 and d.core_properties.author == "J. Doe"
    text = zipfile.ZipFile(path).read("word/document.xml").decode()
    assert f"0, draft of {date.today().isoformat()}" in text
