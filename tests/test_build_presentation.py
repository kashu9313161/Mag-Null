"""Smoke test for scripts/build_presentation.py: self-contained output, every image present."""

import re
import shutil

import pytest

from scripts import build_presentation as bp


def test_build_is_self_contained_and_every_image_exists(tmp_path):
    out = tmp_path / "deck.html"
    assert bp.main(["--out", str(out)]) == 0
    html = out.read_text(encoding="utf-8")
    assert bp.external_links(html) == []                 # only attribution links remain
    assert "{{t:" not in html                            # every trace placeholder filled
    assert not re.search(r'src="img/', html)             # every image inlined
    assert not re.search(r"<(script|link)[^>]+(src|href)=", html)   # no external CSS/JS
    src = re.sub(r"<!--.*?-->", "", (bp.PRES / "src" / "slides.html").read_text(encoding="utf-8"), flags=re.S)
    assert html.count('<section class="slide"') == src.count('<section class="slide"')   # none dropped
    for ref in set(bp.IMG_RE.findall(src)):              # every image the source references exists
        assert (bp.PRES / ref).is_file(), ref


def test_slide_with_missing_image_is_dropped_not_faked(tmp_path):
    pres = tmp_path / "presentation"
    shutil.copytree(bp.PRES / "src", pres / "src")
    shutil.copytree(bp.PRES / "data", pres / "data")
    (pres / "img").mkdir()                               # no screenshots at all
    html, dropped, n = bp.build(pres)
    assert dropped and n > 0
    assert "data:image/png" not in html


def test_lookup_and_format():
    data = {"a": [{"b": 0.003021}], "c": 19531.25}
    assert bp.fmt(bp.lookup(data, "a.0.b"), "ms") == "3.02"
    assert bp.fmt(bp.lookup(data, "c"), "int") == "19,531"
    with pytest.raises(KeyError):
        bp.lookup(data, "missing")
