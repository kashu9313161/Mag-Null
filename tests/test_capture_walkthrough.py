"""Smoke test for scripts/capture_walkthrough.py (no browser or servers are started)."""

import json

from scripts import capture_walkthrough as cw


def test_list_prints_every_shot_and_starts_nothing(capsys):
    assert cw.main(["--list"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert [ln.split()[0] for ln in lines] == [f"{s.name}.png" for s in cw.SHOTS]


def test_shot_names_are_unique_and_file_safe():
    names = [s.name for s in cw.SHOTS]
    assert len(names) == len(set(names))
    assert all(n.replace("_", "").isalnum() and n.islower() for n in names)
    assert all(s.what for s in cw.SHOTS)         # every shot has a manual-capture step


def test_server_env_runs_a_seeded_simulator_in_a_temp_data_dir(tmp_path):
    env = cw.server_env(tmp_path, seed=7, scene="5", api_port=8999, base={"PATH": "x"})
    assert env["MAGNULL_SOURCE"] == "simulator"
    assert env["MAGNULL_SEED"] == "7"
    assert env["MAGNULL_SCENE"] == "5"
    assert env["MAGNULL_DATA_DIR"] == str(tmp_path)   # never the real data/magnull.db
    assert env["MAGNULL_API"] == "127.0.0.1:8999"
    assert env["PATH"] == "x"


def test_shrink_png_only_rewrites_large_files(tmp_path):
    import numpy as np
    from PIL import Image
    rng = np.random.default_rng(0)
    big = tmp_path / "big.png"
    Image.fromarray(rng.integers(0, 255, (400, 400, 3), dtype=np.uint8)).save(big)
    small = tmp_path / "small.png"
    Image.new("RGB", (10, 10)).save(small)
    before = big.stat().st_size
    assert cw.shrink_png(big, over_kb=100) is True
    assert big.stat().st_size < before
    with Image.open(big) as im:
        assert im.size == (400, 400)
    assert cw.shrink_png(small, over_kb=100) is False


def test_committed_manifest_matches_the_shot_list():
    manifest = cw.OUT / "manifest.json"
    if not manifest.is_file():                    # images not captured on this machine
        return
    m = json.loads(manifest.read_text(encoding="utf-8"))
    listed = {s.name for s in cw.SHOTS}
    assert set(m["captured"]) | set(m["missing"]) == listed
    for name in m["captured"]:
        assert (cw.OUT / f"{name}.png").is_file()
