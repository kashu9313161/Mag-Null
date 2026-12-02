"""Regression: the console showed "Reconnecting" and "GET /source: HTTP 500".

Cause: the backend had been started as `uvicorn magnull.api:app --reload`. That
target does not exist, so the reloader held port 8765 while its worker failed to
import, and the Vite proxy answered every request with 500. The API code itself
was fine. Guarded here: the documented target loads, the app starts on the
simulator, and a startup -> replay -> simulator round trip keeps serving. The UI
now names the cause ("Backend not reachable ... start it with ...").
"""

from dataclasses import replace

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from uvicorn.importer import import_from_string

from magnull.api.app import create_app
from magnull.api.live import LiveConfig
from magnull.api.schemas import Frame, Site
from magnull.sources.recordings import TAMPERE_MAMBO_CONTROL, write_sigmf_meta
from magnull.sources.replay import write_ci16

DELHI = Site(lat=28.6139, lon=77.2090, alt_m=216.0)


def test_documented_uvicorn_target_loads_the_app():
    assert isinstance(import_from_string("magnull.api.app:app"), FastAPI)


def test_starts_on_simulator_and_survives_replay_round_trip(tmp_path):
    rec = TAMPERE_MAMBO_CONTROL
    rec.data_path(tmp_path).parent.mkdir(parents=True)
    rng = np.random.default_rng(0)
    noise = 0.05 * (rng.standard_normal(2_400_000) + 1j * rng.standard_normal(2_400_000))
    write_ci16(rec.data_path(tmp_path), noise.astype(np.complex64))   # 20 ms stand-in
    write_sigmf_meta(replace(rec), tmp_path)

    with TestClient(create_app(LiveConfig(site=DELHI, data_dir=tmp_path))) as c:
        assert c.get("/source").json()["kind"] == "simulator"           # default source
        for spec, kind in ((dict(kind="replay", recording=rec.id), "replay"),
                           (dict(kind="simulator", scene="5"), "simulator")):
            r = c.post("/source", json=spec)
            assert r.status_code == 200 and r.json()["kind"] == kind
            assert c.get("/source").status_code == 200
            assert c.get("/config").status_code == 200
        with c.websocket_connect("/ws/live") as ws:
            frame = Frame.model_validate_json(ws.receive_text())
    assert len(frame.spectrum_db) == 256


def test_demo_command_seeds_the_simulator_backend(monkeypatch):
    from scripts.demo import backend_env
    env = backend_env(seed=3, scene="1", base={})
    assert env == {"MAGNULL_SOURCE": "simulator", "MAGNULL_SCENE": "1", "MAGNULL_SEED": "3"}
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    cfg = LiveConfig.from_env()
    assert cfg.seed == 3 and cfg.startup.kind == "simulator" and cfg.startup.scene == "1"


def test_unclassified_reason_follows_the_source_and_has_no_phase_numbers():
    """The sim-trained classifier is never run on real RF; the console says why."""
    import re
    from types import SimpleNamespace

    from magnull.api.live import Pipeline
    from magnull.tracking.contacts import CLASSIFICATION_NOT_RUN

    def why(kind):
        snap = dict(classification=None, unavailable=dict(classification="old", location="x"))
        out = Pipeline._why_unclassified(SimpleNamespace(source=SimpleNamespace(kind=kind)), [snap])
        return out[0]["unavailable"]["classification"]

    assert why("simulator") == CLASSIFICATION_NOT_RUN["simulator"]
    assert why("replay") == why("rtlsdr") == CLASSIFICATION_NOT_RUN["real"]
    assert "not run on real RF" in CLASSIFICATION_NOT_RUN["real"]
    for text in CLASSIFICATION_NOT_RUN.values():
        assert not re.search(r"\bP\d", text)


def test_live_frames_say_why_contacts_are_unclassified():
    import re
    with TestClient(create_app(LiveConfig())) as c, c.websocket_connect("/ws/live") as ws:
        frames = [Frame.model_validate_json(ws.receive_text()) for _ in range(40)]
    contacts = [ct for f in frames for ct in f.contacts]
    assert contacts, "the demo scene should produce contacts within 40 frames"
    for ct in contacts:
        assert ct.classification is None
        assert ct.unavailable["classification"].startswith("not run in the console")
        assert not any(re.search(r"\bP\d", why) for why in ct.unavailable.values())
