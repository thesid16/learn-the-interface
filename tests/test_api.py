from __future__ import annotations

from fastapi.testclient import TestClient

from ecc_api.app import app

client = TestClient(app)

LEGAL = {
    "words": 256, "bits": 64, "mem_type": "SP", "debug": False, "diagnostic": False,
    "architecture": "basic", "ecc_bypass": False, "executable": False,
}
ILLEGAL = {**LEGAL, "architecture": "bw_wait", "mem_type": "DP"}  # bw_wait requires SP


def test_space_has_form_metadata() -> None:
    d = client.get("/api/space").json()
    assert 64 in d["bits"] and "SP" in d["mem_type"] and "bw_wait" in d["rule"]


def test_validate_legal_and_illegal() -> None:
    assert client.post("/api/validate", json=LEGAL).json()["legal"] is True
    assert client.post("/api/validate", json=ILLEGAL).json()["legal"] is False


def test_generate_returns_verified_rtl() -> None:
    d = client.post("/api/generate", json=LEGAL).json()
    assert "module ecc_encoder_64" in d["encoder"]
    assert "module ecc_decoder_64" in d["decoder"] and d["wrapper"]
    # iverilog is present in CI/dev -> L1+L2 run and must pass on the golden
    levels = {lv["level"]: lv["passed"] for lv in d["verdict"]["levels"]}
    if "L2_faultinj" in levels:
        assert levels["L2_faultinj"] is True and d["verdict"]["passed"] is True


def test_generate_refuses_illegal() -> None:
    r = client.post("/api/generate", json=ILLEGAL)
    assert r.status_code == 400 and "refused" in r.json()["detail"].lower()


def test_ladder_shows_the_token_wall() -> None:
    d = client.post("/api/ladder", json={**LEGAL, "bits": 512}).json()
    rungs = {r["level"]: r for r in d["rungs"]}
    assert rungs["L_cfg"]["feasible"] is True  # config fits at any width
    assert rungs["L_raw"]["feasible"] is False  # flat Verilog blows past the budget at 512
    assert rungs["L_raw"]["tokens"] > d["cap"] > rungs["L_cfg"]["tokens"]


def test_models_roster() -> None:
    r = client.get("/api/models").json()["roster"]
    names = {m["name"] for m in r}
    assert "from-scratch 10M" in names and "QLoRA 32B" in names
    tenm = next(m for m in r if m["name"] == "from-scratch 10M")
    assert tenm["repr"] == "L_cfg" and tenm["j_correct"] < 10  # the J/correct-optimal corner


def test_index_serves_the_spa() -> None:
    html = client.get("/").text
    assert "ECC Workbench" in html
    assert all(t in html for t in ("Verified RTL", "Representation ladder", "Model board"))
