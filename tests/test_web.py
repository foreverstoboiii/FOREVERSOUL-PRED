from __future__ import annotations

from fastapi.testclient import TestClient

from fsp.web.server import app


def test_web_routes_and_predict_rerun() -> None:
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "Reach Studio" in r_root.text

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] in {"ok", "missing_bundle"}

    if r_health.json()["status"] == "ok":
        r_an = client.get("/api/analytics")
        assert r_an.status_code == 200
        assert "perm_importance" in r_an.json()

        payload = {
            "text": "[HOOK]\nТы не устал от людей.\nТы устал притворяться.\n[FINAL]\nСними маску.",
            "media_type": "carousel",
            "publish_dt": "2026-12-22 21:00",
        }
        r1 = client.post("/api/predict", json=payload)
        r2 = client.post("/api/predict", json=payload)
        assert r1.status_code == 200 and r2.status_code == 200
        d1 = r1.json()
        assert "multiplier" in d1 and "novelty" in d1 and "llm_brief" in d1
        assert abs(d1["multiplier"] - r2.json()["multiplier"]) < 1e-6
        assert any("details" in f for f in (d1["top_positive"] + d1["top_negative"]))

        r_empty = client.post("/api/predict", json={"text": "   ", "media_type": "carousel"})
        assert r_empty.status_code == 422
