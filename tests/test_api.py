"""Flask API 冒烟测试（test client，不起真实端口）。"""

import numpy as np
import pytest

from app.model import score_standalone
from app.server import create_app


@pytest.fixture()
def client():
    app = create_app(workspace_bytes=240)  # 30 元素，最大宽 10
    app.testing = True
    return app.test_client()


def test_submit_pause_resume_full_flow(client):
    row = [12, 45, 8, 33, 0, 27]
    r = client.post("/api/jobs", json={"row": row})
    assert r.status_code == 201
    job = r.get_json()
    assert job["state"] == "ready"          # 提交即暂停
    assert job["width"] == 6
    assert job["compute_width"] == 7        # 借到宽区 W=n+1
    assert job["idle_bytes"] == 3 * 8
    assert job["scores"] is None

    r2 = client.post(f"/api/jobs/{job['id']}/resume")
    done = r2.get_json()
    assert r2.status_code == 200 and done["state"] == "done"
    np.testing.assert_allclose(done["scores"], score_standalone(np.array(row)))

    snap = client.get("/api/status").get_json()
    assert snap["used_bytes"] == 0 and snap["total_allocations"] == 1


def test_accepts_delimited_string_row(client):
    r = client.post("/api/jobs", json={"row": "1, 2 3 4"})
    assert r.status_code == 201 and r.get_json()["width"] == 4


def test_rejected_when_job_alone_cannot_fit(client):
    r = client.post("/api/jobs", json={"row": list(range(11))})  # 超最大宽 10
    assert r.status_code == 422
    assert "超过工作区上限" in r.get_json()["error"]
    assert client.get("/api/status").get_json()["used_bytes"] == 0


def test_queued_then_served_after_release(client):
    r1 = client.post("/api/jobs", json={"row": list(range(9))})  # 占 27/30
    assert r1.get_json()["state"] == "ready"
    r2 = client.post("/api/jobs", json={"row": list(range(5))})  # 需 15，暂放不下
    assert r2.get_json()["state"] == "queued"

    client.post(f"/api/jobs/{r1.get_json()['id']}/resume")
    r3 = client.post(f"/api/jobs/{r2.get_json()['id']}/resume")
    assert r3.get_json()["state"] == "done"


def test_bad_requests(client):
    assert client.post("/api/jobs", json={}).status_code == 400
    assert client.post("/api/jobs", json={"row": ""}).status_code == 400
    assert client.post("/api/jobs/nope/resume").status_code == 404


def test_clear_history(client):
    r = client.post("/api/jobs", json={"row": [1.0, 2.0]})
    client.post(f"/api/jobs/{r.get_json()['id']}/resume")  # DONE 后才可清理
    client.post("/api/clear")
    assert client.get("/api/status").get_json()["jobs"] == []

    # 活跃（暂停）单不受清理影响
    r2 = client.post("/api/jobs", json={"row": [1.0, 2.0]})
    client.post("/api/clear")
    jobs = client.get("/api/status").get_json()["jobs"]
    assert [j["id"] for j in jobs] == [r2.get_json()["id"]]


# --------------------------------------------------------------------- #
# 省工作区（两段布局）
# --------------------------------------------------------------------- #
def test_economy_submit_gets_compact_layout_in_tight_pool(client):
    # 池 30 元素：第一单占 [0,18)，余 12；宽 6 三段需 18 放不下，两段需 12 刚好
    r1 = client.post("/api/jobs", json={"row": list(range(5))})
    assert r1.get_json()["layout"] == "wide3"
    r2 = client.post("/api/jobs", json={"row": list(range(6)), "economy": True})
    assert r2.status_code == 201
    job = r2.get_json()
    assert job["economy"] is True
    assert job["layout"] == "compact2"
    assert job["segments"] == 2
    assert job["held_bytes"] == 12 * 8 and job["idle_bytes"] == 0
    assert job["region_start"] == 18 and job["region_end"] == 30

    r3 = client.post(f"/api/jobs/{job['id']}/resume")
    assert r3.status_code == 200 and r3.get_json()["state"] == "done"
    np.testing.assert_allclose(
        r3.get_json()["scores"], score_standalone(np.arange(6, dtype=np.float64))
    )
    # 布局作为实跑记录保留，占用已释放
    done = r3.get_json()
    assert done["layout"] == "compact2" and done["held_bytes"] == 0


def test_economy_wide_row_fits_only_with_two_segments(client):
    # 宽 15：三段 45*8 超限退回；勾省工作区后两段 30*8 刚好装下
    r_normal = client.post("/api/jobs", json={"row": list(range(15))})
    assert r_normal.status_code == 422
    r_eco = client.post("/api/jobs", json={"row": list(range(15)), "economy": True})
    assert r_eco.status_code == 201
    assert r_eco.get_json()["layout"] == "compact2"
    assert r_eco.get_json()["compute_width"] == 15


def test_economy_over_limit_rejected_422(client):
    r = client.post("/api/jobs", json={"row": list(range(16)), "economy": True})
    assert r.status_code == 422  # 2*16*8=256 > 240，两段也放不下
    assert "超过工作区上限" in r.get_json()["error"]
    assert client.get("/api/status").get_json()["used_bytes"] == 0


def test_economy_defaults_to_off(client):
    r = client.post("/api/jobs", json={"row": [1.0, 2.0]})
    assert r.get_json()["economy"] is False
    assert r.get_json()["layout"] == "wide3"
