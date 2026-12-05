"""端到端场景自测。

场景一：宽区复用——同一物理宽区反复分给不同宽度的短行，每次的原宽
        各列分数都必须与"按原宽单独计算"完全一致。
场景二：宽区空闲时先暂停短行、再提交长行——短行只切走按需的一段，
        长行若在剩余空闲里放得下应并行 READY；若总量不够则 QUEUED，
        短行继续并释放后自动安置。另外覆盖"单独放不下即退回"。
场景三：换宽料——宽行三段放不下、两段能放。勾选「省工作区」的单
        按两段布局拿区，与普通三段单混跑；区段释放复用后重查原单
        仍拿到同一份分数。
"""

import threading

import numpy as np

from app.model import score_standalone
from app.workspace import JobState, WorkspaceFullError, WorkspaceManager


def test_scenario1_wide_region_reuse_scores_remain_consistent():
    rng = np.random.default_rng(42)
    mgr = WorkspaceManager(480)  # 60 元素，最大宽 20

    for cycle in range(6):
        n = int(rng.integers(1, 12))
        row = rng.integers(0, 100, size=n).astype(np.float64)
        job = mgr.submit(row)
        assert job.state == JobState.READY
        w = job.compute_width
        assert w >= n  # 借更宽的工作区按全宽计算
        done = mgr.resume(job.id)
        assert done.state == JobState.DONE
        np.testing.assert_allclose(
            np.asarray(done.scores),
            score_standalone(row),
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"第 {cycle} 轮复用宽区：n={n} W={w} 分数偏离原宽单算",
        )

    snap = mgr.snapshot()
    assert snap["used_bytes"] == 0                      # 每轮都释放
    assert snap["free_regions_elements"] == [[0, 60]]   # 区段合并、完整复用
    assert snap["total_allocations"] == 6


def test_scenario2_pause_short_then_submit_long():
    mgr = WorkspaceManager(480)  # 60 元素，最大宽 20

    # 1) 短行提交后即暂停，只按需切走 3*(4+1)=15 元素，宽区仍有空闲
    short = mgr.submit(np.array([3.0, 1.0, 4.0, 1.0]))
    assert short.state == JobState.READY
    assert short.compute_width == 5
    snap = mgr.snapshot()
    assert snap["free_bytes"] == 480 - 15 * 8

    # 2a) 再提交一个在剩余空闲里放得下的长行 → 照跑，并行 READY
    fit_long = mgr.submit(np.arange(12, dtype=np.float64))  # 需 36 元素
    assert fit_long.state == JobState.READY
    assert fit_long.region_start == 15
    assert mgr.snapshot()["used_bytes"] == (15 + 39) * 8    # 长行 W=13
    mgr.resume(fit_long.id)

    # 2b) 再提交一个剩余空间放不下、但总量放得下的长行 → 排队等待
    blocked = mgr.submit(np.arange(16, dtype=np.float64))  # 需 48 元素 > 剩余 45
    assert blocked.state == JobState.QUEUED

    result = {}
    t = threading.Thread(target=lambda: result.update(mgr.resume(blocked.id).to_dict()))
    t.start()
    t.join(timeout=0.5)
    assert t.is_alive()  # 短行仍暂停独占，排队单继续等

    # 3) 继续短行 → 释放并合并区段 → 排队单自动拿到区并跑完
    short_done = mgr.resume(short.id)
    np.testing.assert_allclose(
        np.asarray(short_done.scores),
        score_standalone(np.array([3.0, 1.0, 4.0, 1.0])),
    )
    t.join(timeout=2)
    assert not t.is_alive()
    assert result["state"] == "done"
    np.testing.assert_allclose(
        np.asarray(result["scores"]),
        score_standalone(np.arange(16, dtype=np.float64)),
    )

    # 4) 单独也放不下的单 → 立即退回，不进队列、不占区
    try:
        mgr.submit(np.arange(21, dtype=np.float64))
        raise AssertionError("应退回超限单")
    except WorkspaceFullError:
        pass
    rejected = [j for j in mgr.snapshot()["jobs"] if j["state"] == "rejected"]
    assert len(rejected) == 1


def test_scenario3_wide_material_mixed_layouts():
    mgr = WorkspaceManager(480)  # 60 元素：三段最大宽 20，两段最大宽 30
    rng = np.random.default_rng(2024)

    # 1) 换宽料：n=24 的宽行三段需 72*8 超限，两段 48*8 可行
    wide_row = rng.integers(0, 100, size=24).astype(np.float64)
    try:
        mgr.submit(wide_row)  # 不勾省工作区 → 退回
        raise AssertionError("三段放不下应退回")
    except WorkspaceFullError:
        pass
    wide = mgr.submit(wide_row, economy=True)  # 勾上 → 两段布局独占整池
    assert wide.state == JobState.READY
    assert wide.layout == "compact2" and wide.compute_width == 24
    assert wide.held_bytes == 48 * 8 and wide.idle_bytes == 0

    # 2) 宽单暂停期间，普通单暂时放不下 → 排队
    queued = mgr.submit(np.arange(6, dtype=np.float64))  # 需 15 元素 > 余 12
    assert queued.state == JobState.QUEUED

    # 3) 宽单出分（两段路径）→ 释放整池 → 排队单自动安置为三段
    wide_done = mgr.resume(wide.id)
    np.testing.assert_allclose(
        np.asarray(wide_done.scores), score_standalone(wide_row),
        rtol=1e-12, atol=1e-12,
    )
    assert queued.state == JobState.READY and queued.layout == "wide3"

    # 4) 再来一张普通单复用宽单原来的区段，两种布局各自出分
    other = mgr.submit(np.arange(9, dtype=np.float64))
    assert other.state == JobState.READY and other.layout == "wide3"
    np.testing.assert_allclose(
        np.asarray(mgr.resume(queued.id).scores),
        score_standalone(np.arange(6, dtype=np.float64)),
    )
    np.testing.assert_allclose(
        np.asarray(mgr.resume(other.id).scores),
        score_standalone(np.arange(9, dtype=np.float64)),
    )

    # 5) 区段已被复用覆写，重查宽单仍拿到同一份分数
    assert mgr.resume(wide.id).scores == wide_done.scores
    snap = mgr.snapshot()
    assert snap["used_bytes"] == 0
    assert snap["free_regions_elements"] == [[0, 60]]
