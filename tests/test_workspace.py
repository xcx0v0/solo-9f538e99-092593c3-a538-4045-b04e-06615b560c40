"""工作区分配器：字节记账、按需切分、排队/退回、暂停期间并行分配。

另覆盖「省工作区」两段布局：刚好装下、超限退回、两种布局混跑并行
出分、释放后区段复用、两段路径只在区内两段落笔。
"""

import threading

import numpy as np
import pytest

from app import model
from app.model import score_standalone
from app.workspace import JobState, WorkspaceFullError, WorkspaceManager


def make(total_bytes=240):  # 30 个 float64，单行最大宽 10
    return WorkspaceManager(total_bytes)


def test_byte_accounting_includes_idle_region():
    mgr = make(240)
    job = mgr.submit(np.arange(4, dtype=np.float64))  # 需 3*4*8=96B
    assert job.state == JobState.READY
    # 容得下额外一列 → 借宽区按 W=n+1=5 全宽计算，独占 15 元素
    assert job.compute_width == 5
    assert job.held_bytes == 15 * 8                     # 闲置列也计入
    assert job.required_bytes == 12 * 8
    assert job.idle_bytes == 3 * 8                      # 仅多出的一列为闲置
    snap = mgr.snapshot()
    assert snap["used_bytes"] == 15 * 8
    assert snap["free_bytes"] == 240 - 15 * 8
    assert snap["free_regions_elements"] == [[15, 30]]
    assert job.allocations == 1 and snap["total_allocations"] == 1


def test_exact_fit_when_no_room_for_extra_column():
    mgr = make(240)  # 30 元素
    # 宽 10：需 30 元素恰好等于容量，额外一列需 33 → 放不下，按精确 n 切
    job = mgr.submit(np.arange(10, dtype=np.float64))
    assert job.compute_width == 10
    assert job.held_bytes == 30 * 8
    assert job.idle_bytes == 0
    assert mgr.snapshot()["free_regions_elements"] == []


def test_paused_job_keeps_region_and_other_fitting_job_runs():
    mgr = make(240)
    short = mgr.submit(np.arange(4, dtype=np.float64))  # 占 15 元素，暂停中
    assert short.state == JobState.READY
    # 暂停期间持续独占
    assert mgr.snapshot()["free_regions_elements"] == [[15, 30]]
    # 另一张放得下的单照常分配（剩余 15 元素容得下宽 4 的 12 元素需求）
    other = mgr.submit(np.ones(4, dtype=np.float64))
    assert other.state == JobState.READY
    assert other.region_start == 15
    # 两个暂停单各占 15 元素，工作区打满
    assert mgr.snapshot()["used_bytes"] == 240
    # 两单互不干扰，各自分数正确
    d1 = mgr.resume(short.id)
    d2 = mgr.resume(other.id)
    assert d1.state == d2.state == JobState.DONE
    assert len(d1.scores) == 4 and len(d2.scores) == 4


def test_temporarily_unfull_job_queues_then_dispatched():
    mgr = make(240)
    short = mgr.submit(np.arange(4, dtype=np.float64))   # 暂停，占 15
    other = mgr.submit(np.ones(4, dtype=np.float64))     # 暂停，占 15 → 打满
    long_job = mgr.submit(np.arange(9, dtype=np.float64))  # 需 27，暂时放不下
    assert long_job.state == JobState.QUEUED

    result = {}
    t = threading.Thread(target=lambda: result.update(mgr.resume(long_job.id).to_dict()))
    t.start()
    t.join(timeout=0.5)
    assert t.is_alive()  # 仍在等区

    mgr.resume(short.id)  # 只释放 15 元素：共 15 空闲，仍不够 27，继续排队
    t.join(timeout=1)
    assert t.is_alive() and long_job.state == JobState.QUEUED
    mgr.resume(other.id)  # 再释放 → 合并为整段 30 元素，排队单自动安置
    t.join(timeout=2)
    assert not t.is_alive()
    assert result["state"] == "done" and len(result["scores"]) == 9


def test_oversized_job_rejected_immediately():
    mgr = make(240)  # 最大宽 10
    with pytest.raises(WorkspaceFullError):
        mgr.submit(np.arange(11, dtype=np.float64))
    rejected = mgr.snapshot()["jobs"][0]
    assert rejected["state"] == "rejected"
    # 退回不占区，正常单照样能跑
    ok = mgr.submit(np.arange(3, dtype=np.float64))
    assert ok.state == JobState.READY


def test_release_merges_adjacent_free_regions_and_reuses():
    mgr = make(480)  # 60 元素
    j1 = mgr.submit(np.arange(6, dtype=np.float64))  # 切 [0,21)，W=7
    j2 = mgr.submit(np.arange(4, dtype=np.float64))  # 切 [21,36)，W=5
    assert mgr.snapshot()["free_regions_elements"] == [[36, 60]]
    mgr.resume(j2.id)
    mgr.resume(j1.id)
    # 相邻区段释放后合并回完整一段，宽区可复用
    snap = mgr.snapshot()
    assert snap["used_bytes"] == 0
    assert snap["free_regions_elements"] == [[0, 60]]
    again = mgr.submit(np.arange(19, dtype=np.float64))  # 需 57，+3=60 → 借到 W=20
    assert again.state == JobState.READY
    assert again.region_start == 0 and again.compute_width == 20
    assert mgr.snapshot()["free_regions_elements"] == []


def test_resume_is_idempotent_for_done_job():
    mgr = make(240)
    job = mgr.submit(np.arange(4, dtype=np.float64))
    done = mgr.resume(job.id)
    again = mgr.resume(job.id)
    assert again.state == JobState.DONE
    assert again.scores == done.scores


# --------------------------------------------------------------------- #
# 省工作区（两段布局）
# --------------------------------------------------------------------- #
def test_economy_exact_fit_two_segments():
    """刚好装下：两段需求 2n*8 恰好等于总上限 → 两段布局 READY。"""
    mgr = make(240)  # 30 个 float64
    row = np.arange(15, dtype=np.float64)
    job = mgr.submit(row, economy=True)  # 需 2*15=30 元素，恰好整池
    assert job.state == JobState.READY
    assert job.layout == "compact2"
    assert job.compute_width == 15          # 两段布局 W == n，无闲置列
    assert job.held_bytes == 30 * 8
    assert job.idle_bytes == 0
    assert job.required_bytes == 30 * 8     # 最小需求按两段记账
    assert mgr.snapshot()["free_regions_elements"] == []
    done = mgr.resume(job.id)
    np.testing.assert_allclose(np.asarray(done.scores), score_standalone(row))
    # 同样的行不勾省工作区：三段需求 45*8 超上限 → 退回
    with pytest.raises(WorkspaceFullError):
        mgr.submit(row)


def test_economy_over_limit_rejected():
    """超限退回：两段需求也超过总上限 → 立即 REJECTED，不占区。"""
    mgr = make(240)
    with pytest.raises(WorkspaceFullError):
        mgr.submit(np.arange(16, dtype=np.float64), economy=True)  # 2*16*8=256 > 240
    rejected = mgr.snapshot()["jobs"][0]
    assert rejected["state"] == "rejected" and rejected["economy"] is True
    assert mgr.snapshot()["used_bytes"] == 0
    # 退回不影响正常单
    ok = mgr.submit(np.arange(3, dtype=np.float64))
    assert ok.state == JobState.READY


def test_economy_takes_region_where_normal_would_queue():
    """空档够两段不够三段：省工作区单拿区，普通单照样排队。"""
    mgr = WorkspaceManager(360)  # 45 元素
    mgr.submit(np.arange(9, dtype=np.float64))      # [0,30) W=10，余 [30,45) 15 元素
    norm = mgr.submit(np.arange(7, dtype=np.float64))            # 需 21 > 15 → 排队
    eco = mgr.submit(np.arange(7, dtype=np.float64), economy=True)  # 需 14 ≤ 15 → 拿区
    assert norm.state == JobState.QUEUED
    assert eco.state == JobState.READY
    assert eco.layout == "compact2"
    assert (eco.region_start, eco.region_end) == (30, 44)
    assert eco.held_bytes == 14 * 8 and eco.idle_bytes == 0


def test_economy_uses_wide3_when_three_segments_fit():
    """三段也放得下时沿用原卷积路径（含借宽一列老规则）。"""
    mgr = make(240)
    job = mgr.submit(np.arange(4, dtype=np.float64), economy=True)
    assert job.layout == "wide3"
    assert job.compute_width == 5           # 借宽一列
    assert job.held_bytes == 15 * 8
    assert job.idle_bytes == 3 * 8
    done = mgr.resume(job.id)
    np.testing.assert_allclose(
        np.asarray(done.scores), score_standalone(np.arange(4, dtype=np.float64))
    )


def test_mixed_layouts_score_in_parallel(monkeypatch):
    """两种布局混跑：三段与两段单各占独占区段，可同时出分且各自正确。"""
    mgr = WorkspaceManager(480)  # 60 元素
    row_a = np.arange(12, dtype=np.float64)
    row_b = np.arange(10, dtype=np.float64) * 0.5
    a = mgr.submit(row_a)                        # 三段 [0,39) W=13
    b = mgr.submit(row_b, economy=True)          # 余 21 < 30 → 两段 [39,59)
    assert a.layout == "wide3" and b.layout == "compact2"

    # 若推理持锁串行，barrier 会超时；两条路径须真并行通过
    barrier = threading.Barrier(2)
    orig_wide, orig_compact = model.score_in_workspace, model.score_compact_in_workspace

    def wide_spy(*args):
        barrier.wait(timeout=5)
        return orig_wide(*args)

    def compact_spy(*args):
        barrier.wait(timeout=5)
        return orig_compact(*args)

    monkeypatch.setattr(model, "score_in_workspace", wide_spy)
    monkeypatch.setattr(model, "score_compact_in_workspace", compact_spy)

    results, errors = {}, {}

    def run(key, job_id):
        try:
            results[key] = mgr.resume(job_id).to_dict()
        except Exception as exc:  # pragma: no cover - 失败时带出原因
            errors[key] = exc

    threads = [threading.Thread(target=run, args=("a", a.id)),
               threading.Thread(target=run, args=("b", b.id))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not errors and set(results) == {"a", "b"}
    np.testing.assert_allclose(np.asarray(results["a"]["scores"]), score_standalone(row_a))
    np.testing.assert_allclose(np.asarray(results["b"]["scores"]), score_standalone(row_b))
    assert mgr.snapshot()["used_bytes"] == 0


def test_scores_stable_after_region_reused_by_other_job():
    """区段释放并被其他单复用覆写后，重查原单仍拿到同一份分数。"""
    mgr = make(240)  # 30 元素
    row = np.arange(15, dtype=np.float64)
    eco = mgr.submit(row, economy=True)      # 两段独占整池 [0,30)
    done = mgr.resume(eco.id)
    assert done.layout == "compact2"
    scores1 = list(done.scores)

    other = mgr.submit(np.ones(10))          # 复用同一区段 [0,30) 并覆写
    assert other.region_start == 0
    mgr.resume(other.id)

    again = mgr.resume(eco.id)               # 重查原单：幂等返回同一份分数
    assert again.state == JobState.DONE
    assert again.scores == scores1
    assert mgr.get_job(eco.id).scores == scores1
    np.testing.assert_allclose(np.asarray(scores1), score_standalone(row))


def test_compact_path_writes_only_inside_its_two_segments():
    """两段路径只在区内两段落笔，区外工作区字节保持原样。"""
    mgr = WorkspaceManager(200)  # 25 元素
    canary = 777.25
    mgr.base[:] = canary
    row = np.arange(10, dtype=np.float64)
    job = mgr.submit(row, economy=True)  # 需 20，池 25 < 30 → 两段 [0,20)
    assert job.layout == "compact2"
    mgr.resume(job.id)
    np.testing.assert_array_equal(mgr.base[20:], np.full(5, canary))


def test_queued_economy_dispatched_into_compact_gap_after_release():
    """排队的省工作区单：其他单释放出"够两段不够三段"的空档后自动安置。"""
    mgr = WorkspaceManager(480)  # 60 元素
    a = mgr.submit(np.arange(5, dtype=np.float64))   # [0,18) W=6
    b = mgr.submit(np.arange(12, dtype=np.float64))  # [18,57) W=13，余 [57,60) 3 元素
    eco = mgr.submit(np.arange(8, dtype=np.float64), economy=True)  # 需 16 > 3 → 排队
    assert eco.state == JobState.QUEUED

    mgr.resume(a.id)  # 释放 [0,18)：够两段（16）不够三段（24）→ 两段安置
    assert eco.state == JobState.READY
    assert eco.layout == "compact2"
    assert (eco.region_start, eco.region_end) == (0, 16)
    done = mgr.resume(eco.id)
    np.testing.assert_allclose(
        np.asarray(done.scores), score_standalone(np.arange(8, dtype=np.float64))
    )
    mgr.resume(b.id)
    assert mgr.snapshot()["used_bytes"] == 0
