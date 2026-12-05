"""内置两层卷积缺陷评分模型（纯 NumPy 实现）。

业务背景
--------
线扫产线换料后，送入模型的灰度行宽度可能变窄。短行可以借用更宽的
工作区，按工作区的全宽 W 计算，但返回的原宽 n 各列分数必须与
"按原宽 n 单独计算" 完全一致。

模型约定
--------
* 两层均为一维卷积，核宽固定为 3，且左右系数都非零；
* 每层在输入两侧各补 1 个零（valid 卷积），输出宽度与输入宽度相同；
* 短行在宽工作区中左对齐放置，右侧为闲置区；闲置区仍占用工作区
  字节配额，只是在数学上被屏蔽（清零），不参与卷积。

为什么必须屏蔽闲置区
--------------------
第一层补零卷积会在短行末尾"带出"非零的中间值 h[n]（因为核的左系数
非零）。若不把中间缓冲的闲置区清零，第二层在计算原宽末列 n-1 时会
把 h[n] 卷进来，使该列分数偏离原宽单算结果。每层卷积前把该层输入
缓冲的 [n, W) 清零后，[0, n) 各列的计算邻域与原宽单算逐元素相同，
分数因此严格一致（tests/test_model.py 中有正反两组对照）。

两段布局（省工作区）
--------------------
换宽料时行宽 n 可能让三段（3n 个元素）放不进工作区。此时单子可勾选
「省工作区」：只切两段原宽缓冲（2n 个元素），第一段先存输入、第二
层算完前被输出复用，第二段存中间层。两段布局 W == n，没有闲置区，
两层卷积的补零边界天然落在原宽两端，分数与原宽单算逐列一致。

两段路径中随行宽增长的卷积缓冲只用区内这两段：卷积改为逐列循环
（``_conv3_padded_into``），直接写进目标段，不在区外申请任何
O(n) 临时缓冲——用时间换空间，这正是"省工作区"的含义。
"""

from __future__ import annotations

import numpy as np

KERNEL_WIDTH = 3

# 固定两层卷积核：核宽 3，左右系数均非零（中间系数同样非零）。
KERNEL_1 = np.array([0.5, -1.0, 0.25], dtype=np.float64)
KERNEL_2 = np.array([0.4, 0.75, -0.2], dtype=np.float64)


def _conv3_padded(x: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """一维卷积，两侧各补 1 个零，输出宽度等于输入宽度。

    等价于 np.convolve(x, kernel[::-1], mode="same")，这里显式用
    滑动窗口实现，补零位置与核宽一目了然。
    """
    padded = np.concatenate(([0.0], x, [0.0]))
    windows = np.lib.stride_tricks.sliding_window_view(padded, KERNEL_WIDTH)
    return windows @ kernel


def _conv3_padded_into(src: np.ndarray, dst: np.ndarray, kernel: np.ndarray) -> None:
    """与 ``_conv3_padded`` 相同的补零卷积，结果直接写进 ``dst``。

    供两段布局使用：逐列循环、只用 O(1) 暂存，不在工作区两段之外
    申请任何随行宽增长的缓冲。``src`` 与 ``dst`` 必须是两个不同
    的缓冲（两段布局里分别是 io 段与中间段，互不重叠）。
    """
    assert src.shape == dst.shape and src is not dst
    n = src.shape[0]
    k0, k1, k2 = float(kernel[0]), float(kernel[1]), float(kernel[2])
    prev = 0.0  # src[j-1]，左端补零
    cur = float(src[0])
    for j in range(n):
        nxt = float(src[j + 1]) if j + 1 < n else 0.0  # 右端补零
        dst[j] = k0 * prev + k1 * cur + k2 * nxt
        prev, cur = cur, nxt


def score_standalone(row: np.ndarray) -> np.ndarray:
    """基准实现：按原宽 n 独立跑两层卷积，返回 n 列分数。"""
    x = np.asarray(row, dtype=np.float64)
    hidden = _conv3_padded(x, KERNEL_1)
    return _conv3_padded(hidden, KERNEL_2)


def layer1(input_buf: np.ndarray, hidden_buf: np.ndarray, width: int) -> None:
    """第一层卷积：输入缓冲 -> 中间缓冲（在宽工作区内按全宽计算）。

    调用前 input_buf[0:width] 已填入灰度行。函数先把输入缓冲闲置区
    清零，再做全宽卷积，最后屏蔽中间缓冲的闲置区，供第二层使用。
    """
    full_width = input_buf.shape[0]
    input_buf[width:full_width] = 0.0
    hidden_buf[:] = _conv3_padded(input_buf, KERNEL_1)
    hidden_buf[width:full_width] = 0.0


def layer2(hidden_buf: np.ndarray, output_buf: np.ndarray, width: int) -> np.ndarray:
    """第二层卷积：中间缓冲 -> 输出缓冲，返回原宽 n 列分数的拷贝。"""
    output_buf[:] = _conv3_padded(hidden_buf, KERNEL_2)
    return output_buf[:width].copy()


def score_in_workspace(
    input_buf: np.ndarray,
    hidden_buf: np.ndarray,
    output_buf: np.ndarray,
    width: int,
) -> np.ndarray:
    """在宽度 W（W >= width）的工作区缓冲内按全宽跑完两层。"""
    layer1(input_buf, hidden_buf, width)
    return layer2(hidden_buf, output_buf, width)


def score_compact_in_workspace(
    io_buf: np.ndarray,
    hidden_buf: np.ndarray,
    width: int,
) -> np.ndarray:
    """两段布局（省工作区）：只用 io / 中间两段原宽缓冲跑完两层。

    io_buf 进入时存灰度行（W == width，无闲置列）；第一层 io -> 中间段，
    之后输入不再被需要，第二层把输出写回 io 段复用。两层都在原宽两端
    补零，返回的 width 列分数与 ``score_standalone`` 逐列一致。
    """
    assert io_buf.shape[0] == width and hidden_buf.shape[0] == width
    _conv3_padded_into(io_buf, hidden_buf, KERNEL_1)
    _conv3_padded_into(hidden_buf, io_buf, KERNEL_2)  # 输出复用输入段
    return io_buf[:width].copy()
