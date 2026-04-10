# 底片分割脚本 — 鲁棒性改进说明

## 改进目标

使脚本自动适应各种底片扫描件，不再依赖硬编码参数：

- **条数**：1条、2条、3条或更多
- **每条帧数**：1～6+帧
- **方向**：竖排（纵向放置）或横排（横向放置）

## 核心改动

### 1. 提取通用一维分帧函数 `_split_frames_1d`

**问题**：`split_vertical_frames` 包含完整的多阈值候选累积、几何过滤等算法，而 `split_horizontal_frames` 只用单阈值 `dr_col < 0.01`，逻辑薄弱，横排分帧质量差。

**方案**：将竖排的完整算法提取为方向无关的 `_split_frames_1d(mean_1d, n_frames)`。竖排传 `gray.mean(axis=1)`（行均值），横排传 `gray.mean(axis=0)`（列均值），共享全部逻辑：

```
多阈值候选累积 → min<15 过滤 → _merge_candidate 去重
→ 自适应几何过滤 → 宽间隙滑动窗口修正
```

`split_vertical_frames` 和 `split_horizontal_frames` 变为单行薄包装。

### 2. 自适应几何过滤边界

**问题**：`_geometric_filter` 的帧尺寸范围硬编码为 2000–4500px，只适配 2400dpi 下的 6 帧竖排条。1帧、2帧、3帧等场景全部失败。

**方案**：根据 `content_length / n_frames` 动态计算边界：

```python
estimated = content_length / n_frames
fh_lo = max(800, int(estimated * 0.6))
fh_hi = int(estimated * 1.4)
```

1～6+帧自然适配，无需硬编码。

### 3. 自动帧数选择策略优化

**问题**：原算法在自动模式下选择所有候选帧数中绝对标准差最小的方案。由于少帧方案天然 std 更低（如 2 帧 std=59 vs 6 帧 std=93），导致系统性地偏向少帧，大量帧被漏检。

**方案**：改为「最多帧优先」策略——收集所有通过几何过滤的有效方案，按帧数降序排列，同帧数按 std 升序排列，取第一个。这保证在间隙质量达标的前提下尽可能多分帧。

### 4. 单条竖排识别

**问题**：`detect_layout` 仅在检测到列间隙时返回竖排，单条竖排底片（无列间隙）被误判为横排。

**方案**：增加判断——无列间隙但 `content_aspect > 2.0`（内容高宽比大于 2）时，返回 `"vertical"` 和单条边界。

### 5. 清理

- 删除未使用的 `import os`、`from scipy.signal import find_peaks`
- 删除未使用的 `expand` 参数（`split_vertical_frames`、`split_horizontal_frames`、`split_vertical`、`split_horizontal`、`detect_frames`）
- 删除 `fallback_equal_split` 函数，内联为列表推导
- 修复 Pylance 警告（未使用变量）

## 验证结果

| 测试文件 | 预期 | 实际 | 状态 |
|---------|------|------|------|
| film/001（单帧×2条竖排） | 2 帧 | 2 帧 | ✓ |
| film/002（6帧×2条竖排） | 12 帧 | 12 帧 | ✓ |
| film/003（6帧×2条竖排） | 12 帧 | 12 帧 | ✓ |
| film/004（6帧×2条横排） | 12 帧 | 12 帧 | ✓ |
| films/001–003（6帧×2条竖排） | 各 12 帧 | 各 12 帧 | ✓ |
| 白边比例 | < 5% | 最大 0.1% | ✓ |
| 004 横排帧宽 std | < 120 | 86.2 | ✓ |
| Pylance 警告 | 0 | 0 | ✓ |
