#!/usr/bin/env python3
"""
底片分割脚本
基于暗比法和几何过滤的胶片扫描件分割算法
"""

import argparse
import os
import numpy as np
from PIL import Image
from pathlib import Path
from scipy.signal import find_peaks
from itertools import combinations


def dark_ratio_col(gray):
    """每列暗像素(gray<120)占比"""
    return (gray < 120).mean(axis=0)


def dark_ratio_row(gray):
    """每行暗像素(gray<120)占比"""
    return (gray < 120).mean(axis=1)


def detect_layout(arr):
    """自动检测胶片扫描布局（暗比法）
    先检测内容区域，再判断是横排(1行×N列)还是竖排(M列×N行)
    """
    gray = arr.mean(axis=2)
    h, w = gray.shape

    # 先用暗比法检测内容区域
    dr_col = dark_ratio_col(gray)
    dr_row = dark_ratio_row(gray)

    has_content_col = dr_col > 0.01
    has_content_row = dr_row > 0.01

    content_cols = np.where(has_content_col)[0]
    content_rows = np.where(has_content_row)[0]

    if len(content_cols) == 0 or len(content_rows) == 0:
        return "horizontal", [], (0, w, 0, h)

    # 内容区域范围
    col_left, col_right = content_cols[0], content_cols[-1]
    row_top, row_bottom = content_rows[0], content_rows[-1]

    content_w = col_right - col_left + 1
    content_h = row_bottom - row_top + 1

    # 判断竖排(多列纵向)还是横排(1行×N列)
    # 竖排特征：内容宽度远大于内容高度（2列并排，每列是竖长条）
    # 横排特征：内容高度约等于图像高度（1行横扫）
    # 用内容区域的宽高比判断，而不是全图宽高比
    content_aspect = content_h / content_w if content_w > 0 else 0

    # 检查列方向是否有明显的间隙（竖排特征：多列之间有白色分隔带）
    strip_region_col = dr_col[col_left:col_right + 1]
    gap_cols = np.where(strip_region_col == 0)[0]

    # 检查行方向是否有明显的间隙（横排特征：多行之间有白色分隔带）
    strip_region_row = dr_row[row_top:row_bottom + 1]
    gap_rows = np.where(strip_region_row == 0)[0]

    # 竖排判定：列方向有明显的间隙，且内容区域窄而高
    # 横排判定：行方向无间隙，或者内容宽度明显大于高度
    if len(gap_cols) > 0 and content_aspect > 0.7:
        # 聚类连续的gap（间隔<=10px视为同一间隔）
        gap_clusters = []
        cur = [gap_cols[0]]
        for p in gap_cols[1:]:
            if p - cur[-1] <= 10:
                cur.append(p)
            else:
                gap_clusters.append((cur[0], cur[-1]))
                cur = [p]
        gap_clusters.append((cur[0], cur[-1]))

        strips = []
        prev_end = col_left
        for start, end in gap_clusters:
            abs_start = col_left + start
            abs_end = col_left + end
            strips.append((prev_end, abs_start - 1))
            prev_end = abs_end + 1
        strips.append((prev_end, col_right))

        strips = [(l, r) for l, r in strips if r - l > 100]

        # 不扩展条边界，使用检测到的原始边界
        return "vertical", strips, (col_left, col_right, row_top, row_bottom)

    # 横排判定：行方向无间隙或间隙少，且内容区域宽而扁
    if len(gap_rows) == 0:
        return "horizontal", [(row_top, row_bottom)], (col_left, col_right, row_top, row_bottom)

    # 聚类行方向的gap
    gap_clusters = []
    cur = [gap_rows[0]]
    for p in gap_rows[1:]:
        if p - cur[-1] <= 10:
            cur.append(p)
        else:
            gap_clusters.append((cur[0], cur[-1]))
            cur = [p]
    gap_clusters.append((cur[0], cur[-1]))

    strips = []
    prev_end = row_top
    for start, end in gap_clusters:
        abs_start = row_top + start
        abs_end = row_top + end
        strips.append((prev_end, abs_start - 1))
        prev_end = abs_end + 1
    strips.append((prev_end, row_bottom))

    strips = [(t, b) for t, b in strips if b - t > 100]
    return "horizontal", strips, (col_left, col_right, row_top, row_bottom)


def trim_white_borders(img, max_trim_ratio=0.45, threshold=248, margin=2):
    """裁剪帧四边多余的白边
    max_trim_ratio: 单边最多裁剪的比例
    threshold: 白色判定阈值
    margin: 保留的最小白边像素数
    """
    arr = np.array(img)
    gray = arr.mean(axis=2) if arr.ndim == 3 else arr
    h, w = gray.shape

    # 检测四边白边宽度
    top = 0
    for r in range(h):
        if gray[r, :].mean() < threshold:
            break
        top += 1

    bottom = 0
    for r in range(h - 1, -1, -1):
        if gray[r, :].mean() < threshold:
            break
        bottom += 1

    left = 0
    for c in range(w):
        if gray[:, c].mean() < threshold:
            break
        left += 1

    right = 0
    for c in range(w - 1, -1, -1):
        if gray[:, c].mean() < threshold:
            break
        right += 1

    # 只裁剪超过阈值比例的白边，保留少量margin
    max_trim_h = int(h * max_trim_ratio)
    max_trim_w = int(w * max_trim_ratio)

    crop_top = min(max(top - margin, 0), max_trim_h)
    crop_bottom = min(max(bottom - margin, 0), max_trim_h)
    crop_left = min(max(left - margin, 0), max_trim_w)
    crop_right = min(max(right - margin, 0), max_trim_w)

    if crop_top + crop_bottom + crop_left + crop_right == 0:
        return img

    new_left = crop_left
    new_top = crop_top
    new_right = w - crop_right
    new_bottom = h - crop_bottom

    return img.crop((new_left, new_top, new_right, new_bottom))


def _find_dark_regions(row_mean, ct, cb, thresh, min_w):
    """在row_mean[ct..cb]中找暗区，返回(start, end)列表"""
    dark = row_mean < thresh
    regions = []
    in_dark = False
    start = 0
    for r in range(ct, cb + 1):
        if dark[r] and not in_dark:
            start = r
            in_dark = True
        elif not dark[r] and in_dark:
            regions.append((start, r - 1))
            in_dark = False
    if in_dark:
        regions.append((start, cb))
    return [(s, e) for s, e in regions if e - s + 1 >= min_w]


def _search_local_min_gap(row_mean, center, radius=200, dark_thresh=50, min_w=5):
    """在center附近搜索row_mean局部最小值区域作为间隙"""
    lo = max(0, center - radius)
    hi = min(len(row_mean) - 1, center + radius)
    if lo >= hi:
        return None
    region = row_mean[lo:hi + 1]
    min_idx = int(np.argmin(region))
    min_val = region[min_idx]
    if min_val > dark_thresh:
        return None
    # 从最小值向两边扩展
    abs_min = lo + min_idx
    expand_thresh = min_val + 15
    gs = abs_min
    while gs > lo and row_mean[gs - 1] < expand_thresh:
        gs -= 1
    ge = abs_min
    while ge < hi and row_mean[ge + 1] < expand_thresh:
        ge += 1
    if ge - gs + 1 >= min_w:
        return (gs, ge)
    return None


def _merge_candidate(candidates, new_region, proximity=20):
    """将new_region加入candidates列表，若有重叠（proximity内）则保留更宽的"""
    ns, ne = new_region
    nw = ne - ns + 1
    for i, (cs, ce) in enumerate(candidates):
        if abs(ns - cs) < proximity or abs(ne - ce) < proximity or (ns <= ce and ne >= cs):
            # 重叠：保留更宽的
            if nw > ce - cs + 1:
                candidates[i] = new_region
            return
    candidates.append(new_region)


def _refine_wide_gaps(gaps, row_mean):
    """修正过宽的间隙区域。
    当帧内容渐暗/渐亮（片头片尾）时，间隙检测会把渐变区域也纳入，
    导致间隙比实际宽。在过宽间隙内用滑动窗口找最暗的子区域作为真实间隙。
    """
    if len(gaps) < 2:
        return gaps
    widths = [e - s + 1 for s, e in gaps]
    # 用较窄间隙的中位数作为参考宽度（排除异常宽的间隙）
    normal_widths = sorted(w for w in widths if w <= 200)
    if not normal_widths:
        normal_widths = [min(widths)]
    ref_w = normal_widths[len(normal_widths) // 2]
    threshold_w = int(ref_w * 1.5)

    refined = []
    for s, e in gaps:
        w = e - s + 1
        if w <= threshold_w:
            refined.append((s, e))
            continue
        # 间隙过宽：用滑动窗口在区域内找最暗的ref_w子区域
        best_start = s
        best_sum = float('inf')
        for ws in range(s, e - ref_w + 2):
            window_sum = row_mean[ws:ws + ref_w].sum()
            if window_sum < best_sum:
                best_sum = window_sum
                best_start = ws
        refined.append((best_start, best_start + ref_w - 1))
    return refined


def _geometric_filter(candidates, ct, cb, n_gaps, fh_lo=2000, fh_hi=4500, max_std=400):
    """从candidates中选n_gaps个间隙，使帧高最均匀"""
    if len(candidates) < n_gaps:
        return None, float('inf')
    # 限制组合数量：如果candidates太多只保留最宽的前20个
    if len(candidates) > 20:
        sorted_by_width = sorted(candidates, key=lambda x: x[1] - x[0], reverse=True)
        candidates = sorted(sorted_by_width[:20], key=lambda x: x[0])
    best_gaps, best_std = None, float('inf')
    for combo in combinations(range(len(candidates)), n_gaps):
        gap_centers = sorted([(candidates[i][0] + candidates[i][1]) // 2 for i in combo])
        frame_heights = []
        prev = ct
        for gc in gap_centers:
            frame_heights.append(gc - prev)
            prev = gc
        frame_heights.append(cb - prev)
        if not all(fh_lo < fh < fh_hi for fh in frame_heights):
            continue
        std = np.std(frame_heights)
        if std < best_std:
            best_std = std
            best_gaps = [candidates[i] for i in combo]
    if best_gaps is not None and best_std <= max_std:
        return best_gaps, best_std
    return None, float('inf')


def split_vertical_frames(gray_strip, n_frames=None, expand=20):
    """竖排分帧：用间隙中点作为分割位置
    n_frames=None时自动检测帧数
    """
    h, sw = gray_strip.shape
    row_mean = gray_strip.mean(axis=1)

    # 动态检测内容上下边界
    ct = 0
    for r in range(h):
        if row_mean[r] < 200:
            ct = r
            break
    cb = h - 1
    for r in range(h - 1, -1, -1):
        if row_mean[r] < 200:
            cb = r
            break

    content_h = cb - ct
    border_margin = max(50, int(content_h * 0.01))
    # 间隙最大宽度：真正的帧间间隙不应超过500px（约5mm@2400dpi）
    max_gap_w = 500

    # === 第1步：收集候选间隙（累积所有阈值） ===
    wide_candidates = []  # MIN_W >= 30
    narrow_candidates = []  # MIN_W >= 10
    for THRESH in [10, 20, 30, 40, 50]:
        regions_wide = _find_dark_regions(row_mean, ct + border_margin, cb - border_margin, THRESH, 30)
        regions_narrow = _find_dark_regions(row_mean, ct + border_margin, cb - border_margin, THRESH, 10)
        # 过滤：过宽（暗内容）或不够暗（片头片尾渐暗区）
        regions_wide = [(s, e) for s, e in regions_wide
                        if e - s + 1 <= max_gap_w and row_mean[s:e + 1].min() < 15]
        regions_narrow = [(s, e) for s, e in regions_narrow
                          if e - s + 1 <= max_gap_w and row_mean[s:e + 1].min() < 15]
        # 累积候选，重叠时保留更宽的
        for r in regions_wide:
            _merge_candidate(wide_candidates, r)
        for r in regions_narrow:
            _merge_candidate(narrow_candidates, r)
    wide_candidates.sort(key=lambda x: x[0])
    narrow_candidates.sort(key=lambda x: x[0])

    # 合并：narrow包含wide，去重（保留更宽的）
    all_candidates = list(narrow_candidates)
    for wc in wide_candidates:
        _merge_candidate(all_candidates, wc)
    all_candidates.sort(key=lambda x: x[0])

    # === 第2步：确定帧数 ===
    auto_mode = n_frames is None

    if auto_mode:
        if len(all_candidates) == 0:
            # 无帧间间隙 → 整条strip就是1帧
            return [(ct, cb)]

        # 尝试不同帧数，选最优
        best_result = None
        best_result_std = float('inf')
        max_possible = len(all_candidates) + 1
        for try_nf in range(max_possible, 0, -1):
            try_ngaps = try_nf - 1
            if try_ngaps == 0:
                # 1帧：检查内容高度是否合理（单帧应 < 5000px）
                if content_h < 5000:
                    if best_result is None:
                        best_result = ([], 0, 1)
                continue
            gaps, std = _geometric_filter(all_candidates, ct, cb, try_ngaps)
            if gaps is not None and std < best_result_std:
                best_result = (gaps, std, try_nf)
                best_result_std = std
            # 也尝试放宽限制
            if gaps is None or std > 300:
                gaps2, std2 = _geometric_filter(all_candidates, ct, cb, try_ngaps,
                                                fh_lo=1200, fh_hi=6500, max_std=500)
                if gaps2 is not None and std2 < best_result_std:
                    best_result = (gaps2, std2, try_nf)
                    best_result_std = std2

        if best_result is None:
            return [(ct, cb)]

        best_gaps, _, n_frames = best_result
        if n_frames == 1:
            return [(ct, cb)]
    else:
        # 用户指定了帧数
        n_gaps = n_frames - 1
        if n_gaps == 0:
            return [(ct, cb)]

        # 优先用宽间隙，不足时补充窄间隙
        candidates = list(wide_candidates)
        if len(candidates) < n_gaps:
            for nc in narrow_candidates:
                if not any(abs(nc[0] - c[0]) < 20 for c in candidates):
                    candidates.append(nc)
            candidates.sort(key=lambda x: x[0])

        # 如果候选不足，在预测位置搜索局部最小值补充
        if len(candidates) < n_gaps and len(candidates) > 0:
            avg_spacing = content_h / n_frames
            gap_centers_known = sorted([(s + e) // 2 for s, e in candidates])
            # 从已知间隙外推预测位置
            predicted = []
            if len(gap_centers_known) >= 2:
                avg_gap_dist = np.mean(np.diff(gap_centers_known))
                # 向前外推
                pos = gap_centers_known[0] - avg_gap_dist
                while pos > ct + border_margin:
                    predicted.append(int(pos))
                    pos -= avg_gap_dist
                # 向后外推
                pos = gap_centers_known[-1] + avg_gap_dist
                while pos < cb - border_margin:
                    predicted.append(int(pos))
                    pos += avg_gap_dist
            else:
                # 只有1个间隙，用等分位置预测
                for i in range(1, n_frames):
                    predicted.append(ct + int(i * avg_spacing))

            for pred_pos in predicted:
                if any(abs(pred_pos - (s + e) // 2) < avg_spacing * 0.3 for s, e in candidates):
                    continue
                found = _search_local_min_gap(row_mean, pred_pos, radius=int(avg_spacing * 0.2))
                if found:
                    candidates.append(found)
            candidates.sort(key=lambda x: x[0])

        if len(candidates) < n_gaps:
            return fallback_equal_split(h, n_frames, expand)

        # 几何过滤
        best_gaps, best_std = _geometric_filter(candidates, ct, cb, n_gaps)
        if best_gaps is None:
            best_gaps, best_std = _geometric_filter(candidates, ct, cb, n_gaps,
                                                     fh_lo=1200, fh_hi=6500, max_std=500)
        if best_gaps is None:
            return fallback_equal_split(h, n_frames, expand)

    # === 第3步：修正过宽间隙（处理全黑/全白帧导致的间隙溢出） ===
    best_gaps = _refine_wide_gaps(best_gaps, row_mean)

    # === 第4步：用间隙中点作为分割位置 ===
    gap_centers = sorted([(s + e) // 2 for s, e in best_gaps])
    boundaries = [ct] + gap_centers + [cb]

    result = []
    for i in range(n_frames):
        t = boundaries[i]
        b = boundaries[i + 1]
        result.append((t, b))

    return result


def split_horizontal_frames(gray_strip, n_frames=None, expand=20):
    """横排分帧：找帧间暗区的中点作为分割位置
    n_frames=None时自动检测帧数
    """
    h, sw = gray_strip.shape

    dr_col = dark_ratio_col(gray_strip)
    has_content = dr_col > 0.01
    content_cols = np.where(has_content)[0]
    if len(content_cols) == 0:
        return []

    content_left = content_cols[0]
    content_right = content_cols[-1]
    content_width = content_right - content_left + 1

    # 自动检测帧数：找列方向的间隙
    if n_frames is None:
        # 在内容区域内找暗间隙（dr_col < 0.01的连续区域）
        gap_regions = []
        in_gap = False
        gap_s = 0
        margin = max(20, int(content_width * 0.01))
        for c in range(content_left + margin, content_right - margin + 1):
            if dr_col[c] < 0.01:
                if not in_gap:
                    gap_s = c
                    in_gap = True
            else:
                if in_gap:
                    if c - 1 - gap_s + 1 >= 5:
                        gap_regions.append((gap_s, c - 1))
                    in_gap = False
        if in_gap and content_right - margin - gap_s + 1 >= 5:
            gap_regions.append((gap_s, content_right - margin))

        if len(gap_regions) == 0:
            n_frames = 1
        else:
            n_frames = len(gap_regions) + 1
            # 验证帧宽是否合理
            avg_frame_w = content_width / n_frames
            if avg_frame_w < 800:
                # 帧太窄，可能误检了过多间隙，减少帧数
                for try_nf in range(n_frames - 1, 0, -1):
                    if content_width / try_nf >= 800:
                        n_frames = try_nf
                        break

    if n_frames == 1:
        return [(content_left, content_right)]

    frame_width = content_width / n_frames
    boundaries = [content_left]
    for i in range(1, n_frames):
        boundaries.append(content_left + int(i * frame_width))
    boundaries.append(content_right)

    # 在每个预估分割点附近找间隙中心
    for i in range(1, n_frames):
        search_start = max(0, boundaries[i] - 100)
        search_end = min(sw - 1, boundaries[i] + 100)

        # 找搜索范围内的间隙区域（dr_col < 0.01）
        gap_start = None
        gap_end = None
        for c in range(search_start, search_end + 1):
            if dr_col[c] < 0.01:
                if gap_start is None:
                    gap_start = c
                gap_end = c
            elif gap_start is not None:
                break

        if gap_start is not None and gap_end is not None and gap_end - gap_start >= 5:
            boundaries[i] = (gap_start + gap_end) // 2
        else:
            search_region = dr_col[search_start:search_end + 1]
            local_min_idx = int(np.argmin(search_region))
            boundaries[i] = search_start + local_min_idx

    result = []
    for i in range(n_frames):
        l = boundaries[i]
        r = boundaries[i + 1]
        result.append((l, r))

    return result


def fallback_equal_split(h, n_frames, expand):
    """回退方案：均分，无重叠"""
    frame_height = h // n_frames
    result = []
    for i in range(n_frames):
        # 每帧独立扩展，不重叠
        t = i * frame_height
        b = (i + 1) * frame_height
        # 但第一帧前和最后一帧后可以稍微扩展
        if i == 0:
            t = max(0, t - expand)
        if i == n_frames - 1:
            b = min(h, b + expand)
        result.append((t, b))
    return result


def split_vertical(arr, img, strips, n_frames=None, expand=20):
    """竖排2列×N行分割"""
    gray = arr.mean(axis=2)
    h, w = gray.shape
    frames_list = []

    for col_start, col_end in strips:
        gray_strip = gray[:, col_start:col_end + 1]
        frames = split_vertical_frames(gray_strip, n_frames=n_frames, expand=expand)
        for (t, b) in frames:
            crop = img.crop((col_start, t, col_end + 1, b))
            frames_list.append(crop)

    return frames_list


def split_horizontal(arr, img, strips, n_frames=None, expand=20):
    """横排1行×N列分割"""
    gray = arr.mean(axis=2)
    h, w = gray.shape
    frames_list = []

    for row_start, row_end in strips:
        gray_strip = gray[row_start:row_end + 1, :]
        frames = split_horizontal_frames(gray_strip, n_frames=n_frames, expand=expand)
        for (l, r) in frames:
            crop = img.crop((l, row_start, r, row_end + 1))
            frames_list.append(crop)

    return frames_list


def detect_frames(image_path, output_dir=None, n_frames=None, expand=20, debug=False):
    """检测并分割图像中的底片帧"""
    img = Image.open(image_path)
    arr = np.array(img)
    gray = arr.mean(axis=2)
    h, w = gray.shape

    if debug:
        print(f"图像尺寸: {w}x{h}")

    layout, strips, cb = detect_layout(arr)

    if debug:
        print(f"布局: {layout}, 分条数: {len(strips)}")
        for i, s in enumerate(strips):
            print(f"  条{i + 1}: {s[0]}-{s[1]} (宽{s[1] - s[0]}px)")

    if output_dir is None:
        output_dir = Path(image_path).parent / "frames"
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    base_name = Path(image_path).stem

    if layout == "vertical":
        frames_list = split_vertical(arr, img, strips, n_frames=n_frames, expand=expand)
        # 竖向放置的底片需要旋转90度变成横向
        # split_vertical返回的帧是竖向的(高>宽)，需要旋转90度
        if len(frames_list) > 0:
            w, h = frames_list[0].size
            if h > w:
                # 竖向帧，旋转90度变成横向
                for i in range(len(frames_list)):
                    frames_list[i] = frames_list[i].rotate(90, expand=True)
    else:
        frames_list = split_horizontal(arr, img, strips, n_frames=n_frames, expand=expand)

    saved_count = 0
    for i, crop in enumerate(frames_list):
        # 裁剪多余白边
        crop = trim_white_borders(crop)
        crop_path = output_dir / f"{base_name}_frame_{i + 1:03d}.tif"
        crop.save(crop_path, format='TIFF', compression='none')
        saved_count += 1

    print(f"已保存 {saved_count} 张底片到 {output_dir}")
    return saved_count


def main():
    parser = argparse.ArgumentParser(description='分割扫描底片文件中的单张底片')
    parser.add_argument('input', help='输入的TIFF文件或包含TIFF文件的目录')
    parser.add_argument('-o', '--output', help='输出目录')
    parser.add_argument('-n', '--num-frames', type=int, default=None,
                        help='每条底片的帧数 (默认: 自动检测)')
    parser.add_argument('-e', '--expand', type=int, default=20,
                        help='每帧往外扩的像素数 (默认: 20)')
    parser.add_argument('--debug', action='store_true', help='输出调试信息')

    args = parser.parse_args()

    input_path = Path(args.input)

    if input_path.is_file():
        detect_frames(
            input_path, args.output,
            n_frames=args.num_frames,
            expand=args.expand,
            debug=args.debug
        )
    elif input_path.is_dir():
        tiff_files = sorted(input_path.glob('*.tif')) + sorted(input_path.glob('*.tiff'))
        for tiff_file in tiff_files:
            print(f"\n处理: {tiff_file.name}")
            try:
                detect_frames(
                    tiff_file, args.output,
                    n_frames=args.num_frames,
                    expand=args.expand,
                    debug=args.debug
                )
            except Exception as e:
                print(f"  错误: {e}")
    else:
        print(f"错误: {input_path} 不是有效的文件或目录")


if __name__ == '__main__':
    main()
