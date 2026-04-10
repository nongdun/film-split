#!/usr/bin/env python3
"""
底片分割脚本
基于暗比法和几何过滤的胶片扫描件分割算法

Author: zhubai <nongdun@gmail.com>
Date:   2026-04-11
Version: 1.1.0
"""

import argparse
import shutil
import subprocess
import numpy as np
from PIL import Image
from pathlib import Path
from itertools import combinations


def _detect_imagemagick():
    """探测系统 ImageMagick：优先 magick (v7)，其次 convert (v6)"""
    for cmd in ("magick", "convert"):
        if shutil.which(cmd):
            return cmd
    return None

_IM_CMD = _detect_imagemagick()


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

    content_aspect = content_h / content_w if content_w > 0 else 0

    # 检查列方向是否有明显的间隙（竖排特征：多列之间有白色分隔带）
    strip_region_col = dr_col[col_left:col_right + 1]
    gap_cols = np.where(strip_region_col == 0)[0]

    # 检查行方向是否有明显的间隙（横排特征：多行之间有白色分隔带）
    strip_region_row = dr_row[row_top:row_bottom + 1]
    gap_rows = np.where(strip_region_row == 0)[0]

    # 竖排判定：列方向有明显的间隙，且内容区域窄而高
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

        return "vertical", strips, (col_left, col_right, row_top, row_bottom)

    # 单条竖排识别：无列间隙但内容高宽比 > 2.0
    if len(gap_cols) == 0 and content_aspect > 2.0:
        return "vertical", [(col_left, col_right)], (col_left, col_right, row_top, row_bottom)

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
    """裁剪帧四边多余的白边"""
    arr = np.array(img)
    gray = arr.mean(axis=2) if arr.ndim == 3 else arr
    h, w = gray.shape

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


def _save_frame_im(src_path, crop_box, out_path, rotate=False, negate=False):
    """用 ImageMagick 一条命令完成 auto-orient → crop → rotate → save"""
    left, top, right, bottom = crop_box
    w = right - left
    h = bottom - top
    crop_spec = f"{w}x{h}+{left}+{top}"

    cmd = [_IM_CMD]
    if _IM_CMD == "magick":
        cmd.append("convert")
    cmd += [str(src_path), "-auto-orient",
            "-crop", crop_spec, "+repage"]
    if rotate:
        cmd += ["-rotate", "-90"]
    if negate:
        cmd += ["-negate"]
    cmd += ["-compress", "None", str(out_path)]
    subprocess.run(cmd, check=True, capture_output=True)


def _convert_to_jpeg_im(tif_path, jpeg_path, negate=False):
    """用 ImageMagick 将 TIFF 转为 JPEG"""
    cmd = [_IM_CMD]
    if _IM_CMD == "magick":
        cmd.append("convert")
    cmd += [str(tif_path)]
    if negate:
        cmd += ["-negate"]
    cmd += ["-quality", "100", str(jpeg_path)]
    subprocess.run(cmd, check=True, capture_output=True)


def _make_contact_sheet(output_dir):
    """用 montage 生成 contact sheet 缩略图总览"""
    tifs = sorted(Path(output_dir).glob("*.tif"))
    if not tifs:
        return
    sheet_path = Path(output_dir) / "contact_sheet.jpg"
    montage_cmd = "montage"
    if _IM_CMD == "magick":
        montage_cmd = "magick"
    cmd = [montage_cmd]
    if montage_cmd == "magick":
        cmd.append("montage")
    cmd += [str(f) for f in tifs]
    cmd += ["-geometry", "400x+4+4", "-tile", "6x", str(sheet_path)]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"Contact sheet: {sheet_path}")


def _negate_frames(output_dir):
    """用 mogrify 批量反相目录内所有 TIFF"""
    tifs = sorted(Path(output_dir).glob("*.tif"))
    if not tifs:
        return
    if _IM_CMD == "magick":
        cmd = ["magick", "mogrify"]
    else:
        mogrify = shutil.which("mogrify")
        if not mogrify:
            print("警告: 未找到 mogrify，跳过 negate")
            return
        cmd = ["mogrify"]
    cmd += ["-negate"] + [str(f) for f in tifs]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"已反相 {len(tifs)} 张底片")


def _trim_crop_box(arr, crop_box, max_trim_ratio=0.45, threshold=248, margin=2):
    """用 numpy 在已加载的 arr 上计算 trim，返回收紧后的 crop_box"""
    left, top, right, bottom = crop_box
    region = arr[top:bottom, left:right]
    gray = region.mean(axis=2) if region.ndim == 3 else region
    h, w = gray.shape

    t = 0
    for r in range(h):
        if gray[r, :].mean() < threshold:
            break
        t += 1
    b = 0
    for r in range(h - 1, -1, -1):
        if gray[r, :].mean() < threshold:
            break
        b += 1
    l = 0
    for c in range(w):
        if gray[:, c].mean() < threshold:
            break
        l += 1
    ri = 0
    for c in range(w - 1, -1, -1):
        if gray[:, c].mean() < threshold:
            break
        ri += 1

    max_h = int(h * max_trim_ratio)
    max_w = int(w * max_trim_ratio)
    t = min(max(t - margin, 0), max_h)
    b = min(max(b - margin, 0), max_h)
    l = min(max(l - margin, 0), max_w)
    ri = min(max(ri - margin, 0), max_w)

    return (left + l, top + t, right - ri, bottom - b)


def _find_dark_regions(mean_1d, start, end, thresh, min_w):
    """在mean_1d[start..end]中找暗区，返回(start, end)列表"""
    dark = mean_1d < thresh
    regions = []
    in_dark = False
    s = 0
    for r in range(start, end + 1):
        if dark[r] and not in_dark:
            s = r
            in_dark = True
        elif not dark[r] and in_dark:
            regions.append((s, r - 1))
            in_dark = False
    if in_dark:
        regions.append((s, end))
    return [(s, e) for s, e in regions if e - s + 1 >= min_w]


def _search_local_min_gap(mean_1d, center, radius=200, dark_thresh=50, min_w=5):
    """在center附近搜索mean_1d局部最小值区域作为间隙"""
    lo = max(0, center - radius)
    hi = min(len(mean_1d) - 1, center + radius)
    if lo >= hi:
        return None
    region = mean_1d[lo:hi + 1]
    min_idx = int(np.argmin(region))
    min_val = region[min_idx]
    if min_val > dark_thresh:
        return None
    abs_min = lo + min_idx
    expand_thresh = min_val + 15
    gs = abs_min
    while gs > lo and mean_1d[gs - 1] < expand_thresh:
        gs -= 1
    ge = abs_min
    while ge < hi and mean_1d[ge + 1] < expand_thresh:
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
            if nw > ce - cs + 1:
                candidates[i] = new_region
            return
    candidates.append(new_region)


def _refine_wide_gaps(gaps, mean_1d):
    """修正过宽的间隙区域。
    当帧内容渐暗/渐亮（片头片尾）时，间隙检测会把渐变区域也纳入，
    导致间隙比实际宽。在过宽间隙内用滑动窗口找最暗的子区域作为真实间隙。
    """
    if len(gaps) < 2:
        return gaps
    widths = [e - s + 1 for s, e in gaps]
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
        best_start = s
        best_sum = float('inf')
        for ws in range(s, e - ref_w + 2):
            window_sum = mean_1d[ws:ws + ref_w].sum()
            if window_sum < best_sum:
                best_sum = window_sum
                best_start = ws
        refined.append((best_start, best_start + ref_w - 1))
    return refined


def _geometric_filter(candidates, ct, cb, n_gaps, content_length=None, n_frames=None,
                      max_std=400):
    """从candidates中选n_gaps个间隙，使帧高最均匀
    fh_lo/fh_hi 根据 content_length/n_frames 动态计算
    """
    if len(candidates) < n_gaps:
        return None, float('inf')

    # 动态计算帧尺寸范围
    if content_length is not None and n_frames is not None and n_frames > 0:
        estimated = content_length / n_frames
        fh_lo = max(800, int(estimated * 0.6))
        fh_hi = int(estimated * 1.4)
    else:
        # fallback: 用ct/cb推算
        total = cb - ct
        if n_gaps > 0:
            estimated = total / (n_gaps + 1)
            fh_lo = max(800, int(estimated * 0.6))
            fh_hi = int(estimated * 1.4)
        else:
            fh_lo = 800
            fh_hi = total

    # 限制组合数量：如果candidates太多只保留最宽的前20个
    if len(candidates) > 20:
        sorted_by_width = sorted(candidates, key=lambda x: x[1] - x[0], reverse=True)
        candidates = sorted(sorted_by_width[:20], key=lambda x: x[0])
    best_gaps, best_std = None, float('inf')
    for combo in combinations(range(len(candidates)), n_gaps):
        gap_centers = sorted([(candidates[i][0] + candidates[i][1]) // 2 for i in combo])
        frame_sizes = []
        prev = ct
        for gc in gap_centers:
            frame_sizes.append(gc - prev)
            prev = gc
        frame_sizes.append(cb - prev)
        if not all(fh_lo < fh < fh_hi for fh in frame_sizes):
            continue
        std = np.std(frame_sizes)
        if std < best_std:
            best_std = std
            best_gaps = [candidates[i] for i in combo]
    if best_gaps is not None and best_std <= max_std:
        return best_gaps, best_std
    return None, float('inf')


def _split_frames_1d(mean_1d, n_frames=None):
    """方向无关的一维分帧函数。
    mean_1d: 沿分帧轴的均值（竖排传mean(axis=1)，横排传mean(axis=0)）
    n_frames: None=自动检测，整数=指定帧数
    返回: [(start, end), ...] 帧边界列表
    """
    length = len(mean_1d)

    # 动态检测内容边界
    ct = 0
    for r in range(length):
        if mean_1d[r] < 200:
            ct = r
            break
    cb = length - 1
    for r in range(length - 1, -1, -1):
        if mean_1d[r] < 200:
            cb = r
            break

    content_len = cb - ct
    if content_len <= 0:
        return [(0, length - 1)]

    border_margin = max(50, int(content_len * 0.01))
    max_gap_w = 500

    # === 第1步：收集候选间隙（累积所有阈值） ===
    wide_candidates = []   # MIN_W >= 30
    narrow_candidates = [] # MIN_W >= 10
    for thresh in [10, 20, 30, 40, 50]:
        regions_wide = _find_dark_regions(mean_1d, ct + border_margin, cb - border_margin, thresh, 30)
        regions_narrow = _find_dark_regions(mean_1d, ct + border_margin, cb - border_margin, thresh, 10)
        regions_wide = [(s, e) for s, e in regions_wide
                        if e - s + 1 <= max_gap_w and mean_1d[s:e + 1].min() < 15]
        regions_narrow = [(s, e) for s, e in regions_narrow
                          if e - s + 1 <= max_gap_w and mean_1d[s:e + 1].min() < 15]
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
            return [(ct, cb)]

        # 收集所有有效 (帧数, gaps, std) 方案
        valid_solutions = []
        max_possible = len(all_candidates) + 1
        for try_nf in range(max_possible, 0, -1):
            try_ngaps = try_nf - 1
            if try_ngaps == 0:
                if content_len < 5000:
                    valid_solutions.append((1, [], 0))
                continue
            gaps, std = _geometric_filter(all_candidates, ct, cb, try_ngaps,
                                          content_length=content_len, n_frames=try_nf)
            if gaps is not None:
                valid_solutions.append((try_nf, gaps, std))
            # 也尝试放宽限制
            if gaps is None or std > 300:
                gaps2, std2 = _geometric_filter(all_candidates, ct, cb, try_ngaps,
                                                content_length=content_len, n_frames=try_nf,
                                                max_std=500)
                if gaps2 is not None:
                    valid_solutions.append((try_nf, gaps2, std2))

        if not valid_solutions:
            return [(ct, cb)]

        # 优先选最多帧数；同帧数取最小std
        valid_solutions.sort(key=lambda x: (-x[0], x[2]))
        n_frames, best_gaps, _ = valid_solutions[0]
        if n_frames == 1:
            return [(ct, cb)]
    else:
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
            avg_spacing = content_len / n_frames
            gap_centers_known = sorted([(s + e) // 2 for s, e in candidates])
            predicted = []
            if len(gap_centers_known) >= 2:
                avg_gap_dist = np.mean(np.diff(gap_centers_known))
                pos = gap_centers_known[0] - avg_gap_dist
                while pos > ct + border_margin:
                    predicted.append(int(pos))
                    pos -= avg_gap_dist
                pos = gap_centers_known[-1] + avg_gap_dist
                while pos < cb - border_margin:
                    predicted.append(int(pos))
                    pos += avg_gap_dist
            else:
                for i in range(1, n_frames):
                    predicted.append(ct + int(i * avg_spacing))

            for pred_pos in predicted:
                if any(abs(pred_pos - (s + e) // 2) < avg_spacing * 0.3 for s, e in candidates):
                    continue
                found = _search_local_min_gap(mean_1d, pred_pos, radius=int(avg_spacing * 0.2))
                if found:
                    candidates.append(found)
            candidates.sort(key=lambda x: x[0])

        if len(candidates) < n_gaps:
            # fallback: 均分
            frame_size = length // n_frames
            return [(i * frame_size, (i + 1) * frame_size) for i in range(n_frames)]

        # 几何过滤
        best_gaps, _ = _geometric_filter(candidates, ct, cb, n_gaps,
                                         content_length=content_len, n_frames=n_frames)
        if best_gaps is None:
            best_gaps, _ = _geometric_filter(candidates, ct, cb, n_gaps,
                                             content_length=content_len, n_frames=n_frames,
                                             max_std=500)
        if best_gaps is None:
            frame_size = length // n_frames
            return [(i * frame_size, (i + 1) * frame_size) for i in range(n_frames)]

    # === 第3步：修正过宽间隙 ===
    best_gaps = _refine_wide_gaps(best_gaps, mean_1d)

    # === 第4步：用间隙中点作为分割位置 ===
    gap_centers = sorted([(s + e) // 2 for s, e in best_gaps])
    boundaries = [ct] + gap_centers + [cb]

    result = []
    for i in range(n_frames):
        t = boundaries[i]
        b = boundaries[i + 1]
        result.append((t, b))

    return result


def split_vertical_frames(gray_strip, n_frames=None):
    """竖排分帧：薄包装，沿行方向（axis=1 mean）分帧"""
    mean_1d = gray_strip.mean(axis=1)
    return _split_frames_1d(mean_1d, n_frames=n_frames)


def split_horizontal_frames(gray_strip, n_frames=None):
    """横排分帧：薄包装，沿列方向（axis=0 mean）分帧"""
    mean_1d = gray_strip.mean(axis=0)
    return _split_frames_1d(mean_1d, n_frames=n_frames)


def split_vertical(arr, strips, n_frames=None):
    """竖排M列×N行分割，返回 [crop_box, ...]"""
    gray = arr.mean(axis=2)
    frame_specs = []

    for col_start, col_end in strips:
        gray_strip = gray[:, col_start:col_end + 1]
        frames = split_vertical_frames(gray_strip, n_frames=n_frames)
        for (t, b) in frames:
            crop_box = (col_start, t, col_end + 1, b)
            frame_specs.append(crop_box)

    return frame_specs


def split_horizontal(arr, strips, n_frames=None):
    """横排1行×N列分割，返回 [crop_box, ...]"""
    gray = arr.mean(axis=2)
    frame_specs = []

    for row_start, row_end in strips:
        gray_strip = gray[row_start:row_end + 1, :]
        frames = split_horizontal_frames(gray_strip, n_frames=n_frames)
        for (l, r) in frames:
            crop_box = (l, row_start, r, row_end + 1)
            frame_specs.append(crop_box)

    return frame_specs


def detect_frames(image_path, output_dir=None, n_frames=None, debug=False,
                   contact_sheet=False, negate=False, jpeg=False):
    """检测并分割图像中的底片帧"""
    img = Image.open(image_path)
    arr = np.array(img)
    gray = arr.mean(axis=2)
    h, w = gray.shape

    if debug:
        print(f"图像尺寸: {w}x{h}")

    layout, strips, _ = detect_layout(arr)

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

    # 获取 crop 坐标
    if layout == "vertical":
        frame_boxes = split_vertical(arr, strips, n_frames=n_frames)
    else:
        frame_boxes = split_horizontal(arr, strips, n_frames=n_frames)

    # JPEG 输出目录
    jpeg_dir = None
    if jpeg:
        jpeg_dir = output_dir.parent / "jpg"
        jpeg_dir.mkdir(exist_ok=True)

    use_im = _IM_CMD is not None
    saved_count = 0

    for i, raw_box in enumerate(frame_boxes):
        # trim 白边（numpy 计算）
        trimmed_box = _trim_crop_box(arr, raw_box)
        tw = trimmed_box[2] - trimmed_box[0]
        th = trimmed_box[3] - trimmed_box[1]
        need_rotate = layout == "vertical" and th > tw

        out_path = output_dir / f"{base_name}_frame_{i + 1:03d}.tif"

        # 始终用 PIL 分割保存
        crop = img.crop(trimmed_box)
        if need_rotate:
            crop = crop.rotate(90, expand=True)
        crop.save(out_path, format='TIFF', compression='none')

        # JPEG 副本
        if jpeg:
            jpeg_path = jpeg_dir / f"{base_name}_frame_{i + 1:03d}.jpg"
            jpeg_img = crop
            if jpeg_img.mode == 'RGBA':
                jpeg_img = jpeg_img.convert('RGB')
            jpeg_img.save(jpeg_path, format='JPEG', quality=100)

        saved_count += 1

    print(f"已保存 {saved_count} 张底片到 {output_dir}")

    # negate: 用 IM 批量反相已保存的 TIFF
    if negate and use_im:
        _negate_frames(output_dir)

    if contact_sheet:
        if use_im:
            _make_contact_sheet(output_dir)
        else:
            print("提示: 生成 contact sheet 需要安装 ImageMagick")

    return saved_count


def main():
    parser = argparse.ArgumentParser(description='分割扫描底片文件中的单张底片')
    parser.add_argument('input', help='输入的TIFF文件或包含TIFF文件的目录')
    parser.add_argument('-o', '--output', help='输出目录')
    parser.add_argument('-n', '--num-frames', type=int, default=None,
                        help='每条底片的帧数 (默认: 自动检测)')
    parser.add_argument('--debug', action='store_true', help='输出调试信息')
    parser.add_argument('--contact-sheet', action='store_true',
                        help='生成 contact sheet 缩略图总览 (需要 ImageMagick)')
    parser.add_argument('--negate', action='store_true',
                        help='输出正像预览（负像→正像, 需要 ImageMagick）')
    parser.add_argument('--jpeg', action='store_true',
                        help='额外输出 JPEG 副本到 jpg/ 子目录')

    args = parser.parse_args()

    if args.negate and _IM_CMD is None:
        print("警告: --negate 需要安装 ImageMagick，将忽略此选项")
        args.negate = False

    if args.debug:
        if _IM_CMD:
            print(f"ImageMagick: {_IM_CMD} ({shutil.which(_IM_CMD)})")
        else:
            print("ImageMagick: 未检测到 (--contact-sheet/--negate 不可用)")

    input_path = Path(args.input)

    if input_path.is_file():
        detect_frames(
            input_path, args.output,
            n_frames=args.num_frames,
            debug=args.debug,
            contact_sheet=args.contact_sheet,
            negate=args.negate,
            jpeg=args.jpeg,
        )
    elif input_path.is_dir():
        tiff_files = sorted(input_path.glob('*.tif')) + sorted(input_path.glob('*.tiff'))
        for tiff_file in tiff_files:
            print(f"\n处理: {tiff_file.name}")
            try:
                detect_frames(
                    tiff_file, args.output,
                    n_frames=args.num_frames,
                    debug=args.debug,
                    contact_sheet=args.contact_sheet,
                    negate=args.negate,
                    jpeg=args.jpeg,
                )
            except Exception as e:
                print(f"  错误: {e}")
    else:
        print(f"错误: {input_path} 不是有效的文件或目录")


if __name__ == '__main__':
    main()
