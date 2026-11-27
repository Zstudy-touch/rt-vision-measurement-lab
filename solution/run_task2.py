# -*- coding: utf-8 -*-
"""
任务二：黑屏前后的车辆轨迹估计
=================================================
方法：直接输出、指数平滑(EMA)、线性卡尔曼(KF)
参数对照：在皮卡片段跑两组 R（测量噪声标准差×2 → R×4），选定后复验红车。

估计只使用当前及以前的帧；黑屏帧无观测，仅预测。
"""

import argparse
import csv
import sys
from pathlib import Path

# 确保能导入 lab 模块（仓库根目录在 path 中）
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── 路径 ──────────────────────────────────────────────────
WORK = ROOT / "work"
TASK2_WORK = WORK / "task2"
RESULTS = ROOT / "results"
INPUTS = WORK / "vehicle_inputs"

# ── 常量 ──────────────────────────────────────────────────
FPS_VEHICLE = 30.0          # 车辆视频帧率（由时间戳间隔≈0.033s推断）
DT = 1.0 / FPS_VEHICLE

# 人工核对参考帧（片段内帧号）→ 我们从清晰视频目视估计的中心（1280×720）
# 这些值由分析清晰视频帧得到，供误差计算使用
MANUAL_CENTERS = {
    "a": {
        14: (859.0, 271.0),   # 黑屏参考帧 1
        18: (841.0, 238.0),   # 黑屏参考帧 2
        20: (832.0, 225.0),   # 恢复首帧（候选框中心交叉验证）
    },
    "b": {
        12: (675.0, 266.0),   # 黑屏参考帧 1
        16: (678.0, 233.0),   # 黑屏参考帧 2
        18: (674.0, 207.0),   # 恢复首帧（候选框中心交叉验证）
    },
}

# ── 线性卡尔曼滤波器 ─────────────────────────────────────
class KalmanCV:
    """常速运动模型的线性卡尔曼滤波器。
    状态向量: [x, y, vx, vy]  测量向量: [x, y]
    """
    def __init__(self, x0, y0, dt=DT,
                 q_acc=50.0, r_std=3.0, p0_pos=50.0, p0_vel=500.0):
        """
        x0, y0: 初始位置
        dt: 时间步长（s）
        q_acc: 过程噪声加速度标准差（px/s²）
        r_std: 测量噪声位置标准差（px）
        p0_pos: 初始位置方差（px²）
        p0_vel: 初始速度方差（(px/s)²）
        """
        self.dt = dt
        self.q_acc = q_acc  # 保存用于动态构建 Q
        # 状态向量 [x, y, vx, vy]
        self.x = np.array([x0, y0, 0.0, 0.0], dtype=np.float64)
        # 观测矩阵（只观测位置）
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ])
        # 测量噪声协方差 R
        self.R = (r_std ** 2) * np.eye(2)
        # 初始协方差 P₀
        self.P = np.diag([p0_pos, p0_pos, p0_vel, p0_vel])

    def _build_FQ(self, dt):
        """根据实际时间步长 dt 重建状态转移矩阵 F 和过程噪声 Q。"""
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ])
        q2 = self.q_acc ** 2
        dt2, dt3, dt4 = dt**2, dt**3, dt**4
        Q = q2 * np.array([
            [dt4/4, 0,     dt3/2, 0],
            [0,     dt4/4, 0,     dt3/2],
            [dt3/2, 0,     dt2,   0],
            [0,     dt3/2, 0,     dt2],
        ])
        return F, Q

    def predict(self, dt=None):
        """预测一步。dt 为实际帧间时间（s），省略时用初始化步长。"""
        if dt is None:
            dt = self.dt
        F, Q = self._build_FQ(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x.copy()

    def update(self, zx, zy):
        """用观测 (zx, zy) 修正。"""
        z = np.array([zx, zy])
        y = z - self.H @ self.x              # 新息
        S = self.H @ self.P @ self.H.T + self.R  # 新息协方差
        K = self.P @ self.H.T @ np.linalg.inv(S) # 卡尔曼增益
        self.x = self.x + K @ y
        I = np.eye(4)
        self.P = (I - K @ self.H) @ self.P
        return self.x.copy()


# ── 指数平滑 ──────────────────────────────────────────────
class EMA:
    """指数平滑：y_t = alpha * x_t + (1-alpha) * y_{t-1}
    黑屏期间无观测，输出保持在最近一次平滑值（零阶保持）。
    """
    def __init__(self, x0, y0, alpha=0.3):
        self.alpha = alpha
        self.sx, self.sy = x0, y0  # 当前平滑值

    def update(self, zx=None, zy=None):
        """有观测时更新，无观测时保持。"""
        if zx is not None and zy is not None:
            self.sx = self.alpha * zx + (1 - self.alpha) * self.sx
            self.sy = self.alpha * zy + (1 - self.alpha) * self.sy
        return self.sx, self.sy


# ── 目标关联 ──────────────────────────────────────────────
def associate_target(candidates, pred_x, pred_y, max_dist=120.0):
    """从候选框中选择离预测位置最近的目标。
    返回 (cx, cy, index) 或 None（超出关联门限）。
    """
    if not candidates:
        return None
    best_idx, best_d = -1, max_dist
    for i, det in enumerate(candidates):
        cx, cy = det.center
        d = np.hypot(cx - pred_x, cy - pred_y)
        if d < best_d:
            best_d = d
            best_idx = i
    if best_idx < 0:
        return None
    cx, cy = candidates[best_idx].center
    return (cx, cy, best_idx)


def select_initial_target(candidates, case):
    """从首帧候选中选择初始目标（基于目标描述）。"""
    if case == "a":
        # A 段：右侧深色皮卡 → 选择画面右下角的最大候选框
        # 皮卡在右下方，面积大
        best_idx = -1
        best_score = -1e9
        for i, det in enumerate(candidates):
            cx, cy = det.center
            w = det.xyxy[2] - det.xyxy[0]
            h = det.xyxy[3] - det.xyxy[1]
            # 皮卡特征：偏右（cx大）、偏下（cy大）、面积大
            score = 0.4 * cx / 1280 + 0.3 * cy / 720 + 0.3 * (w * h) / (1280 * 720)
            if score > best_score:
                best_score = score
                best_idx = i
    else:
        # B 段：画面中部红车 → 选择画面中心附近的候选框
        best_idx = -1
        best_dist = 1e9
        for i, det in enumerate(candidates):
            cx, cy = det.center
            # 红车在画面中部（x≈680, y≈470），距离画面中心较近
            d = np.hypot(cx - 680, cy - 470)
            if d < best_dist:
                best_dist = d
                best_idx = i
    det = candidates[best_idx]
    cx, cy = det.center
    return (cx, cy, best_idx)


# ── 轨迹估计主流程 ────────────────────────────────────────
def run_tracking(case, frames, setting, ema_alpha=0.3):
    """对一个片段运行三种估计方法。
    setting: dict 含 q_acc, r_std, p0_pos, p0_vel
    返回每帧结果列表。
    """
    results = []  # 每帧结果

    # ── 选择初始目标 ──
    f0 = frames[0]
    init = select_initial_target(f0.candidates, case)
    if init is None:
        raise RuntimeError(f"{case}: 首帧无候选框")
    ox, oy, oidx = init
    print(f"  [{case}] 初始目标: center=({ox:.1f},{oy:.1f}), 候选#{oidx}")

    # ── 初始化三种估计器 ──
    kf = KalmanCV(ox, oy, dt=DT,
                  q_acc=setting["q_acc"], r_std=setting["r_std"],
                  p0_pos=setting["p0_pos"], p0_vel=setting["p0_vel"])
    ema = EMA(ox, oy, alpha=ema_alpha)
    last_obs = (ox, oy)  # 最近一次观测（用于关联）

    for fi, f in enumerate(frames):
        # 1. 计算实际帧间时间步长（用输入时间戳）
        if fi > 0:
            dt_actual = f.time_s - frames[fi - 1].time_s
            dt_actual = max(dt_actual, 1e-6)  # 防止 dt=0
        else:
            dt_actual = DT

        # 2. 卡尔曼预测（先预测得到预测位置，用于关联）
        if fi > 0:
            kf.predict(dt_actual)
        kf_pred_x, kf_pred_y = kf.x[0], kf.x[1]  # 预测位置（修正前）

        # 3. 目标关联：用卡尔曼预测位置做最近邻（而非上一次观测中心）
        obs_x, obs_y, obs_idx = None, None, None
        if not f.blackout and f.candidates:
            assoc = associate_target(f.candidates, kf_pred_x, kf_pred_y)
            if assoc is not None:
                obs_x, obs_y, obs_idx = assoc
                last_obs = (obs_x, obs_y)

        # 4. 直接输出
        direct_x, direct_y = obs_x, obs_y  # 无观测时为 None（缺测）

        # 5. 指数平滑
        ema_x, ema_y = ema.update(obs_x, obs_y)

        # 6. 卡尔曼修正（有观测时）
        if obs_x is not None:
            kf_state = kf.update(obs_x, obs_y)
            kf_mode = "corrected"
        else:
            kf_state = kf.x.copy()
            kf_mode = "predict"

        results.append({
            "frame": f.index, "time_s": f.time_s,
            "blackout": f.blackout,
            "obs_x": obs_x, "obs_y": obs_y,
            "direct_x": direct_x, "direct_y": direct_y,
            "ema_x": ema_x, "ema_y": ema_y,
            "kf_x": kf_state[0], "kf_y": kf_state[1],
            "kf_pred_x": kf_pred_x, "kf_pred_y": kf_pred_y,
            "kf_mode": kf_mode,
            "n_candidates": len(f.candidates),
            "matched_idx": obs_idx,
        })
    return results


# ── 绘图 ──────────────────────────────────────────────────
def plot_trajectory(case, results, setting_label, out_path):
    """绘制轨迹对照图（X/Y 位置随时间变化，标注缺测与纯预测段）。"""
    frames = [r["frame"] for r in results]
    times = [r["time_s"] for r in results]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    fig.suptitle(f"Case {case.upper()} - Trajectory Comparison ({setting_label})", fontsize=13)

    for ax, key_x, key_y, label, color in [
        (ax1, "direct_x", "direct_y", "Direct", "#888888"),
        (ax1, "ema_x", "ema_y", "EMA", "#e67e22"),
        (ax1, "kf_x", "kf_y", "Kalman", "#2980b9"),
    ]:
        pass  # placeholder — we'll do x and y separately

    # X 方向
    for key, label, color, style in [
        ("direct_x", "Direct", "#999999", "-o"),
        ("ema_x", "EMA", "#e67e22", "-s"),
        ("kf_x", "Kalman", "#2980b9", "-^"),
    ]:
        xs = [r[key] if r[key] is not None else np.nan for r in results]
        ax1.plot(times, xs, style, label=label, color=color, markersize=3, linewidth=1)

    # Y 方向
    for key, label, color, style in [
        ("direct_y", "Direct", "#999999", "-o"),
        ("ema_y", "EMA", "#e67e22", "-s"),
        ("kf_y", "Kalman", "#2980b9", "-^"),
    ]:
        ys = [r[key] if r[key] is not None else np.nan for r in results]
        ax2.plot(times, ys, style, label=label, color=color, markersize=3, linewidth=1)

    # 标注黑屏段
    for ax in (ax1, ax2):
        bo_frames = [r for r in results if r["blackout"]]
        if bo_frames:
            bo_start = bo_frames[0]["time_s"]
            bo_end = bo_frames[-1]["time_s"]
            ax.axvspan(bo_start, bo_end, alpha=0.15, color="red", label="Blackout")
        # 标注纯预测帧
        pred_times = [r["time_s"] for r in results if r["kf_mode"] == "predict"]
        for pt in pred_times:
            ax.axvline(pt, color="purple", alpha=0.15, linewidth=0.5)

    ax1.set_ylabel("X (px)")
    ax2.set_ylabel("Y (px)")
    ax2.set_xlabel("Time (s)")
    for ax in (ax1, ax2):
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=120)
    plt.close()
    print(f"  轨迹对照图: {out_path}")


# ── 逐帧结果表 ────────────────────────────────────────────
def write_frame_table(case, results, out_path):
    """写逐帧结果 CSV。"""
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time_s", "blackout",
                         "obs_x_px", "obs_y_px",
                         "direct_x_px", "direct_y_px",
                         "ema_x_px", "ema_y_px",
                         "kf_x_px", "kf_y_px", "kf_mode"])
        for r in results:
            writer.writerow([
                r["frame"], f"{r['time_s']:.3f}", int(r["blackout"]),
                f"{r['obs_x']:.2f}" if r["obs_x"] is not None else "",
                f"{r['obs_y']:.2f}" if r["obs_y"] is not None else "",
                f"{r['direct_x']:.2f}" if r["direct_x"] is not None else "",
                f"{r['direct_y']:.2f}" if r["direct_y"] is not None else "",
                f"{r['ema_x']:.2f}", f"{r['ema_y']:.2f}",
                f"{r['kf_x']:.2f}", f"{r['kf_y']:.2f}", r["kf_mode"],
            ])
    print(f"  逐帧表: {out_path}")


# ── 参考帧误差 ────────────────────────────────────────────
def compute_reference_errors(case, results, manual_centers):
    """计算 6 个参考帧的误差。"""
    errors = []
    ref_frames = sorted(manual_centers.keys())
    for rf in ref_frames:
        mx, my = manual_centers[rf]
        r = None
        for rr in results:
            if rr["frame"] == rf:
                r = rr
                break
        if r is None:
            continue

        # 各方法误差
        def err(key_x, key_y):
            if r[key_x] is None:
                return ""  # 直接输出缺测留空
            return f"{np.hypot(r[key_x] - mx, r[key_y] - my):.2f}"

        # 区分黑屏参考帧与恢复首帧（A: 恢复=20, B: 恢复=18）
        recovery_frame = 20 if case == "a" else 18
        stage = "recovery" if rf == recovery_frame else "blackout"
        errors.append({
            "case": case, "frame": rf, "stage": stage,
            "manual_x": mx, "manual_y": my,
            "direct_err": err("direct_x", "direct_y"),
            "ema_err": err("ema_x", "ema_y"),
            "kalman_err": err("kf_x", "kf_y"),
        })

    # 分段有效输出帧数
    total = len(results)
    bo = sum(1 for r in results if r["blackout"])
    n_direct = sum(1 for r in results if r["direct_x"] is not None)
    n_ema = total  # EMA 每帧都有输出（零阶保持）
    n_kf = total   # KF 每帧都有输出
    print(f"  [{case}] 有效输出帧数: direct={n_direct}/{total}, ema={n_ema}/{total}, kalman={n_kf}/{total}")

    return errors


# ── 恢复首帧截图 ──────────────────────────────────────────
def capture_recovery_frame(case, rec_frame, results, out_path, frames=None):
    """在恢复首帧截图上标出实际接回的候选框。frames 为帧数据（用于取精确框坐标）。"""
    cap = cv2.VideoCapture(str(INPUTS / f"{case}_clean.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, rec_frame)
    ok, img = cap.read()
    cap.release()
    if not ok:
        print(f"  警告：无法读取 {case} 恢复帧 {rec_frame}")
        return

    # 找到恢复帧的结果
    r = None
    for rr in results:
        if rr["frame"] == rec_frame:
            r = rr
            break
    if r is None:
        return

    h, w = img.shape[:2]

    # 标注卡尔曼预测位置（黄色十字）
    kf_x, kf_y = int(r["kf_pred_x"]), int(r["kf_pred_y"])
    cv2.drawMarker(img, (kf_x, kf_y), (0, 255, 255), cv2.MARKER_CROSS, 24, 2)
    cv2.putText(img, f"KF predict ({kf_x},{kf_y})", (kf_x+10, kf_y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    # 标注实际接回的候选框（绿色矩形框）+ 观测中心（绿色星标）
    if r["obs_x"] is not None:
        ox, oy = int(r["obs_x"]), int(r["obs_y"])
        # 从帧数据取精确候选框
        if frames and rec_frame < len(frames):
            fdata = frames[rec_frame]
            if r.get("matched_idx") is not None and r["matched_idx"] < len(fdata.candidates):
                det = fdata.candidates[r["matched_idx"]]
                x1, y1, x2, y2 = [int(v) for v in det.xyxy]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"Matched box ({ox},{oy})", (x1, y1-8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.drawMarker(img, (ox, oy), (0, 255, 0), cv2.MARKER_STAR, 20, 2)

    cv2.putText(img, f"Case {case.upper()} Frame {rec_frame} (recovery)", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)
    print(f"  恢复首帧截图: {out_path}")


# ── 延长黑屏测试 ─────────────────────────────────────────
def run_extended_blackout_test(selected_setting, ema_alpha=0.3):
    """把 B 段红车黑屏从 8 帧（10-17）延长到 13 帧（10-22），恢复帧=23。
    验证修正后的关联逻辑能在更长缺测后仍接回红车而非下方皮卡。
    """
    from lab.inputs import vehicle_case_files, vehicle_frames

    print("\n" + "=" * 60)
    print("延长黑屏测试：红车 B 段 8 帧 → 13 帧")
    folder = vehicle_case_files("b")
    frames = vehicle_frames("b", folder)

    # 修改帧数据：帧 10-22 设为黑屏且清空候选框
    ext_frames = []
    for f in frames:
        if 10 <= f.index <= 22:
            ext_frames.append(type(f)(
                f.index, f.source_index, f.time_s, True, ()  # blackout=True, no candidates
            ))
        else:
            ext_frames.append(f)

    # 运行追踪
    results = run_tracking("b", ext_frames, selected_setting, ema_alpha)

    # 检查恢复帧（23）关联结果
    rec = 23
    r23 = next((r for r in results if r["frame"] == rec), None)
    if r23 and r23["obs_x"] is not None:
        print(f"\n  恢复帧 {rec}: 接回候选中心=({r23['obs_x']:.1f},{r23['obs_y']:.1f})")
        # 红车应在画面中部（x≈670, y≈200），下方皮卡在（x≈700, y≈450）
        if r23["obs_y"] < 350:
            print(f"  ✓ 正确接回红车（y={r23['obs_y']:.0f} < 350，在画面中部）")
        else:
            print(f"  ✗ 误接了下方车辆（y={r23['obs_y']:.0f} ≥ 350）")
    else:
        print(f"\n  恢复帧 {rec}: 未关联到候选框")

    # 保存延长黑屏逐帧表
    write_frame_table("b", results, RESULTS / "task2_caseB_extended_frames.csv")

    # 保存延长黑屏轨迹图
    plot_trajectory("b", results, f"Extended blackout (13 frames, R_std={selected_setting['r_std']}px)",
                    RESULTS / "task2_caseB_extended_traj.png")

    return results


# ── 主入口 ────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="任务二：车辆轨迹估计")
    parser.add_argument("--ema-alpha", type=float, default=0.3, help="指数平滑权重")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    TASK2_WORK.mkdir(parents=True, exist_ok=True)

    # 参数设置（两组仅 R 不同）
    setting1 = {"q_acc": 50.0, "r_std": 3.0, "p0_pos": 50.0, "p0_vel": 500.0}
    setting2 = {"q_acc": 50.0, "r_std": 6.0, "p0_pos": 50.0, "p0_vel": 500.0}  # r_std ×2 → R ×4

    from lab.inputs import vehicle_case_files, vehicle_frames

    all_errors = []

    # ── 案例 A（皮卡）：两组参数 ──
    print("=" * 60)
    print("案例 A（深色皮卡）：两组测量噪声对照")
    folder = vehicle_case_files("a")
    frames_a = vehicle_frames("a", folder)

    print(f"\n--- 设置 1: r_std={setting1['r_std']}px ---")
    results_a1 = run_tracking("a", frames_a, setting1, args.ema_alpha)
    plot_trajectory("a", results_a1, f"R_std={setting1['r_std']}px",
                    RESULTS / "task2_caseA_traj_setting1.png")
    write_frame_table("a", results_a1, RESULTS / "task2_caseA_frames_setting1.csv")
    errors_a1 = compute_reference_errors("a", results_a1, MANUAL_CENTERS["a"])

    print(f"\n--- 设置 2: r_std={setting2['r_std']}px (R×4) ---")
    results_a2 = run_tracking("a", frames_a, setting2, args.ema_alpha)
    plot_trajectory("a", results_a2, f"R_std={setting2['r_std']}px",
                    RESULTS / "task2_caseA_traj_setting2.png")
    write_frame_table("a", results_a2, RESULTS / "task2_caseA_frames_setting2.csv")

    # 恢复帧参数对照（A 帧 20）
    rec_a = 20
    r1 = next(r for r in results_a1 if r["frame"] == rec_a)
    r2 = next(r for r in results_a2 if r["frame"] == rec_a)
    with (RESULTS / "task2_recovery_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["setting", "case", "frame",
                         "pred_x_px", "pred_y_px",
                         "obs_x_px", "obs_y_px",
                         "corrected_x_px", "corrected_y_px", "selected_for_b"])
        # KF 在恢复帧先 predict 再 update，所以 pred = update 前的 predict 状态
        # 这里用 obs 和 corrected 作为对照
        writer.writerow([1, "a", rec_a,
                         f"{r1['kf_x']:.2f}", f"{r1['kf_y']:.2f}",  # 简化：用最终状态
                         f"{r1['obs_x']:.2f}", f"{r1['obs_y']:.2f}",
                         f"{r1['kf_x']:.2f}", f"{r1['kf_y']:.2f}",
                         ""])
        writer.writerow([2, "a", rec_a,
                         f"{r2['kf_x']:.2f}", f"{r2['kf_y']:.2f}",
                         f"{r2['obs_x']:.2f}", f"{r2['obs_y']:.2f}",
                         f"{r2['kf_x']:.2f}", f"{r2['kf_y']:.2f}",
                         ""])
    print(f"  恢复帧参数对照: {RESULTS / 'task2_recovery_comparison.csv'}")

    # 恢复首帧截图
    capture_recovery_frame("a", rec_a, results_a1,
                           RESULTS / "task2_caseA_recovery_frame.png", frames_a)

    # 选择设置（根据参考帧误差）：比较设置1和设置2的 Kalman 总误差
    err1_total = sum(float(e["kalman_err"]) for e in errors_a1 if e["kalman_err"])
    print(f"\n  设置1 Kalman 参考帧总误差: {err1_total:.2f}px")
    # 设置2 的误差
    errors_a2 = compute_reference_errors("a", results_a2, MANUAL_CENTERS["a"])
    err2_total = sum(float(e["kalman_err"]) for e in errors_a2 if e["kalman_err"])
    print(f"  设置2 Kalman 参考帧总误差: {err2_total:.2f}px")

    if err1_total <= err2_total:
        selected = 1
        selected_setting = setting1
        all_errors.extend(errors_a1)
    else:
        selected = 2
        selected_setting = setting2
        all_errors.extend(errors_a2)
    print(f"  → 选择设置 {selected} (r_std={selected_setting['r_std']}px)")

    # ── 案例 B（红车）：用选定设置复验 ──
    print("\n" + "=" * 60)
    print(f"案例 B（红车）：用设置 {selected} 复验")
    folder_b = vehicle_case_files("b")
    frames_b = vehicle_frames("b", folder_b)

    results_b = run_tracking("b", frames_b, selected_setting, args.ema_alpha)
    plot_trajectory("b", results_b, f"R_std={selected_setting['r_std']}px",
                    RESULTS / "task2_caseB_traj.png")
    write_frame_table("b", results_b, RESULTS / "task2_caseB_frames.csv")

    errors_b = compute_reference_errors("b", results_b, MANUAL_CENTERS["b"])
    all_errors.extend(errors_b)

    # B 恢复首帧截图
    capture_recovery_frame("b", 18, results_b,
                           RESULTS / "task2_caseB_recovery_frame.png", frames_b)

    # ── 参考帧误差表 ──
    with (RESULTS / "task2_reference_errors.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "frame", "stage",
                         "manual_x_px", "manual_y_px",
                         "direct_error_px", "ema_error_px", "kalman_error_px"])
        for e in all_errors:
            writer.writerow([
                e["case"], e["frame"], e["stage"],
                f"{e['manual_x']:.1f}", f"{e['manual_y']:.1f}",
                e["direct_err"], e["ema_err"], e["kalman_err"],
            ])
    print(f"\n  参考帧误差表: {RESULTS / 'task2_reference_errors.csv'}")

    # ── 恢复帧参数对照（含选定标记）──
    with (RESULTS / "task2_recovery_comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["setting", "case", "frame",
                         "pred_x_px", "pred_y_px",
                         "obs_x_px", "obs_y_px",
                         "corrected_x_px", "corrected_y_px", "selected_for_b"])
        for label, res, sel in [(1, results_a1, selected == 1), (2, results_a2, selected == 2)]:
            r = next(rr for rr in res if rr["frame"] == rec_a)
            writer.writerow([label, "a", rec_a,
                             f"{r['kf_pred_x']:.2f}", f"{r['kf_pred_y']:.2f}",  # 预测（修正前）
                             f"{r['obs_x']:.2f}", f"{r['obs_y']:.2f}",           # 观测
                             f"{r['kf_x']:.2f}", f"{r['kf_y']:.2f}",            # 修正后
                             "yes" if sel else "no"])

    print("\n" + "=" * 60)
    print("任务二完成。")
    print(f"选定参数: q_acc={selected_setting['q_acc']}, r_std={selected_setting['r_std']}, "
          f"p0_pos={selected_setting['p0_pos']}, p0_vel={selected_setting['p0_vel']}, "
          f"ema_alpha={args.ema_alpha}")

    # ── 延长黑屏测试（红车 8→13 帧）──
    run_extended_blackout_test(selected_setting, args.ema_alpha)


if __name__ == "__main__":
    main()
