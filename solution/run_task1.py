# -*- coding: utf-8 -*-
"""
任务一：棋盘格视频中的立方体投影与测距
=================================================
流程：
  1. 用原片前 7 秒（帧 0–167）标定相机内参与畸变系数
  2. 对回放段（帧 168–431）逐帧求位姿，叠加立方体并测距
  3. 在 7.5 s（帧 180）和 17.5 s（帧 420）验收帧输出测量指标
  4. 在 17.5 s 帧补一次尺度对照（格长 40 mm）

坐标约定（以棋盘印刷文字正向为准）：
  - 行从上到下 1–6，列从左到右 1–9（内角点 9×6）
  - 物理坐标原点 = 行1列1 的内角点，x 向右（列增大），y 向下（行增大）
  - findChessboardCornersSB 返回顺序：index0 = 物理(行6,列9)，index53 = 物理(行1,列1)
    → 映射：物理行 = 6 - detected_row，物理列 = 9 - detected_col
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

# ── 路径设置 ──────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]          # 仓库根目录
ASSETS = ROOT / "assets"
WORK = ROOT / "work"
TASK1_WORK = WORK / "task1"
RESULTS = ROOT / "results"

BOARD_VIDEO = ASSETS / "chessboard_104435_preview.mp4"
CALIB_NPZ = TASK1_WORK / "calibration.npz"

# ── 常量 ──────────────────────────────────────────────────
SQUARE_SIZE_MM = 20.0            # 实物格长 20 mm
SQUARE_SIZE_M = SQUARE_SIZE_MM / 1000.0
CUBE_EDGE_SQUARES = 2            # 立方体边长 = 2 格
CUBE_EDGE_MM = CUBE_EDGE_SQUARES * SQUARE_SIZE_MM   # 40 mm
PATTERN_SIZE = (9, 6)            # 内角点 9 列 × 6 行
N_ROWS, N_COLS = 6, 9            # 内角点行数 / 列数

# 立方体底面所在的四个实物内角点（行,列），行列从 1 开始
CUBE_BASE_CORNERS_RC = [(2, 4), (2, 6), (4, 4), (4, 6)]
# 棋盘图案中心（几何中心）：行 3.5，列 5
BOARD_CENTER_RC = (3.5, 5.0)


def rc_to_physical_mm(row: float, col: float) -> tuple:
    """物理(行,列) → 物理坐标(mm)。原点 = 行1列1，x 向右，y 向下。"""
    return ((col - 1) * SQUARE_SIZE_MM, (row - 1) * SQUARE_SIZE_MM, 0.0)


def rc_to_object_mm(row: float, col: float, z_mm: float = 0.0,
                    sq: float = SQUARE_SIZE_MM) -> tuple:
    """物理(行,列,z) → 标定/求解所用的物体坐标(mm)。
    sq 参数必须与 solvePnP 时使用的格长一致，否则尺度对照会失真。
    由于 findChessboardCornersSB 的返回顺序是 index0=物理(6,9)，
    物体坐标按 detected 顺序：x = detected_col * sq, y = detected_row * sq。
    """
    detected_col = N_COLS - col          # 9 - col
    detected_row = N_ROWS - row          # 6 - row
    return (detected_col * sq, detected_row * sq, z_mm)


# ── 标定 ──────────────────────────────────────────────────
def detect_corners_in_frame(bgr: np.ndarray):
    """检测单帧棋盘角点，返回 (found, corners_54x2) 或 (False, None)。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCornersSB(gray, PATTERN_SIZE)
    if not found or len(corners) != N_ROWS * N_COLS:
        return False, None
    return True, corners.reshape(-1, 2).astype(np.float32)  # OpenCV 要求 float32


def build_object_points() -> np.ndarray:
    """构造 54 个内角点的物体坐标（mm），与角点检测顺序一致。
    index k → detected_row = k//9, detected_col = k%9
    物体坐标 = (detected_col * 20, detected_row * 20, 0)
    """
    objp = np.zeros((N_ROWS * N_COLS, 3), dtype=np.float32)  # OpenCV 要求 float32
    for k in range(N_ROWS * N_COLS):
        dr, dc = divmod(k, N_COLS)
        objp[k] = (dc * SQUARE_SIZE_MM, dr * SQUARE_SIZE_MM, 0.0)
    return objp


def run_calibration(start: int, stop: int):
    """从前 7 秒选帧标定，返回 (K, dist, used_frame_indices, per_frame_rms)。"""
    objp = build_object_points()
    obj_points, img_points, used = [], [], []

    cap = cv2.VideoCapture(str(BOARD_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for idx in range(start, stop):
        ok, frame = cap.read()
        if not ok:
            break
        found, corners = detect_corners_in_frame(frame)
        if found:
            obj_points.append(objp.copy())
            img_points.append(corners)
            used.append(idx)
    cap.release()

    if len(used) < 10:
        raise RuntimeError(f"标定可用帧不足（仅 {len(used)} 帧）")

    # 标定：使用全部有效帧，保证视角多样性
    image_size = (640, 360)  # (宽, 高)
    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, image_size, None, None
    )

    # 计算每帧重投影 RMS
    per_frame_rms = []
    for i, (op, ip) in enumerate(zip(obj_points, img_points)):
        proj, _ = cv2.projectPoints(op, rvecs[i], tvecs[i], K, dist)
        proj = proj.reshape(-1, 2)
        err = np.sqrt(np.mean(np.sum((proj - ip) ** 2, axis=1)))
        per_frame_rms.append((used[i], err))

    print(f"标定完成：{len(used)} 帧，总 RMS = {ret:.4f} px")
    print(f"  内参 K:\n{K}")
    print(f"  畸变系数 dist: {dist.ravel()}")
    return K, dist.ravel(), used, per_frame_rms, ret


def save_calibration(K, dist, path: Path):
    """保存标定参数为 NPZ（供 lab.inputs.load_calibration 读取）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        K=K,
        dist=dist,
        image_size=np.array([640, 360]),  # (宽, 高)
        square_size_m=SQUARE_SIZE_M,
    )
    print(f"标定参数已保存到 {path}")


# ── 位姿与立方体 ──────────────────────────────────────────
def solve_pose_and_cube(corners_2d, K, dist, square_size_mm=SQUARE_SIZE_MM):
    """求解位姿并返回立方体投影、距离指标。
    返回 dict: rvec, tvec, R, cube_bottom_3d, cube_top_3d, cube_lines_2d,
              depth_m, distance_m, diff_m, rmse_px, valid
    """
    # 与角点检测顺序一致的物体坐标
    objp = np.zeros((N_ROWS * N_COLS, 3), dtype=np.float32)  # OpenCV 要求 float32
    for k in range(N_ROWS * N_COLS):
        dr, dc = divmod(k, N_COLS)
        objp[k] = (dc * square_size_mm, dr * square_size_mm, 0.0)

    ok, rvec, tvec = cv2.solvePnP(objp, corners_2d, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return {"valid": False}

    R, _ = cv2.Rodrigues(rvec)

    # 重投影 RMS
    proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
    proj = proj.reshape(-1, 2)
    rmse = float(np.sqrt(np.mean(np.sum((proj - corners_2d) ** 2, axis=1))))

    # 棋盘图案中心（物理 行3.5,列5 → 物体坐标），格长必须与角点一致
    center_obj = np.array(
        rc_to_object_mm(BOARD_CENTER_RC[0], BOARD_CENTER_RC[1], 0.0, sq=square_size_mm),
        dtype=np.float32)
    center_cam = R @ center_obj + tvec.flatten()
    depth_m = float(center_cam[2] / 1000.0)                     # 光轴深度 Z（m）
    distance_m = float(np.linalg.norm(center_cam) / 1000.0)      # 直线距离 D（m）
    diff_m = distance_m - depth_m                                # 两种读数的差值 D−Z
    # 偏离光轴的横向距离 = √(D²−Z²)
    lateral_m = float(np.sqrt(max(distance_m**2 - depth_m**2, 0.0)))

    # ── 立方体 3D 角点（同样使用当前格长）──
    bottom_obj = []
    for (r, c) in CUBE_BASE_CORNERS_RC:
        bottom_obj.append(rc_to_object_mm(r, c, 0.0, sq=square_size_mm))
    bottom_obj = np.array(bottom_obj, dtype=np.float32)  # 4×3

    # 判断 z 正方向是否朝向相机：board 法向 = R @ (0,0,1)
    normal_cam = R @ np.array([0.0, 0.0, 1.0])
    # 相机坐标 z 轴朝向场景（远离相机），若 normal_cam[2] > 0 则 +z_obj 朝向场景内部
    # 可见侧 = 朝向相机 = -z_obj 方向（当 normal_cam[2] > 0）
    z_sign = -1.0 if normal_cam[2] > 0 else 1.0
    top_obj = bottom_obj.copy()
    top_obj[:, 2] += z_sign * CUBE_EDGE_MM

    # 世界 3D → 像素
    def project(pts3d):
        p, _ = cv2.projectPoints(pts3d, rvec, tvec, K, dist)
        return p.reshape(-1, 2)

    bottom_2d = project(bottom_obj)
    top_2d = project(top_obj)

    # 立方体 12 条棱的 2D 线段
    cube_lines = []
    for i in range(4):
        cube_lines.append((bottom_2d[i], bottom_2d[(i + 1) % 4]))   # 底面 4 条
        cube_lines.append((top_2d[i], top_2d[(i + 1) % 4]))         # 顶面 4 条
        cube_lines.append((bottom_2d[i], top_2d[i]))                # 侧棱 4 条

    valid = rmse < 5.0  # 重投影 RMS 超过 5 px 认为位姿异常

    return {
        "valid": valid,
        "rvec": rvec, "tvec": tvec, "R": R,
        "bottom_2d": bottom_2d, "top_2d": top_2d, "cube_lines": cube_lines,
        "depth_m": depth_m, "distance_m": distance_m, "diff_m": diff_m,
        "lateral_m": lateral_m,
        "rmse_px": rmse,
    }


# ── 回放视频生成 ──────────────────────────────────────────
def generate_playback(K, dist, start: int, stop: int, out_path: Path):
    """生成叠加立方体与测距信息的回放视频。"""
    cap = cv2.VideoCapture(str(BOARD_VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(3)), int(cap.get(4))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    measurements = []  # 记录每帧的测量值
    invalid_frames = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for idx in range(start, stop):
        ok, frame = cap.read()
        if not ok:
            break
        found, corners = detect_corners_in_frame(frame)
        display = frame.copy()

        if found:
            result = solve_pose_and_cube(corners, K, dist)
            if result["valid"]:
                # 绘制立方体线框（绿色）
                for (p1, p2) in result["cube_lines"]:
                    pt1 = tuple(np.round(p1).astype(int))
                    pt2 = tuple(np.round(p2).astype(int))
                    cv2.line(display, pt1, pt2, (0, 255, 0), 2, cv2.LINE_AA)
                # 顶面用不同颜色（蓝色）标记
                for i in range(4):
                    pt1 = tuple(np.round(result["top_2d"][i]).astype(int))
                    pt2 = tuple(np.round(result["top_2d"][(i + 1) % 4]).astype(int))
                    cv2.line(display, pt1, pt2, (255, 100, 0), 2, cv2.LINE_AA)

                # 显示距离
                dist_text = f"Dist: {result['distance_m']:.4f} m"
                cv2.putText(display, dist_text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                depth_text = f"Depth: {result['depth_m']:.4f} m"
                cv2.putText(display, depth_text, (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

                measurements.append({
                    "frame": idx, "time_s": idx / fps,
                    "depth_m": result["depth_m"],
                    "distance_m": result["distance_m"],
                    "diff_m": result["diff_m"],
                    "rmse_px": result["rmse_px"],
                    "valid": True,
                })
            else:
                # 位姿无效：隐藏线框，标记该帧
                cv2.putText(display, "POSE INVALID", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
                invalid_frames.append(idx)
                measurements.append({
                    "frame": idx, "time_s": idx / fps,
                    "depth_m": None, "distance_m": None,
                    "diff_m": None, "rmse_px": None, "valid": False,
                })
        else:
            cv2.putText(display, "NO BOARD DETECTED", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            invalid_frames.append(idx)
            measurements.append({
                "frame": idx, "time_s": idx / fps,
                "depth_m": None, "distance_m": None,
                "diff_m": None, "rmse_px": None, "valid": False,
            })

        # 帧号显示
        cv2.putText(display, f"Frame {idx}", (w - 150, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        writer.write(display)

    cap.release()
    writer.release()
    print(f"回放视频已生成: {out_path}")
    print(f"  有效帧: {sum(1 for m in measurements if m['valid'])}/{len(measurements)}")
    if invalid_frames:
        print(f"  无效帧: {invalid_frames}")
    return measurements, invalid_frames


# ── 验收帧截图 ────────────────────────────────────────────
def capture_validation_frame(K, dist, frame_idx: int, out_path: Path, square_size_mm=SQUARE_SIZE_MM):
    """在指定帧求位姿并保存截图，返回测量结果。"""
    cap = cv2.VideoCapture(str(BOARD_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"无法读取帧 {frame_idx}")

    found, corners = detect_corners_in_frame(frame)
    if not found:
        raise RuntimeError(f"帧 {frame_idx} 未检出棋盘角点")

    result = solve_pose_and_cube(corners, K, dist, square_size_mm)
    display = frame.copy()

    if result["valid"]:
        # 绘制立方体（绿色底面，蓝色顶面）
        for (p1, p2) in result["cube_lines"]:
            pt1 = tuple(np.round(p1).astype(int))
            pt2 = tuple(np.round(p2).astype(int))
            cv2.line(display, pt1, pt2, (0, 255, 0), 2, cv2.LINE_AA)
        for i in range(4):
            pt1 = tuple(np.round(result["top_2d"][i]).astype(int))
            pt2 = tuple(np.round(result["top_2d"][(i + 1) % 4]).astype(int))
            cv2.line(display, pt1, pt2, (255, 100, 0), 2, cv2.LINE_AA)

        # 标注测量值
        info = [
            f"Frame {frame_idx} (t={frame_idx/24:.1f}s, sq={square_size_mm:.0f}mm)",
            f"Optical depth: {result['depth_m']:.4f} m",
            f"Straight dist: {result['distance_m']:.4f} m",
            f"Diff: {result['diff_m']:.4f} m",
            f"Reproj RMSE: {result['rmse_px']:.4f} px",
        ]
        for i, txt in enumerate(info):
            cv2.putText(display, txt, (10, 25 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), display)
    print(f"截图已保存: {out_path}")
    return result


# ── 尺度对照（17.5 s 帧，格长 40 mm）────────────────────
def scale_comparison(K, dist, frame_idx: int):
    """固定像素角点、内参、畸变，仅把格长从 20 改为 40 mm 重新求位姿。"""
    cap = cv2.VideoCapture(str(BOARD_VIDEO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"无法读取帧 {frame_idx}")

    found, corners = detect_corners_in_frame(frame)
    if not found:
        raise RuntimeError(f"帧 {frame_idx} 未检出角点")

    # 20 mm 结果
    r20 = solve_pose_and_cube(corners, K, dist, 20.0)
    # 40 mm 结果（单变量：仅改格长）
    r40 = solve_pose_and_cube(corners, K, dist, 40.0)

    return {
        "frame": frame_idx, "time_s": frame_idx / 24.0,
        "sq20": {"depth_m": r20["depth_m"], "distance_m": r20["distance_m"],
                 "diff_m": r20["diff_m"], "lateral_m": r20["lateral_m"],
                 "rmse_px": r20["rmse_px"]},
        "sq40": {"depth_m": r40["depth_m"], "distance_m": r40["distance_m"],
                 "diff_m": r40["diff_m"], "lateral_m": r40["lateral_m"],
                 "rmse_px": r40["rmse_px"]},
    }


# ── 主入口 ────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="任务一：立方体投影与测距")
    parser.add_argument("--start", type=int, default=168, help="回放起始帧")
    parser.add_argument("--stop", type=int, default=432, help="回放结束帧（排他）")
    parser.add_argument("--calib-start", type=int, default=0, help="标定起始帧")
    parser.add_argument("--calib-stop", type=int, default=168, help="标定结束帧（排他）")
    args = parser.parse_args()

    RESULTS.mkdir(parents=True, exist_ok=True)
    TASK1_WORK.mkdir(parents=True, exist_ok=True)

    # ── 1. 标定 ──
    print("=" * 60)
    print("步骤 1：相机标定")
    K, dist, used_frames, per_frame_rms, total_rms = run_calibration(
        args.calib_start, args.calib_stop
    )
    save_calibration(K, dist, CALIB_NPZ)

    # 保存标定参数文本
    with (RESULTS / "task1_calibration.txt").open("w", encoding="utf-8") as f:
        f.write(f"# 任务一标定参数\n# 图像尺寸: 640x360 (宽x高)\n")
        f.write(f"# 标定帧: {args.calib_start}-{args.calib_stop-1}，有效 {len(used_frames)} 帧\n")
        f.write(f"# 总重投影 RMS: {total_rms:.4f} px\n")
        f.write(f"# square_size_m: {SQUARE_SIZE_M}\n\n")
        f.write(f"K =\n{K}\n\n")
        f.write(f"dist = {dist}\n\n")
        f.write(f"used_frames = {used_frames}\n")
    print(f"标定参数文本已保存到 {RESULTS / 'task1_calibration.txt'}")

    # ── 2. 回放视频 ──
    print("=" * 60)
    print("步骤 2：生成立方体回放视频")
    out_video = TASK1_WORK / "task1_cube_playback.mp4"
    measurements, invalid_frames = generate_playback(K, dist, args.start, args.stop, out_video)

    # ── 3. 验收帧截图 ──
    print("=" * 60)
    print("步骤 3：验收帧截图")
    r_7_5 = capture_validation_frame(K, dist, 180,
        RESULTS / "task1_frame_180_7.5s.png")
    r_17_5 = capture_validation_frame(K, dist, 420,
        RESULTS / "task1_frame_420_17.5s.png")

    # ── 4. 尺度对照 ──
    print("=" * 60)
    print("步骤 4：尺度对照（17.5 s 帧）")
    comp = scale_comparison(K, dist, 420)

    # ── 5. 写 measurements.csv ──
    csv_path = RESULTS / "task1_measurements.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["source_frame", "time_s", "square_size_mm",
                         "optical_depth_m", "straight_distance_m",
                         "distance_minus_depth_m", "lateral_offset_m",
                         "reprojection_rmse_px"])
        # 7.5s / 20mm
        writer.writerow([180, 7.5, 20,
                         f"{r_7_5['depth_m']:.6f}", f"{r_7_5['distance_m']:.6f}",
                         f"{r_7_5['diff_m']:.6f}", f"{r_7_5['lateral_m']:.6f}",
                         f"{r_7_5['rmse_px']:.4f}"])
        # 17.5s / 20mm
        writer.writerow([420, 17.5, 20,
                         f"{r_17_5['depth_m']:.6f}", f"{r_17_5['distance_m']:.6f}",
                         f"{r_17_5['diff_m']:.6f}", f"{r_17_5['lateral_m']:.6f}",
                         f"{r_17_5['rmse_px']:.4f}"])
        # 17.5s / 40mm 尺度对照
        writer.writerow([420, 17.5, 40,
                         f"{comp['sq40']['depth_m']:.6f}",
                         f"{comp['sq40']['distance_m']:.6f}",
                         f"{comp['sq40']['diff_m']:.6f}",
                         f"{comp['sq40']['lateral_m']:.6f}",
                         f"{comp['sq40']['rmse_px']:.4f}"])
    print(f"测量记录已保存到 {csv_path}")

    # 打印汇总
    print("\n" + "=" * 60)
    print("测量汇总（正式 20 mm 格长）")
    print(f"  7.5s  (帧180): Z={r_7_5['depth_m']:.4f}m  D={r_7_5['distance_m']:.4f}m  "
          f"D-Z={r_7_5['diff_m']:.4f}m  横向={r_7_5['lateral_m']:.4f}m  rmse={r_7_5['rmse_px']:.4f}px")
    print(f"  17.5s (帧420): Z={r_17_5['depth_m']:.4f}m  D={r_17_5['distance_m']:.4f}m  "
          f"D-Z={r_17_5['diff_m']:.4f}m  横向={r_17_5['lateral_m']:.4f}m  rmse={r_17_5['rmse_px']:.4f}px")
    print("尺度对照（17.5s 帧，格长 40 mm）")
    print(f"  40mm: Z={comp['sq40']['depth_m']:.4f}m  D={comp['sq40']['distance_m']:.4f}m  "
          f"D-Z={comp['sq40']['diff_m']:.4f}m  横向={comp['sq40']['lateral_m']:.4f}m  "
          f"rmse={comp['sq40']['rmse_px']:.4f}px")
    ratio_z = comp['sq40']['depth_m'] / r_17_5['depth_m']
    ratio_d = comp['sq40']['distance_m'] / r_17_5['distance_m']
    print(f"  对比20mm: Z×{ratio_z:.4f}  D×{ratio_d:.4f}  (理论 2.0000)")

    # 保存完整逐帧数据（供后续分析）
    full_csv = TASK1_WORK / "task1_per_frame.csv"
    with full_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "time_s", "valid", "depth_m", "distance_m", "diff_m", "rmse_px"])
        for m in measurements:
            writer.writerow([
                m["frame"], f"{m['time_s']:.3f}", m["valid"],
                f"{m['depth_m']:.6f}" if m["depth_m"] else "",
                f"{m['distance_m']:.6f}" if m["distance_m"] else "",
                f"{m['diff_m']:.6f}" if m["diff_m"] else "",
                f"{m['rmse_px']:.4f}" if m["rmse_px"] else "",
            ])
    print(f"逐帧数据已保存到 {full_csv}")
    print("任务一完成。")


if __name__ == "__main__":
    main()
