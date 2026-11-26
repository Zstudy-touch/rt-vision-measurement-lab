# RT 视觉测量与状态估计

本节的两项任务共用这个仓库。任务一用实拍棋盘格视频自行标定，再叠加立方体并测距，任务二在车流片段中估计指定车辆的轨迹。

## 开始练习

1. 用你的 GitHub 账号打开仓库并 Fork，再在 WSL Ubuntu 中克隆自己的 Fork。
2. 进入仓库根目录，按下方说明检查素材。
3. 按[《开发管理》](https://gcnhkq914dqv.feishu.cn/wiki/Joxswv4PziPcdCkVL0McQKnhnAg)创建工作分支。

已有能运行 OpenCV、NumPy 和 Matplotlib 的 Python 环境可以继续使用。

```bash
python3 -c "import cv2, numpy, matplotlib"
python3 -m lab.check_inputs
```

缺少依赖时，可以用项目虚拟环境安装。WSL Ubuntu 若提示缺少 `ensurepip`，先安装 `python3-venv`。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lab.check_inputs
```

检查通过时，可读取任务一的前 168 帧标定素材和 264 帧回放片段，并能解包、读取任务二两个片段及其各 8 帧连续黑屏。检查命令验证素材与读取入口。

## 任务与素材

- [飞书《视觉测量与状态估计》](https://gcnhkq914dqv.feishu.cn/wiki/Jyb1we3zQiWfZlk3G8ucBJgFnbg)可先阅读原理和实拍示范，从「三、培训任务」开始动手。
- [任务一及测量记录模板](task1/)
- [任务二及验收记录模板](task2/)
- [素材清单](assets/)和[素材读取模块](lab/inputs.py)

运行产物可放在本地的 `work/`。在你自己的 README 中说明使用的输入、复跑命令和结果。需提交的文件可放到 `results/` 或给出评审人可直接访问的链接。两项任务可共用一个工作分支。工作分支和结果在飞书文章所链接的本节作业验收问卷提交。

---

## 任务一完成记录

### 输入
- `assets/chessboard_104435_preview.mp4`（640×360, 24 fps, 格长 20 mm）
- 标定帧范围：0–167（前 7 秒），回放帧范围：168–431（7.0–18.0 s）

### 复跑命令

```bash
python work/task1/run_task1.py                                        # 默认参数
python work/task1/run_task1.py --start 168 --stop 432                 # 指定回放段
python work/task1/run_task1.py --calib-start 0 --calib-stop 168       # 指定标定段
```

### 标定结果
- 使用全部 168 帧（0–167），总重投影 RMS = 0.1388 px
- 内参 K = [[575.0, 0, 301.9], [0, 573.1, 183.7], [0, 0, 1]]
- 畸变系数 dist = [0.079, 0.241, -0.00004, -0.0125, -2.189]

### 测量结果（20 mm 格长）
| 帧 | 时间 | 光轴深度(m) | 直线距离(m) | 差值(m) | 重投影RMSE(px) |
| --- | --- | --- | --- | --- | --- |
| 180 | 7.5 s | 1.2134 | 1.2149 | 0.0015 | 0.2309 |
| 420 | 17.5 s | 1.1854 | 1.2205 | 0.0351 | 0.2177 |

### 尺度对照（17.5 s 帧，格长 40 mm）
| 光轴深度(m) | 直线距离(m) | 差值(m) | 重投影RMSE(px) |
| --- | --- | --- | --- |
| 2.4256 | 2.5070 | 0.0813 | 0.2177 |

距离缩放比 ≈ 2.05×（理想为 2.00×，差值源于 solvePnP 迭代收敛微差）

### 产出文件
| 文件 | 说明 |
| --- | --- |
| `results/task1_calibration.txt` | 标定参数与选帧记录 |
| `results/task1_measurements.csv` | 测距与尺度对照表 |
| `results/task1_frame_180_7.5s.png` | 7.5 s 验收帧截图 |
| `results/task1_frame_420_17.5s.png` | 17.5 s 验收帧截图 |
| `work/task1/task1_cube_playback.mp4` | 立方体回放视频 |
| `work/task1/calibration.npz` | 标定参数 NPZ |

---

## 任务二完成记录

### 输入
- `assets/task2_vehicle_materials.zip`（解包到 `work/vehicle_inputs/`）
- A 段：右侧深色皮卡（原片帧 270–305），B 段：中部红车（原片帧 791–827）

### 复跑命令

```bash
python work/task2/run_task2.py                    # 两组R对照 + 红车复验
python work/task2/run_task2.py --ema-alpha 0.3    # 自定义平滑权重
```

### 参数设置
| 参数 | 值 | 说明 |
| --- | --- | --- |
| EMA α | 0.3 | 指数平滑权重 |
| q_acc (Q) | 50.0 px/s² | 过程噪声加速度标准差 |
| r_std (R) | 3.0 px / 6.0 px | 设置1 / 设置2（选定设置2） |
| P₀ pos | 50.0 px² | 初始位置方差 |
| P₀ vel | 500.0 (px/s)² | 初始速度方差 |

### 选定依据
- A 段两组 Kalman 参考帧总误差：设置1 = 100.4 px，设置2 = 37.5 px
- 选定设置 2（r_std=6px, R×4），红车复验使用相同参数

### 产出文件
| 文件 | 说明 |
| --- | --- |
| `results/task2_caseA_traj_setting1.png` | A 段轨迹对照（设置1） |
| `results/task2_caseA_traj_setting2.png` | A 段轨迹对照（设置2） |
| `results/task2_caseB_traj.png` | B 段轨迹对照 |
| `results/task2_caseA_recovery_frame.png` | A 段恢复首帧截图 |
| `results/task2_caseB_recovery_frame.png` | B 段恢复首帧截图 |
| `results/task2_reference_errors.csv` | 六个参考帧误差表 |
| `results/task2_recovery_comparison.csv` | 恢复帧参数对照 |
| `results/task2_caseA_frames_setting*.csv` | A 段逐帧表 |
| `results/task2_caseB_frames.csv` | B 段逐帧表 |
