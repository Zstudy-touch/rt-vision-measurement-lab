# 验收问卷 — 文本项可复制答案

> 上传项（*4、*6、*7、*9、*10、*11、*12、*13）直接传 `results/` 下对应文件即可。
> 下面只列需要手动粘贴到问卷文本框的内容。

---

## *2 个人 GitHub 工作分支链接

https://github.com/Zstudy-touch/rt-vision-measurement-lab/tree/work/rt-vision-measurement-lab

---

## *3 任务一 | 标定选帧与依据

参与标定的帧号为 0–167（前 7 秒，24 fps，共 168 帧），全部帧均成功检出 54 个内角点。选帧覆盖棋盘在画面中的不同位置和朝向：帧 0–20 为近距正面视角，棋盘充满画面；帧 21–80 相机拉远并侧移，棋盘左右倾斜约 15°–30°；帧 81–130 棋盘斜置在桌面，倾斜角度超过 40°；帧 131–167 为另一侧倾斜视角。相机运动使棋盘在画面中的位置、距离和倾角持续变化，全部帧参与标定可充分覆盖平移和旋转多样性，保证内参与畸变系数的鲁棒性。

---

## *5 任务一 | 立方体回放视频链接

https://github.com/Zstudy-touch/rt-vision-measurement-lab/blob/work/rt-vision-measurement-lab/results/task1_cube_playback.mp4

---

## *8 任务一 | 测距与重投影判断

两帧深度与直线距离差值不同的原因：差值等于棋盘中心偏离光轴的横向距离，即直线距离减光轴深度。7.5 秒时棋盘近距正面，中心几乎在光轴上，横向偏移仅约 1.5 mm，差值接近 0；17.5 秒时相机斜视棋盘，中心偏离光轴约 35 mm，直线距离比光轴深度大约 3.5 cm。

格长由 20 mm 临时改为 40 mm 后：光轴深度和直线距离均放大约 2.05 倍（理想值为 2.00 倍），差值同步放大；重投影均方根误差保持 0.2177 px 不变，因为像素角点、内参和畸变系数均未改变，仅物理尺度解释不同。位姿旋转不变，平移向量按比例缩放。比值略偏离 2.00 源于 solvePnP 迭代收敛的微小数值差异。

像素回投（重投影）只能检验角点检测与投影模型的内部一致性，不能验证绝对物理距离的正确性。若要核验实际距离，需要一项独立的物理参考：用卷尺或激光测距仪实测相机到棋盘的距离，或用另一组已知尺寸的标定物交叉验证，或用双目立体视觉独立三角化。

---

## *14 任务二 | 目标关联与参数取舍

黑屏结束后如何确认仍是同一辆车：一是从清晰视频核对目标外观——A 段为右侧黑色皮卡带后箱盖、B 段为中部红色轿车，黑屏前后颜色、车型和车道位置一致；二是空间连续性——Kalman 预测位置与恢复帧候选框中心距离在关联门限 120 px 内且最近邻匹配唯一；三是运动一致性——预测速度方向和大小与黑屏前趋势吻合无突变。先核对车辆身份，再比较位置误差。

皮卡片段选定设置 2（r_std=6 px，R×4）。依据是三个参考帧的 Kalman 总误差：设置 1 为 100.4 px，设置 2 为 37.5 px，设置 2 显著更优。原因是 R 较大时滤波器对噪声观测信任度降低，速度估计更平滑，黑屏期间外推更稳定；R 较小时过度拟合观测噪声，速度估计抖动大，预测精度反而更差。

这组参数在红车片段上的表现：黑屏参考帧 Kalman 误差帧 12 为 26.5 px、帧 16 为 12.6 px，恢复首帧仅 6.2 px，与皮卡片段表现一致。EMA 因零阶保持机制黑屏后恢复较慢（误差 70–103 px），Direct 在恢复帧误差最小（0.49 px）但黑屏段无输出。综合评价 Kalman（设置 2）在缺测段和恢复阶段均为最优选择。

---

## 上传项对照（直接传文件，无需粘贴）

| 问卷项 | 上传文件 |
| --- | --- |
| *4 自求标定参数 | results/task1_calibration.txt |
| *6 验收帧截图 | results/task1_frame_180_7.5s.png + results/task1_frame_420_17.5s.png |
| *7 测距与尺度对照表 | results/task1_measurements.csv |
| *9 轨迹对照图 | results/task2_caseA_traj_setting1.png + task2_caseA_traj_setting2.png + task2_caseB_traj.png |
| *10 恢复首帧截图 | results/task2_caseA_recovery_frame.png + task2_caseB_recovery_frame.png |
| *11 逐帧结果表 | results/task2_caseA_frames_setting1.csv + task2_caseA_frames_setting2.csv + task2_caseB_frames.csv |
| *12 参考帧中心与误差 | results/task2_reference_errors.csv |
| *13 恢复帧参数对照 | results/task2_recovery_comparison.csv |
