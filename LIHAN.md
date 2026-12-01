- 请使用中文撰写所有文档
- 所有文档名字为日期-序号-修改内容.md(如0829-01-CV3s直射光数据集基础训练.md)
- 如果有对代码上的修改，请更新修改思路到LIHAN/DOC/修改 文件夹下
- 如果有新的训练，请更新训练计划到LIHAN/DOC/训练 文件夹下
- 单张卡上如果显存允许可以最多并行3个训练
- LIHAN文件夹和LIHAN.md需要全分支同步
- 新增脚本按 GOAL 或任务建子目录存放：`LIHAN/scripts/<任务标识>/`，如 `LIHAN/scripts/goal1108/`、`LIHAN/scripts/pipeline1107/`；同一任务的 core、fit、evaluate、selftest 等放同一子目录，不再直接放在 `LIHAN/scripts/` 根目录
  - 已有的根目录脚本保持原位，不迁移；文档与日志里记录的旧路径继续有效
  - 文档、README 中记录的命令必须写完整的子目录路径


## 训练输出规定
1. 输出请统一输出到 output 文件夹下。
2. 如果是冒烟测试请统一输出到 `output/smoke_test` 文件夹内。
3. 请输出为“日期-当日计数-数据集-特征”，如 `0712-01-CV3-GTligth_fixed_geo`。
4. 如果有 log 文件也请放在同目录内。
5. 实验 `README.md` 必须记录：完整渲染命令、source/model/iteration、渲染输出目录、日志、定量指标、代表图片/视频路径、四类可视化的目检结论以及最终 `PASS`/`FAILED` 结论。验收失败时必须保留 checkpoint、渲染、统计和日志，不得覆盖或删除失败结果。


## 四维终极评测体系（Stage 3 材质与光照分离主验收口径）
所有面向最终材质与光照分离目标的 Stage 3 及联合优化实验，在产物哈希冻结后**只读取一次 GT**（严禁用于训练调参、选档或早停），统一执行四维终极评测（标准脚本位于 `LIHAN/scripts/eval4d1128/`）：

1. **维度一 · 材质分离（核心）**
   - **Albedo 精度**：在 TEST15（400×400）固定有效前景掩码上，对比数据集 `albedo/` 真值（16-bit sRGB 解码至线性域并以原 Alpha 预乘 AREA 下采样，无材质泄露入训练），同时报告 **单标量尺度对齐（Scale-Invariant）**、**三通道尺度对齐（Channel-Aligned）** 与 **未对齐绝对误差** 三种口径的线性域 & sRGB 域 **PSNR / SSIM / LPIPS / MAE**。
   - **分区域与去阴影专项**：必须分别报告 **全前景 / 人体 / 足鞋 / 参考平台** 四个分区的 Albedo 指标；并利用动态光可见性 $V_{sun}$ 划分 **阴影区（$V_{sun}<0.5$）vs 直射亮区（$V_{sun}\ge 0.8$）**，报告**阴影区与亮区 Albedo 相对亮度比及误差差值（Shadow Residual Δ）**，直接量化阴影烘焙残留。
   - **Roughness 分布诊断**：记录分区域 Roughness 均值、P10/P50/P90 及近边界饱和率。
2. **维度二 · 光照分离（核心）**
   - **动态方向光**：与 `lights.json` GT 对比逐帧世界系单位光向（表面→光源）的 **Angular MAE（Mean / P50 / P90 / ≤5° 帧数）**，记录学得光强与 GT 标称强度之比。
   - **静态环境光（EnvMap）与分量解耦**：记录 `envmap.pth`/`envmap.hdr` 的均值、最大值、峰值比（max/mean）与色偏度（RGB 通道相对均值偏差）；统计 TEST15 渲染分量的 **Env / SUN / Indirect 能量占比** 与间接光峰值，监控残差泄漏。
3. **维度三 · 重建与重打光能力（应用与护栏）**
   - **原光照重建护栏**：TEST15 400×400 黑底全图与前景 **PSNR / SSIM / LPIPS**（PSNR 经 NumPy float64 独立复算核验）。
   - **Relighting 验收**：固定相机 360° 转灯与外部 HDR 替换的物理阴影/高光响应及材质/几何恒定性；若数据集具备 Blender 渲染的新光照真值 TEST15，则补充定量 Relight PSNR / SSIM / LPIPS。
4. **维度四 · 几何与表面精度（支撑）**
   - 严格沿用 `LIHAN/scripts/eldl_v3_eval.py` 冻结协议（固定 TEST15、400×400、有向条件 MAE + 缺失 180° 固定分母计罚 + 覆盖率）：**必须分区域报告全前景、人体、足鞋、参考平台** 的 **GS Normal MAE** 与 **Depth Normal MAE（expected depth）**，以及 expected 世界点距 MAE、≤2 cm 命中率与 Alpha IoU，严禁用全前景均值掩盖局部退化。
5. **标准产物与目检**：统一由 `LIHAN/scripts/eval4d1128/evaluate_4d.py` 产出 `metrics_4d.json`、`summary_4d.csv`、`manifest.json` 及代表帧（0010/0080/0150）四维可视化联系图（重建对比、Albedo 对齐与误差、光照分量与阴影可见性、分区域法线与误差）。




本项目在多个服务器上运行。执行命令前，应先确认当前服务器名称，并使用对应的 Conda 环境。
目前只在ushas服务器上进行开发

| 服务器名称 | Conda 环境            |
| ---------- | --------------------- |
| `mahadevi` | `lumimotion-mahadevi` |
| `minakshi` | `lumimotion-minakshi` |
| `parvati`  | `lumimotion-parvati`  |
| `ushas`    | `lumimotion-ushas`    |
| `garuda`   | `lumimotion-garuda`   |
| `venus`    | `lumimotion`          |

