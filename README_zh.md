# 靶向人源 IL-7Rα 的多预言机正交共识小结合蛋白从头设计

**[English (英文主页)](README.md) | [简体中文](README_zh.md)**

本仓库呈现靶向人源白细胞介素-7 受体 $\alpha$ 胞外结构域（**IL-7Rα**，UniProt `P16871-1`，残基 `Glu21–Asp239`）的无半胱氨酸小结合蛋白（Minibinder）从头设计、逐步表面精修与五模型正交结构验证体系。其余六个治疗性受体与细胞因子赛道（`EGFR`、`TNF-α`、`GLP-1R`、`TfR1`、`TL1A` 与 `TNFR1`）的工程实现与数据独立归档于 [`other_tracks/`](other_tracks/) 目录。

---

## 核心学术主图 (Main Figures)

### 图 1 | 端到端多范式生成、三步精修与五预言机正交验证架构

![图 1：端到端计算架构与分步精修效果](docs/figures/main_fig0_pipeline_architecture.png)

**图 1.** 计算蛋白质设计、逐步表面精修与多预言机正交验证全流程。**(A)** 四阶段方法学与工具架构：**阶段 I（靶点构象与空间位阻锁定）** 基于 9 组实验晶体构象塑性分析，将 `3DI3` 链 B 工程突变 `Thr46` 回补为野生型 `Ile66`（`3DI3_B_WT_I66`），锚定 16 个 IL-7 正构表位残基与核心热点三联体（`Val58 / Leu80 / Tyr139`），并建立 4 处 N-糖基化盾（`N29/N131` $\ge 8\text{ \AA}$）与 `9XEA` 溶液 NMR 跨膜同源二聚体（$20\times 15$ 构象态）包膜约束；**阶段 II（多范式异构生成）** 协同调度 5 类生成引擎（`PXDesign-d` 骨架序列协同扩散、`RFdiffusion3 + 0-Cys SolubleMPNN`、`Mosaic-Boltz2` 与 `Mosaic-Protenix` 19 维禁 Cys 单纯形梯度幻觉 `Simplex-APGM`，以及 `BindCraft` AF2 多轨迹反传），累计生成 3,513 条唯一序列；**阶段 III（生成后三步定向精修）** 依次执行 PSSM 最大信息熵引导的化学风险基序自动擦除（将 `NG, NS, DG, DS, NxS/T` 降至 0）、冻结界面（距表位 $< 8\text{ \AA}$）的单轮外缘 `SolubleMPNN + ESMC-6B` 保守外壳重设计，以及防止单模型表面过拟合的四预言机木桶短板止损准则（$\Delta\text{min}_4 \ge 0$）；**阶段 IV（五预言机共识、显式溶剂 MD 与 MILP 组合）** 综合 `5-seed ESMFold2`、`3-seed Protenix`、`3-seed Boltz-2`、`3-seed Chai-1` 与 `True AF2-Initial-Guess` 五大独立结构预言机、双供应商湿实验队列校准的 $Q_1$ 峰谷过滤、`10 ns` OpenMM（`Amber14/TIP3P`）显式溶剂分子动力学，以及 `SciPy MILP` 20 席整数规划组合求解。**(B)** 从 3,513 条原始生成序列至最终 20 个锁定席位的逐级筛选与精修漏斗。**(C)** 三个代表性入围簇在分步精修前（斜线空心柱，亲本）与精修后（实心柱，入选子代）跨越四大结构预言机的定量跃升：`C1`（席位 #2；10 位点保守外壳 MPNN + `NG` 擦除将化学风险从 1 降至 0，Chai-1 $\text{ipTM}$ 从 $0.777$ 提升至 $0.809$，5-seed ESMFold2 $\text{ipSAE}$ 达 $0.898$）、`C2`（席位 #1；单点 `NG12` 外科手术式修复消除脱酰胺风险，并将 Protenix 方向最小值从 $0.699$ 跨过 $0.75$ 门槛推升至 $0.780$，Chai-1 $\text{ipTM}$ 从 $0.704$ 升至 $0.744$）与 `C44`（席位 #8；保守表面 MPNN 将亲本未过线的 Chai-1 $\text{ipTM}$ 从 $0.557$ 跨过 $0.60$ 门槛挽救至 $0.722$）。

---

### 图 2 | 保守外壳微创精修与多轮外缘贪心饱和进化的跨模型轨迹分化

![图 2：保守外壳精修对比多轮外缘饱和进化](docs/figures/main_fig1_evolution_ingenuity.png)

**图 2.** 保守外壳微创精修（**Strategy 1**）与单模型驱动多轮外缘饱和进化（**Strategy 2**）的逐步轨迹对比。**(A)** ESMFold2 $\text{ipSAE}$ 对正交 Chai-1 $\text{ipTM}$ 二维相空间中的进化向量：空心圆代表精修前亲本（Parent），虚线箭头指向单步精修后的入选子代（`C1`, `C2`, `C10`, `C16`, `C24`），全部在消除化学负债（`1 -> 0`）的同时稳居 Chai-1 $\text{ipTM} = 0.60$ 共识门槛上方。**(B)** Strategy 2（`C6` R1–R5 与表面进化家族 `C88` Parent–R13）的逐轮退化曲线：仅凭单一模型 ESMFold2 贪心迭代外缘残基虽能维持 ESMFold2 $\text{ipSAE}$ 平台（$0.855$–$0.894$），但正交 Chai-1 $\text{ipTM}$ 从 R2 起断崖式跌破 $0.60$ 门槛（`C6` R2 跌至 $0.441$；`C88` R11 跌至 $0.428$）。**(C)** 统一靶点对齐视角下的三维复合物结构与被编辑位点 C$\alpha$ 球体（金色）空间分布：`C1`（仅改 10/96 个远端外壳位点，距表位最近重原子距离 $\ge 8.1\text{ \AA}$）、`C2`（单点 `NG12` 修复）及 `C88` R11（14/68 个多轮贪心位点侵入至距表位 $6.5\text{ \AA}$ 处并破坏跨模型共识）。

---

### 图 3 | 预测 `C1`–IL-7Rα 复合物的原子级界面架构与氢键/疏水锚定网络

![图 3：预测 C1–IL-7Rα 复合物与原子级结合口袋](docs/figures/main_fig2_hero_atomic_binding.png)

**图 3.** 预测头号种子 `C1`–IL-7Rα 复合物（`boltz2_core_L96_b011_r0__mpnn_surf_6`）的三维原子界面解析。**(A)** 在回补野生型受体模板（`3DI3_B_WT_I66`）上的全局复合物拓扑：叠合 `Asn29` 与 `Asn131` 晶体 N-乙酰葡糖胺（NAG）糖链证实结合蛋白最近重原子净空达 $11.1\text{ \AA}$（实测 $11.09\text{ \AA}$），且距 `Ile66` 多态性回补位点达 $27.6\text{ \AA}$（$27.63\text{ \AA}$）。**(B)** 极性盐桥与氢键锚定口袋（受体 `Asp102 OD2 – Lys93 NZ` $2.21\text{ \AA}$；`Thr104 OG1 – Lys93 NZ` $3.44\text{ \AA}$；`Gly55 O – Gln65 NE2` $3.43\text{ \AA}$）。**(C)** 紧密包埋受体热点三联体 `Val58`、`Leu80` 与 `Tyr139` 的疏水肘部核心（Hydrophobic Elbow），侧翼由主链-侧链短距氢键（`Leu81 N – Asn16 OD1` $2.71\text{ \AA}$ 与 `Phe79 O – Asn16 ND2` $3.06\text{ \AA}$）锁定。在 `10 ns` 显式溶剂 OpenMM 分子动力学模拟（`amber14/tip3p`，310 K，0.15 M NaCl）中，`C1` 保持自身主链 $\text{C}\alpha\text{ RMSD} = 0.99\text{ \AA}$、$90.9\%$ 表位接触保持率，以及帧均 $9.1$ 条跨链氢键与 $3.6$ 对跨链盐桥。

---

### 图 4 | 基于双供应商湿实验共识队列校准的峰谷（Peak–Valley）多预言机筛选

![图 4：双供应商湿实验队列上的峰谷共识筛选](docs/figures/main_fig3_peak_valley_map.png)

**图 4.** 在 IL-7Rα 湿实验盲测基准队列（$n = 74$ 双供应商共识子集：$35$ 条实测结合，$39$ 条实测不结合）上对多预言机十方向 $\text{ipSAE}$ 聚合统计量的留一法校准。**(A)** 十方向均值（$\text{mean}_{10}$）对十方向木桶短板（$\text{min}_{10}$）的二维峰谷分布：位于最低五分位边界（$Q_1$）的垂直阈值线在左侧剔除 $15/15$ 实验非结合物（左侧真阳性 $0/15$），同时在右侧 $100\%$（$35/35$）保留全部实测真阳性结合蛋白。**(B)** 按 $\text{mean}_{10}$ 五分位划分的湿实验命中率（依次为 $0/15, 8/15, 8/15, 9/15, 10/14$，误差棒为 Wilson $95\%$ 置信区间）。**(C)** 各子队列留一交叉验证 AUROC（共识子集 $\text{AUROC} = 0.737$，$95\%$ CI: $0.620$–$0.850$）。

---

## 补充图表 (Supplementary Figures)

### 补充图 S1 | 野生型 `3DI3_B_WT_I66` 靶点晶体结构选择依据

![补充图 S1：靶点晶体选择依据](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png)

**补充图 S1.** 游离态（`3UP1`）、IL-7 复合物（`3DI2`, `3DI3`）、TSLP 三元复合物（`5C0U`）、抗体复合物（`6P50`, `6P67`）及拮抗小蛋白复合物（`7OPB`）的实验分辨率、表位 B-factor 及 C$\alpha$ 构象偏移对比。将 `3DI3` 链 B 晶体工程突变 `Thr46` 回补为野生型 `Ile66` 可同时保留天然配体诱导的 D1–D2 铰链夹角与完整解析的 `Val58 / Leu80 / Tyr139` 坐标。

---

### 补充图 S2 | 53 簇验证池的四模型共识景观与 True AF2-Initial-Guess 五门复核

![补充图 S2：四模型景观与 True AF2-IG](docs/figures/supplementary/supp_fig2_four_model_landscape.png)

**补充图 S2.** 53 个代表性候选簇的正交结构验证。**(A)** 5-seed ESMFold2 $\text{ipSAE}$ 均值对 3-seed Protenix 与 3-seed Boltz-2 方向最小值下界（$\min(\text{Protenix}, \text{Boltz-2})$），颜色映射 3-seed Chai-1 $\text{ipTM}$。**(B)** 六大生成路线与序列长度分布（`55–97 aa`，$0\text{ Cys}$）。**(C)** True AlphaFold2-Initial-Guess（AF2-IG）复核：$50/53$（$94.3\%$）簇代表同时通过全部五项结构硬门（$\text{ipAE} < 7.0\text{ \AA}$、结合蛋白 $\text{pLDDT} > 0.90$、单体 $\text{C}\alpha\text{ RMSD} < 1.5\text{ \AA}$ 及受体对齐后复合物 $\text{C}\alpha\text{ RMSD} < 2.5\text{ \AA}$），头号种子 `C1` 达 $\text{ipAE} = 4.84\text{ \AA}$ 与 $\text{pLDDT} = 0.950$。

---

### 补充图 S3 | 九种实验晶体构象下的受体骨架塑性分解

![补充图 S3：多晶体受体构象塑性](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

**补充图 S3.** 7 个 PDB 条目（9 条实验受体链）相对于 `3DI3_B_WT_I66` 的逐残基 C$\alpha$ 偏移曲线（左）以及全局核心（193 C$\alpha$）对 16 残基正构表位 C$\alpha$ RMSD 散点分布（右）。

---

### 补充图 S4 | 文献湿实验阳性对照同口径重放与逐级筛选漏斗

![补充图 S4：文献阳性对照重放与筛选漏斗](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png)

**补充图 S4.** **(A)** 在完全相同的 5-seed ESMFold2 评测口径下，最终入选的 20 席组合与 $N = 38$ 条已发表湿实验验证结合蛋白（`RFdiffusion` 最高 $0.8299$、`PXDesign` 最高 $0.8434$、`AlphaProteo` 最高 $0.8884$）的同尺对比（`C1` 5-seed 均值达 $0.8984$）。**(B)** 从主榜 528 条四模型完备候选至最终 20 席的筛选计数。

---

### 补充图 S5 | 全长 `9XEA` 跨膜同源二聚体膜平面放置与 `C42` 原子界面

![补充图 S5：9XEA 跨膜同源二聚体放置与 C42 界面](docs/figures/supplementary/supp_fig5_9xea_and_c42.png)

**补充图 S5.** **(A)** 将预测的 `C1`–IL-7Rα 胞外复合物刚体拼接到 2026 年解析的溶液 NMR 跨膜同源二聚体 `9XEA`（残基 `236–266`，15 个构象模型）上：全部 $300$ 个构象放置（$20\times 15$）$100\%$ 位于外叶脂质膜平面（$z = 0$）胞外侧，最低重原子膜高介于 $+18.5\text{ \AA}$ 至 $+61.5\text{ \AA}$（`C1` 在 Model 1 上高出膜面 $+55.4\text{ \AA}$；野生型 `Val253` 对二聚化突变体 `V253G` 共折叠扰动 $|\Delta\text{ipTM}| \le 0.001$）。**(B)** 席位 #6（`C42`, `il7ra_wide_L92_rank_1`）的原子级极性与疏水相互作用网络（`10 ns` 显式溶剂 MD 内部折叠 $\text{C}\alpha\text{ RMSD} = 0.76\text{ \AA}$，帧均 $9.2$ 条跨链氢键与 $3.9$ 对盐桥）。

---

## 核心数学模型 (Core Mathematical Formulation)

在折叠主干直接幻觉与纳米抗体/小蛋白可变区精修（`scripts/` 与 `other_tracks/shared_vhh/`）中，可设计位点 $\mathcal{I}_{\text{var}}$ 被严格约束在剔除半胱氨酸的 19 维概率单纯形流形上：

$$\Delta^{18} = \left\{ \mathbf{p} \in \mathbb{R}^{19}_{\ge 0} \;\middle|\; \sum_{k=1}^{19} p_k = 1 \right\}$$

通过加速近端梯度法（`batched_simplex_APGM`）执行两阶段软/硬温度退火（$N_{\text{soft}} = 100$，$N_{\text{sharp}} = 20$），联合最小化折叠几何与进化似然复合目标函数：

$$\mathcal{L}(\mathbf{P}_{19}) = 0.5\,\mathcal{L}_{\text{within}} + 0.8\,\mathcal{L}_{\text{contact}}(\mathcal{I}_{\text{var}}, \mathcal{I}_{\text{epitope}}) + 0.2\,\mathcal{L}_{R_g} + 0.05\,\mathcal{L}_{\text{inter-PAE}} + 0.04\,\mathcal{L}_{\text{ipTM}} + \lambda_{\text{PLL}}\,\mathcal{L}_{\text{ESMC-6B}}$$

最终 20 席组合从合规候选池 $\mathcal{P}$ 中通过 0-1 混合整数线性规划（`scipy.optimize.milp`）求得全局最优解：

$$\max_{\mathbf{x} \in \{0,1\}^{|\mathcal{P}|},\; \mathbf{y} \in \{0,1\}^{|\mathcal{F}|}} \sum_{i \in \mathcal{P}} \left( W_{\text{seat}} + S_{\text{consensus}}(i) \right) x_i \quad \text{s.t.} \quad \sum_{i \in \mathcal{P}} x_i \le 20, \quad x_i + x_j \le 1 \;\;\forall (i,j) \in \mathcal{E}_{\text{sim}}, \quad \sum_{k \in \mathcal{F}} y_k \ge M_{\min}$$

---

## 仓库模块导航 (Repository Index)

- **IL-7Rα 主课题深度文档与图集：** [`docs/01_LITERATURE_METHODOLOGY.md`](docs/01_LITERATURE_METHODOLOGY.md) · [`docs/02_RESULTS_AND_SCORING.md`](docs/02_RESULTS_AND_SCORING.md) · [`docs/03_BIOLOGICAL_INTERPRETATION.md`](docs/03_BIOLOGICAL_INTERPRETATION.md) · [`docs/04_VISUALIZATION_GALLERY.md`](docs/04_VISUALIZATION_GALLERY.md) · [`docs/05_PEAK_VALLEY_RETHINK.md`](docs/05_PEAK_VALLEY_RETHINK.md)
- **IL-7Rα 算法脚本与 10 ns MD 轨迹统计：** [`scripts/`](scripts/) · [`runs/portfolio_nov30/`](runs/portfolio_nov30/)
- **其余 6 大靶点工程分仓（`EGFR`, `TNF-α`, `GLP-1R`, `TfR1`, `TL1A`, `TNFR1`）：** [`other_tracks/`](other_tracks/) · [`docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md`](docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md)
