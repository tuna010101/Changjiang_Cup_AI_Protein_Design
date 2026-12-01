# 靶向人源 IL-7Rα 的多模型正交共识小结合蛋白从头设计

**简体中文 | [English](README_en.md)**

本仓库归档靶向人源白细胞介素-7 受体 α 胞外结构域（**IL-7Rα**，UniProt `P16871-1`，残基 `Glu21–Asp239`）的无半胱氨酸小结合蛋白（Minibinder）从头设计、生成后分步表面精修、五模型正交结构验证与显式溶剂分子动力学数据。其余六个受体与细胞因子靶点（`EGFR`、`TNF-α`、`GLP-1R`、`TfR1`、`TL1A` 与 `TNFR1`）的设计与评测归档于 [`other_tracks/`](other_tracks/)。

---

## 主图 (Main Figures)

### 图 1 | 多范式从头生成、分步表面精修与显式溶剂动力学验证全流程

![图 1：多范式设计、分步精修与 10 ns 显式溶剂动力学稳定性](docs/figures/main_fig0_pipeline_architecture.png)

**图 1.** 端到端计算设计、生成后分步精修与正交验证体系。**(A)** 四阶段分子设计流程：**1 · 靶点构象锁定**——基于 9 组实验晶体构象比较，将 `3DI3` 链 B 工程突变 `Thr46` 回补为野生型 `Ile66`，锁定 16 个 IL-7 正构表位残基与热点三联体（`Val58 / Leu80 / Tyr139`），并施加 4 处 N-糖基化盾净空约束（≥ 8.0 Å）；**2 · 多源异构生成**——协同运行 `PXDesign-d`、`RFdiffusion3 + SolubleMPNN`、`BindCraft` 以及 `Mosaic Boltz-2 / Protenix`（19 维无半胱氨酸概率单纯形近端梯度直优 `Simplex-APGM`），累计产出 3,513 条零半胱氨酸唯一序列；**3 · 分步表面精修**——冻结距表位 < 8.0 Å 的界面核心，依次执行 PSSM 最大信息熵引导的化学风险擦除（`NG/NS/DG/NxST → 0`）、单轮外缘 `SolubleMPNN` 保守外壳重设计（如 `C2` 单点修复与 `C1` 10 位点外壳精修），并以四模型方向下界止损规则剔除单模型贪心漂移（如 `C88` 外缘过拟合）；**4 · 五预言机共识与整数规划组合**——综合 `5-seed ESMFold2`、`3-seed Protenix`、`3-seed Boltz-2`、`3-seed Chai-1` 与 `True AF2-Initial-Guess`，结合湿实验校准的 Q1 峰谷过滤、`9XEA` 溶液 NMR 跨膜同源二聚体核查、20 × 10 ns OpenMM 显式溶剂动力学及 `SciPy MILP` 混合整数线性规划锁定最终 20 席（队内两两序列一致度 < 50%，对已知库一致度 ≤ 70%）。**(B)** 六个代表性精修谱系（`C1`、`C2`、`C47`、`C16`、`C44`、`C10`）从精修前亲本（空心圆）到精修后入选子代（实心圆/星标）在正交方向下界 `min(Protenix, Boltz-2) ipSAE`（左，门槛 0.75）与 `Chai-1 ipTM`（右，门槛 0.60）上的定量跃升：单点外科手术修复使 `C2` 消除脱酰胺位点 `NG12` 并将正交下界从 0.699 跨过 0.75 门槛提升至 0.780（+0.08），保守表面重设计使 `C44` 的 `Chai-1 ipTM` 从 0.557 跨过 0.60 门槛挽救至 0.722（+0.17），`C1` 同步消除 `NG` 并将 `Chai-1 ipTM` 从 0.777 推升至 0.809（+0.03）。**(C)** 代表性入选前排分子在 310 K、0.15 M NaCl 显式水盒（`Amber14/TIP3P`）中的 10 ns 无约束 NPT 分子动力学主链折叠 Cα RMSD 轨迹（最终 20 席全部 20/20 通过 10 ns 稳定性复核；`C42` 均值 0.76 Å、表位接触保持率 87%，`C1` 均值 0.99 Å、表位保持率 91%，`C2` 均值 1.22 Å、表位保持率 90%）。

---

### 图 2 | 保守外壳微创精修对比单模型多轮外缘饱和进化的跨模型分化

![图 2：保守外壳精修对比多轮外缘饱和进化](docs/figures/main_fig1_evolution_ingenuity.png)

**图 2.** 保守外壳微创精修（**Strategy 1**）与仅依赖单一模型的多轮外缘贪心进化（**Strategy 2**）对比。**(A)** `ESMFold2 ipSAE` 对正交 `Chai-1 ipTM` 平面上的进化路径：空心圆为精修前亲本，虚线箭头指向单步精修后的入选子代（`C1`、`C2`、`C10`、`C16`、`C24`），全部消除化学风险并稳居 `Chai-1 ipTM = 0.60` 共识门槛上方。**(B)** Strategy 2（`C6` R1–R5 与表面进化家族 `C88` Parent–R13）的逐轮分数背离：仅按 `ESMFold2` 迭代改写外缘残基虽能维持 `ESMFold2 ipSAE` 高位（0.855–0.894），但正交 `Chai-1 ipTM` 断崖式跌穿 0.60 门槛（`C6` R2 跌至 0.441；`C88` R11 跌至 0.428）。**(C)** 统一受体对齐视角下的复合物结构与被编辑位点 Cα 球体（金色）空间分布：`C1`（改写 10/96 个远端外壳位点，距表位最近重原子距离 8.1 Å）、`C2`（单点 `NG12` 修复）以及 `C88` R11（14/68 个多轮贪心突变侵入至距表位 6.5 Å 处）。

---

### 图 3 | 预测 `C1`–IL-7Rα 复合物的原子级界面架构

![图 3：预测 C1–IL-7Rα 复合物与原子级结合口袋](docs/figures/main_fig2_hero_atomic_binding.png)

**图 3.** 头号种子 `C1`–IL-7Rα 预测复合物（`boltz2_core_L96_b011_r0__mpnn_surf_6`）界面解析。**(A)** 在野生型回补受体模板（`3DI3_B_WT_I66`）上的全局复合物拓扑：叠合 `Asn29` 与 `Asn131` 晶体 N-乙酰葡糖胺（NAG）糖链显示结合蛋白最近重原子净空为 11.1 Å（实测 11.09 Å），距 `Ile66` 回补位点 27.6 Å（27.63 Å）。**(B)** 极性盐桥与氢键锚定网络（受体 `Asp102 OD2 – Lys93 NZ` 2.21 Å、`Thr104 OG1 – Lys93 NZ` 3.44 Å、`Gly55 O – Gln65 NE2` 3.43 Å）。**(C)** 包埋受体热点三联体 `Val58`、`Leu80`、`Tyr139` 的疏水肘部核心，侧翼由短距主链-侧链氢键（`Leu81 N – Asn16 OD1` 2.71 Å 与 `Phe79 O – Asn16 ND2` 3.06 Å）加固。10 ns 显式溶剂动力学中，`C1` 保持帧均 9.1 条跨链氢键与 3.6 对跨链盐桥。

---

### 图 4 | 基于双供应商湿实验共识队列校准的峰谷（Peak–Valley）筛选

![图 4：双供应商湿实验队列上的峰谷共识筛选](docs/figures/main_fig3_peak_valley_map.png)

**图 4.** 在 IL-7Rα 双供应商湿实验共识基准队列（n = 74：双方均结合 35 条，均不结合 39 条）上对多模型十方向 `ipSAE` 统计量的经验校准。**(A)** 十方向均值（`mean10`）对十方向最小值（`min10`）二维分布：位于最低五分位（Q1）边界的垂直虚线在左侧剔除 15/15 实测非结合物（左侧真阳性 0/15），同时在右侧 100%（35/35）保留全部实测真阳性结合蛋白。**(B)** `mean10` 五个分位区间的实测命中率（依次为 0/15、8/15、8/15、9/15、10/14，误差线为 Wilson 95% 置信区间）。**(C)** 各子队列留一法交叉验证区分度（双供应商共识子集 `AUROC = 0.737`，95% 置信区间 0.620–0.850）。

---

## 补充图 (Supplementary Figures)

### 补充图 S1 | 野生型 `3DI3_B_WT_I66` 靶点晶体结构选择依据

![补充图 S1：靶点晶体选择依据](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png)

**补充图 S1.** 游离态（`3UP1`）、IL-7 复合物（`3DI2`、`3DI3`）、TSLP 三元复合物（`5J11`）、抗体复合物（`6P50`、`6P67`）及拮抗小蛋白复合物（`7OPB`）的分辨率、表位 B-factor 及 Cα 构象偏移对比。回补 `3DI3` 链 B 工程突变 `Thr46 → Ile66` 同时保留了天然配体结合态 D1–D2 铰链夹角与完整解析的 `Val58 / Leu80 / Tyr139` 坐标。

---

### 补充图 S2 | 53 簇验证池的四模型共识景观与 True AF2-Initial-Guess 五门复核

![补充图 S2：四模型景观与 True AF2-IG](docs/figures/supplementary/supp_fig2_four_model_landscape.png)

**补充图 S2.** 53 个代表性候选簇的正交验证分布。**(A)** 5-seed `ESMFold2 ipSAE` 均值对 `min(Protenix, Boltz-2)` 方向下界，颜色表示 `Chai-1 ipTM`。**(B)** 六条生成路线与序列长度段分布（55–97 aa，0 Cys）。**(C)** True AlphaFold2-Initial-Guess（AF2-IG）复核：50/53（94.3%）簇代表同时通过全部五项结构门槛（`ipAE < 7.0 Å`、结合蛋白 `pLDDT > 0.90`、单体 `Cα RMSD < 1.5 Å` 及受体对齐后结合蛋白 `Cα RMSD < 2.5 Å`），头号种子 `C1` 取得 `ipAE = 4.84 Å` 与 `pLDDT = 0.950`。

---

### 补充图 S3 | 九种实验晶体构象下的受体骨架塑性分解

![补充图 S3：多晶体受体构象塑性](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

**补充图 S3.** 7 个 PDB 条目（9 条实验受体链）相对 `3DI3_B_WT_I66` 的逐残基 Cα 偏移曲线（A）以及全局 D1–D2 核心（193 Cα）对 16 残基正构表位 Cα RMSD 散点图（B）。

---

### 补充图 S4 | 文献湿实验阳性对照同口径重放与逐级筛选漏斗

![补充图 S4：文献阳性对照重放与筛选漏斗](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png)

**补充图 S4.** **(A)** 在同一 5-seed `ESMFold2` 评测口径下，入选 20 席组合与 38 条已发表湿实验阳性对照结合蛋白（`RFdiffusion` 最高 0.8299、`PXDesign` 最高 0.8434、`AlphaProteo` 最高 0.8884）的同尺对比（`C1` 5-seed 均值达 0.8984）。**(B)** 从主榜 528 条四模型齐备候选至最终 20 席的筛选计数。

---

### 补充图 S5 | 全长 `9XEA` 跨膜同源二聚体膜平面放置与 `C42` 原子界面

![补充图 S5：9XEA 跨膜同源二聚体放置与 C42 界面](docs/figures/supplementary/supp_fig5_9xea_and_c42.png)

**补充图 S5.** **(A)** 将预测的 `C1`–IL-7Rα 胞外复合物刚体拼接到溶液 NMR 跨膜同源二聚体 `9XEA`（残基 `236–266`，15 个构象模型）上：全部 300 个放置（20 条设计 × 15 个 NMR 模型）100% 位于外叶脂质膜参考平面（`z = 0`）胞外侧，最低重原子膜高介于 +18.5 Å 至 +61.5 Å（`C1` 在 Model 1 上高出膜面 +55.4 Å；野生型 `Val253` 对二聚化突变体 `V253G` 共折叠 `ΔipTM = 0.000`）。**(B)** 席位 #6（`C42`，`il7ra_wide_L92_rank_1`）的原子级相互作用网络（10 ns 显式溶剂动力学内部折叠 `Cα RMSD = 0.76 Å`，帧均 9.2 条跨链氢键与 3.9 对盐桥）。

---

## 核心数学公式 (Core Mathematical Formulation)

在折叠主干直接幻觉与纳米抗体/小蛋白可变区精修（[`scripts/`](scripts/) 与 [`other_tracks/shared_vhh/`](other_tracks/shared_vhh/)）中，可设计位点被约束在剔除半胱氨酸的 19 维概率单纯形流形上：

```math
\Delta^{18} = \left\{ \mathbf{p} \in \mathbb{R}^{19}_{\ge 0} \;\middle|\; \sum_{k=1}^{19} p_k = 1 \right\}
```

通过加速近端梯度法（`batched_simplex_APGM`）执行两阶段软/硬温度退火（软探索 100 步，硬坍缩 20 步），联合最小化折叠几何与语言模型似然目标函数：

```math
\mathcal{L}(\mathbf{P}_{19}) = 0.5\,\mathcal{L}_{\mathrm{within}} + 0.8\,\mathcal{L}_{\mathrm{contact}}(\mathcal{I}_{\mathrm{var}}, \mathcal{I}_{\mathrm{epitope}}) + 0.2\,\mathcal{L}_{R_g} + 0.05\,\mathcal{L}_{\mathrm{inter\text{-}PAE}} + 0.04\,\mathcal{L}_{\mathrm{ipTM}} + \lambda_{\mathrm{PLL}}\,\mathcal{L}_{\mathrm{ESMC\text{-}6B}}
```

最终 20 席组合从合规候选池中通过 0-1 混合整数线性规划（`scipy.optimize.milp`）求得全局最优解：

```math
\max_{\mathbf{x} \in \{0,1\}^{|\mathcal{P}|},\; \mathbf{y} \in \{0,1\}^{|\mathcal{F}|}} \sum_{i \in \mathcal{P}} \left( W_{\mathrm{seat}} + S_{\mathrm{consensus}}(i) \right) x_i \quad \text{s.t.} \quad \sum_{i \in \mathcal{P}} x_i \le 20, \quad x_i + x_j \le 1 \;\;\forall (i,j) \in \mathcal{E}_{\mathrm{sim}}, \quad \sum_{k \in \mathcal{F}} y_k \ge M_{\min}
```

---

## 仓库导览 (Repository Index)

- **IL-7Rα 主课题专题分析与画廊：** [`docs/01_LITERATURE_METHODOLOGY.md`](docs/01_LITERATURE_METHODOLOGY.md) · [`docs/02_RESULTS_AND_SCORING.md`](docs/02_RESULTS_AND_SCORING.md) · [`docs/03_BIOLOGICAL_INTERPRETATION.md`](docs/03_BIOLOGICAL_INTERPRETATION.md) · [`docs/04_VISUALIZATION_GALLERY.md`](docs/04_VISUALIZATION_GALLERY.md) · [`docs/05_PEAK_VALLEY_RETHINK.md`](docs/05_PEAK_VALLEY_RETHINK.md)
- **IL-7Rα 设计流水线与 20 席验证数据：** [`scripts/`](scripts/) · [`runs/portfolio_nov30/`](runs/portfolio_nov30/)
- **其余六大靶点分仓（`EGFR`、`TNF-α`、`GLP-1R`、`TfR1`、`TL1A`、`TNFR1`）：** [`other_tracks/`](other_tracks/) · [`docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md`](docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md)
