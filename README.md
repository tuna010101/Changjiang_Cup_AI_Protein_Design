# 靶向 IL-7Rα 的无二硫键微蛋白从头设计

**简体中文 | [English](README_en.md)**

人源白细胞介素-7 受体 α（**IL-7Rα**，UniProt `P16871`）介导淋巴细胞发育与外周免疫稳态，是急性淋巴细胞白血病及自身免疫疾病的重要治疗靶点。针对其天然细胞因子结合位点从头设计微蛋白结合分子，面临三项核心挑战：其一，正构表位位于两个纤连蛋白 III 型结构域（`D1–D2`）交界肘部，外周紧邻四处天冬酰胺糖基化位点，极易引发空间位阻；其二，依赖单一深度学习结构预测模型多轮迭代筛选，易诱发模型特异性的假阳性高分；其三，从头生成的表面序列常引入天冬酰胺脱酰胺（`NG`/`NS`）或异常糖基化（`NxS/T`）等化学不稳定基序。

本研究融合多范式骨架生成与无半胱氨酸（`0-Cys`）概率单纯形连续松弛梯度优化，提出 **界面核心锁定下的保守表面重设计** 策略：固定距受体表位 `< 8.0 Å` 的界面核心残基，仅对远端溶剂暴露壳层执行定向序列精修；进而联合五种独立结构预测模型交叉筛选、公开湿实验结合数据集阈值校准及全原子显式溶剂分子动力学（`MD`）模拟，从 3,513 个无二硫键初始设计中优选出 20 个低同源性且构象稳定的代表分子（组内两两序列一致性 `< 50%`，与已发表结合蛋白序列一致性 `≤ 70%`）。面向“**长江杯**”（Changjiang Cup）AI 蛋白质设计大赛的全部七大赛道靶点，本仓库以 **IL-7Rα** 作为核心方法学主赛道展开论述，并将同一计算设计与多模型筛选管线同步拓展应用于大赛其余六个赛道靶点——`EGFR`、`TNF-α`、`GLP-1R`、`TfR1`、`TL1A` 与 `TNFR1` 的单域抗体（`VHH`）与微蛋白设计（归档于 [`other_tracks/`](other_tracks/)）。

---

## 主图

### 图 1 | 微蛋白从头生成、保守表面重设计与分子动力学验证流程

![图 1：多范式从头设计、保守表面重设计与显式溶剂分子动力学验证](docs/figures/main_fig0_pipeline_architecture.png)

**图 1 | 靶向 `IL-7Rα` 的三阶段计算设计流程与多尺度验证。** **(A)** 受体中心化的三阶段核心流程：（1）基于野生型回补受体结构（PDB `3DI3`），在避让外周糖链（`≥ 8 Å` 净空）约束下生成 3,513 个多样化无二硫键（`0-Cys`）微蛋白骨架并初筛出 84 个四模型共识候选；（2）锁定距表位 `< 8.0 Å` 的深蓝界面核心，仅对远端溶剂壳层（金色球体位点）进行保守表面重设计以清除化学易损基序；（3）结合五模型交叉验证与显式溶剂 MD，通过整数规划选出 20 个非冗余代表分子（展示 `Lead C1`、`C42`、`C2`、`C26` 结合复合物）。 **(B)** 代表性谱系在保守表面重设计前（空心圆）与后（实心圆；星标为先导分子 `Lead C1`）的正交模型界面得分提升。 **(C)** 20 个入选分子在 10 ns 显式溶剂 MD 中的结合蛋白主链折叠 `Cα RMSD` 四分位带（`IQR`，虚线为中位数）及 `Lead C1`（均值 `0.99 Å`）、`C42`（`0.76 Å`）轨迹。

---

### 图 2 | 保守远端壳层重设计与单模型多轮迭代优化的跨模型泛化性对比

![图 2：保守壳层重设计对比单模型多轮迭代优化](docs/figures/main_fig1_evolution_ingenuity.png)

**图 2 | 保守表面重设计避免单模型多轮迭代优化引发的跨模型置信度退化。** **(A)** 两种序列精修策略在引导模型（`ESMFold2 ipSAE`）与独立验证模型（`Chai-1 ipTM`）平面上的轨迹对比：仅针对远端溶剂暴露位点的单步保守重设计（虚线箭头，`C1`、`C2`、`C10`、`C16`、`C24`）在消除化学易损基序后均稳居 `Chai-1 ipTM = 0.60` 阈值上方；而仅依赖 `ESMFold2` 引导的多轮迭代筛选（实线轨迹，`C6` 与 `C88`）则在独立模型上出现显著置信度退化。 **(B)** 单模型迭代过程中引导指标（实线）与独立指标（虚线）的逐轮背离：`C6` 与 `C88` 的 `ESMFold2 ipSAE` 维持在 0.85–0.89，但 `Chai-1 ipTM` 分别跌至 0.44 与 0.43。 **(C)** 统一受体叠合视角下结合蛋白表面突变位点（金色 `Cα` 球体）的空间分布：`C1` 的 10 个替换位点全部位于距表位 `≥ 8.1 Å` 的远端背面壳层，`C2` 仅替换单一表面脱酰胺位点，而 `C88`（第 11 轮）的 14 个累积突变已侵入距表位 `6.5 Å` 的界面边缘。

---

### 图 3 | 先导设计分子 `C1` 与人源 IL-7Rα 预测复合物的原子级作用机制

![图 3：先导分子 C1–IL-7Rα 预测复合物与原子级结合界面](docs/figures/main_fig2_hero_atomic_binding.png)

**图 3 | 先导分子 `C1`–IL-7Rα 预测复合物的三维架构与关键界面残基配位网络。** **(A)** `C1`（深蓝）结合于野生型回补受体胞外域（浅灰）`D1–D2` 铰链肘部的全局构象；叠合晶体解析糖链（紫色球棍，`Asn29` 与 `Asn131`）后最近重原子净空达 `11.1 Å`，野生型回补位点 `Ile66` 位于距界面 `27.6 Å` 的远端环区。 **(B)** 界面外缘极性盐桥与氢键钳制网络：`C1` 的 `Lys93`（青色棍棒）同时配位受体 `Asp102`（`2.2 Å`）与 `Thr104`（`3.4 Å`，琥珀色棍棒），并由 `Gln65`–`Gly55` 主链氢键（`3.4 Å`）协同固定。 **(C)** 疏水热点口袋与双齿氢键网络：`C1` 界面螺旋（`Ala8`、`Leu17`、`Val20`）紧密贴合受体疏水热点三联体 `Val58*`、`Leu80*` 与 `Tyr139*`（金色局部口袋表面），侧翼由 `Asn16` 对受体 `Leu81` 主链氮（`2.7 Å`）及 `Phe79` 主链氧（`3.1 Å`）的双齿氢键锚定。10 ns 显式溶剂 MD 中复合物帧均维持 9.1 条跨链氢键与 3.6 对跨链盐桥。

---

### 图 4 | 公开实验结合队列校准与入选微蛋白三维结构景观

![图 4：公开湿实验队列校准与微蛋白三维结构展示](docs/figures/main_fig3_peak_valley_map.png)

**图 4 | 多模型集成评分的实验校准及本研究候选分子的三维结构分布。** **(A)** 在人源 `IL-7Rα` 独立复测一致的公开实验数据集（`n = 74`：35 个实测结合蛋白，39 个非结合蛋白）上，十模型 `ipSAE` 集成均值与最差单模型下界的经验结合概率曲面及代表性谷区非结合姿态（`Q1`）与峰区高共识结合姿态（`Q5`）三维结构对比；以最低五分位（`Q1`）为前置过滤线可剔除左侧 15/15 个非结合物且零误删真阳性（35/35 保留）。 **(B)** 按集成得分五等分划分的实验结合率（`0/15` 至 `10/14`，误差线为 Wilson 95% 置信区间，虚线为 47% 队列均值）及典型高分三螺旋拓扑。 **(C)** 嵌套留一法交叉验证下各实验队列的 `AUROC` 区分度及 95% 置信区间。 **(D)** 本研究 51 个洁净结构簇与最终入选的 20 个代表分子在三模型共识空间（`ESMFold2`、`Protenix`、`Boltz-2`）中的高位富集分布，以及跨越不同链长与生成路线的代表性结合复合物三维结构（`Lead C1`、`C42`、`C26`、`C2`）。

---

## 补充图

### 图 S1 | 受体晶体构象比较与模板选择依据

![图 S1：人源 IL-7Rα 实验晶体结构比较](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png)

**图 S1 | 人源 `IL-7Rα` 不同功能态晶体结构的分辨率、热运动因子与表位构象比较。** 对比游离态（`3UP1`）、天然配体 `IL-7` 结合态（`3DI2`、`3DI3`）、`TSLP` 三元复合物（`5J11`）、单克隆抗体复合物（`6P50`、`6P67`）及拮抗微蛋白复合物（`7OPB`）。选用 `3DI3` 链 B 并回补野生型 `Ile66`，完整保留天然结合态 `D1–D2` 夹角、晶体糖链坐标与 `Val58`/`Leu80`/`Tyr139` 热点侧链密度。

---

### 图 S2 | 候选簇代表的多模型一致性分布、生成路线折叠与 AlphaFold2 自洽性

![图 S2：多模型一致性景观与 AlphaFold2 自洽性验证](docs/figures/supplementary/supp_fig2_four_model_landscape.png)

**图 S2 | 53 个非冗余结构簇的多模型交叉验证、代表性三维折叠与模板引导 `AlphaFold2` 评估。** **(A)** 候选簇代表在 5 随机种子 `ESMFold2 ipSAE` 均值与 `min(Protenix, Boltz-2) ipSAE` 下界上的分布（颜色编码 `Chai-1 ipTM`，内嵌先导分子 `Lead C1` 结合姿态）。 **(B)** 候选分子的生成方法来源、链长分布（55–97 aa，`0-Cys`）及各主流路线代表性三维折叠（`PXDesign`、`Boltz-2`、`BindCraft`）。 **(C)** 靶点模板引导的 `AF2-initial-guess` 独立复核：50/53（94.3%）个结构簇代表同时满足五项自洽标准（`ipAE < 7.0 Å`、`pLDDT > 0.90`、单体折叠 `RMSD < 1.5 Å`、复合物界面 `RMSD < 2.5 Å`），其中 `Lead C1` 达 `ipAE = 4.84 Å`、`pLDDT = 0.950`。

---

### 图 S3 | 九种实验受体构象的主链柔性分解与 `Tyr139` 环区三维叠合

![图 S3：多晶体构象下的受体骨架塑性分析](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

**图 S3 | 跨 7 个 PDB 条目（9 条实验受体链）的主链构象塑性与三维铰链叠合。** **(A)** 相对配体结合态参考结构逐残基计算的 `Cα` 偏移曲线，显示高柔性主要局限于远端环区。 **(B)** 配体结合态（`3DI3`）、游离态（`3UP1` 链 B）与微蛋白结合态（`7OPB` 链 A）的三维结构叠合特写，直观展示 `3UP1` 链 B 因晶格堆积引起的 `Tyr139` 环区 `4.55 Å` 摆动及 `Val58`/`Leu80` 位点刚性。 **(C)** 全局 `D1–D2` 核心区（193 `Cα`）与 16 残基正构表位区的 `Cα RMSD` 对比。

---

### 图 S4 | 已发表实验验证结合蛋白的同基准评分对比与逐级筛选规模

![图 S4：已发表阳性结合蛋白同口径基准与筛选漏斗](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png)

**图 S4 | 与文献报道 `IL-7Rα` 结合蛋白的统一基准比较、三维结构对照及逐级筛选漏斗。** **(A)** 在统一 `ESMFold2` 评估流程下，本研究入选的 20 个候选分子与 38 个已发表湿实验结合蛋白（涵盖 `AlphaProteo`、`PXDesign`、`Cao 2022` 与 `RFdiffusion`，上方展示各来源代表性三维折叠结构）的界面得分分布对比（文献最高分 `0.888`，`Lead C1` 五种子均值 `0.898`）。 **(B)** 从 528 个四模型评估候选库经化学稳定性、糖盾净空、跨模型共识、公开序列新颖性及 `AF2` 自洽性复核至最终 20 个多样化代表分子（内嵌 `Lead C1`、`C42`、`C2` 复合物结构）的逐级保留规模。

---

### 图 S5 | 全长受体跨膜同源二聚体膜面相容性与候选分子 `C42` 界面结构

![图 S5：全长跨膜同源二聚体膜面放置与 C42 结合界面](docs/figures/supplementary/supp_fig5_9xea_and_c42.png)

**图 S5 | 细胞膜表面空间相容性建模与候选分子 `C42` 的原子级界面网络。** **(A)** 将预测的 `C1`–IL-7Rα 胞外复合物刚体叠合至溶液核磁共振（NMR）跨膜同源二聚体（PDB `9XEA`，15 个系综构象）：全部 300 组构建构象（20 个候选分子 × 15 个 NMR 构象）均位于脂质外叶平面（`z = 0`）胞外侧上方 `+18.5 Å` 至 `+61.5 Å`（代表构象上 `C1` 高出膜面 `+55.4 Å`），零膜面冲突。 **(B)** 扩散生成路线代表分子 `C42` 对受体热点三联体（`Val58*`、`Leu80*`、`Tyr139*`）及侧翼极性残基的直指配位网络（10 ns MD 中维持 `0.76 Å` 折叠 RMSD、帧均 9.2 条氢键与 3.9 对盐桥）。

---

## 设计方法与数学模型

为直观呈现下方两套核心数学公式的物理含义与几何作用机制，下图给出了从“无半胱氨酸序列空间梯度设计”到“整数规划多样化组合优选”的原理拆解示意：

![设计方法与数学模型原理示意](docs/figures/method_fig_math_framework.png)

**原理图解 | 数学模型的物理映射关系。** **(A) 对应公式（1）的连续松弛梯度设计与双区掩码：** 左侧矩阵表示长度为 $L$ 的序列在剔除半胱氨酸（`Cys ≡ 0`，红色斜线屏蔽列）后的 19 维氨基酸概率分布 $Z \in (\Delta^{18})^L$，经温度退火（$\tau \downarrow 0$）收敛为离散无二硫键序列；中部三项梯度分别驱动“咬紧 `D1–D2` 热点三联体”（$-w_{\mathrm{ipSAE}}\cdot\mathrm{ipSAE}$）、“维持刚性折叠与低对齐误差”（$+\mathrm{iPAE}+\mathcal{L}_{\mathrm{self}}$）以及“避开外周糖链（`≥ 8 Å`）与空间碰撞”（$+\mathcal{L}_{\mathrm{clash}}$）；右侧三维复合物展示保守重设计阶段的空间双区掩码——距受体 `< 8.0 Å` 的深蓝界面核心完全冻结，仅开放 `≥ 8.0 Å` 的远端溶剂壳层（金色球体）清除化学易损位点。 **(B) 对应公式（2）的 0–1 整数线性规划组合优选：** 在通过全部过滤的 53 个候选分子构成的序列相似冲突图 $G=(\mathcal{P}, \mathcal{E}_{\mathrm{sim}})$ 中，连线代表两两序列一致性较高的同源互斥对（约束 $x_i + x_j \le 1$ 保证每条互斥边最多入选 1 个分子，杜绝同质化克隆），规划求解器在最大化五模型与 MD 综合效用 $\sum u_i x_i$ 的同时满足跨生成家族覆盖约束 $\sum y_k \ge M_{\min}$，全局选出 20 个实心节点（$x_i=1$，右侧展示 `Lead C1`、`C42`、`C26` 等异源三维拓扑）。

### 1. 无半胱氨酸概率单纯形上的连续松弛序列优化

在基于折叠网络梯度的从头序列生成与可变区重设计中，为从源头杜绝游离半胱氨酸引发的氧化错配或二聚化聚集，每个可设计位点的氨基酸概率向量 $\mathbf{p}$ 被严格限制在剔除半胱氨酸后的 19 维概率单纯形流形 $\Delta^{18}$ 上：

```math
\Delta^{18} = \left\{ \mathbf{p} \in \mathbb{R}^{19}_{\ge 0} \;\middle|\; \sum_{k=1}^{19} p_k = 1 \right\}
```

优化过程采用带两阶段温度退火（100 步软分布探索与 20 步尖锐投影坍缩）的加速近端梯度法，在单纯形流形上联合最小化涵盖单体紧致度、靶标热点接触势、界面对齐误差与蛋白质语言模型伪对数似然的复合损失函数：

```math
\mathcal{L}(\mathbf{P}_{19}) = 0.5\,\mathcal{L}_{\mathrm{within}} + 0.8\,\mathcal{L}_{\mathrm{contact}}(\mathcal{I}_{\mathrm{var}}, \mathcal{I}_{\mathrm{epitope}}) + 0.2\,\mathcal{L}_{R_g} + 0.05\,\mathcal{L}_{\mathrm{inter\text{-}PAE}} + 0.04\,\mathcal{L}_{\mathrm{ipTM}} + \lambda_{\mathrm{PLL}}\,\mathcal{L}_{\mathrm{ESMC\text{-}6B}}
```

其中单体内部接触项（`within`）与回旋半径项（`Rg`）约束结合蛋白折叠紧致度，界面接触势（`contact`）驱动可变位点集合与受体表位热点形成紧密疏水与极性互补，跨链预测对齐误差（`inter-PAE`）与界面模板建模项（`ipTM`）强化复合物结合几何置信度，语言模型项（`ESMC-6B`）提供天然序列分布正则化；解码前结合位置香农熵定向消除表面脱酰胺（`NG`/`NS`）、异构化（`DG`）与潜在糖基化序列子（`NxS/T`）。

### 2. 兼顾跨模型置信度与拓扑多样性的整数线性规划选择

为避免贪心排序导致入选分子集中于单一主链家族，本研究在通过全部生物物理与新颖性过滤的候选集合 $\mathcal{P}$ 上构建 0–1 混合整数线性规划模型，一步求解全局最优的 20 个多样化代表分子集合：

```math
\max_{\mathbf{x} \in \{0,1\}^{|\mathcal{P}|},\; \mathbf{y} \in \{0,1\}^{|\mathcal{F}|}} \sum_{i \in \mathcal{P}} \left( W_{\mathrm{cap}} + S_{\mathrm{consensus}}(i) \right) x_i \quad \text{s.t.} \quad \sum_{i \in \mathcal{P}} x_i \le 20, \quad x_i + x_j \le 1 \;\;\forall (i,j) \in \mathcal{E}_{\mathrm{sim}}, \quad \sum_{k \in \mathcal{F}} y_k \ge M_{\min}
```

其中二元决策变量 `x_i ∈ {0, 1}` 表示候选设计 `i` 是否入选，`S_consensus(i)` 为融合五种结构预测器与分子动力学稳定性的综合得分，`W_cap` 为容量满额权重，冲突边集 `E_sim` 编码两两全局序列一致性 `≥ 50%` 的互斥关系（严格保证任意两个入选分子序列一致性 `< 50%`），家族指示变量 `y_k ∈ {0, 1}` 与下界 `M_min` 确保最终组合覆盖多个独立的生成方法与三维螺旋拓扑家族。

---

## 仓库文档与代码导览

- **方法学与结构生物学专题文档：**
  - [`docs/01_LITERATURE_METHODOLOGY.md`](docs/01_LITERATURE_METHODOLOGY.md) — 已发表微蛋白设计文献的筛选准则复现与阈值校准分析
  - [`docs/02_RESULTS_AND_SCORING.md`](docs/02_RESULTS_AND_SCORING.md) — 多源生成规模、跨模型一致性评估与序列新颖性核查统计
  - [`docs/03_BIOLOGICAL_INTERPRETATION.md`](docs/03_BIOLOGICAL_INTERPRETATION.md) — `IL-7Rα` 结构域间肘部表位特征、多晶体构象塑性与糖盾几何分析
  - [`docs/04_VISUALIZATION_GALLERY.md`](docs/04_VISUALIZATION_GALLERY.md) — 主图与补充图的面板参数及原子级距离测量索引
  - [`docs/05_PEAK_VALLEY_RETHINK.md`](docs/05_PEAK_VALLEY_RETHINK.md) — 公开湿实验数据集上的嵌套交叉验证与尾部剪枝分析
  - [`docs/06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md`](docs/06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md) — 目录结构、核心计算脚本说明与复现指南
- **主赛道计算管线与验证数据：** [`scripts/`](scripts/) · [`runs/portfolio_nov30/`](runs/portfolio_nov30/)
- **其余六大赛道靶点设计（`EGFR`、`TNF-α`、`GLP-1R`、`TfR1`、`TL1A`、`TNFR1`）：** [`other_tracks/`](other_tracks/) · [`docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md`](docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md)

---

## 参考文献

1. McElroy, C. A., Dohm, J. A. & Walsh, S. T. R. Structural and biophysical studies of the human IL-7/IL-7Rα complex. *Structure* **17**, 54–65 (2009).
2. McElroy, C. A. *et al.* Structural reorganization of the interleukin-7 signaling complex. *Proc. Natl. Acad. Sci. USA* **109**, 2503–2508 (2012).
3. Cao, L. *et al.* Design of protein-binding proteins from the target structure alone. *Nature* **605**, 551–560 (2022).
4. Bennett, N. R. *et al.* Improving de novo protein binder design with deep learning. *Nat. Commun.* **14**, 2625 (2023).
5. Watson, J. L. *et al.* De novo design of protein structure and function with RFdiffusion. *Nature* **620**, 1089–1100 (2023).
6. Zambaldi, V. *et al.* De novo design of high-affinity protein binders with AlphaProteo. Preprint at *arXiv* https://doi.org/10.48550/arXiv.2409.08022 (2024).
7. Pacesa, M. *et al.* BindCraft: one-shot design of functional protein binders. *Nature* (2025).
