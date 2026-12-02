# 靶向人源白细胞介素-7 受体 α 的无二硫键微蛋白从头设计

**简体中文 | [English](README_en.md)**

人源白细胞介素-7 受体 α（**IL-7Rα**，UniProt `P16871`）介导淋巴细胞发育与外周免疫稳态，是急性淋巴细胞白血病及自身免疫疾病的重要治疗靶点。针对其天然细胞因子结合位点从头设计无需体外亲和力成熟的小分子结合蛋白（Miniprotein binder），面临三项共性生物物理与计算挑战：其一，正构结合界面位于两个纤连蛋白 III 型结构域（D1–D2）交界处的疏水肘部，外周紧邻四处天冬酰胺连接糖基化（N-glycan）修饰，极易引发空间位阻；其二，依赖单一深度学习结构预测网络进行多轮序列筛选时，容易诱导模型特异性的假阳性高分；其三，从头生成的表面序列常引入天冬酰胺脱酰胺或异常糖基化等化学不稳定基序。

本研究耦合多范式主链生成与约束于无半胱氨酸概率单纯形的连续松弛梯度序列设计，提出**界面核心锁定下的保守表面重设计**策略，并结合五种独立折叠网络的交叉结构一致性评估、基于公开湿实验结合数据集校准的过滤准则以及全原子显式溶剂分子动力学模拟，从 3,513 个不含半胱氨酸的初始设计中筛选出 20 个结构多样且动力学稳定的代表性候选分子（候选分子间两两序列一致性 < 50%，与已发表结合蛋白序列一致性 ≤ 70%）。同一计算设计框架同时拓展应用于 `EGFR`、`TNF-α`、`GLP-1R`、`TfR1`、`TL1A` 与 `TNFR1` 六类受体及细胞因子靶点的单域抗体（VHH）与微蛋白设计（归档于 [`other_tracks/`](other_tracks/)）。

---

## 主图 (Main Figures)

### 图 1 | 微蛋白从头生成、保守表面重设计与分子动力学验证流程

![图 1：多范式从头设计、保守表面重设计与显式溶剂分子动力学验证](docs/figures/main_fig0_pipeline_architecture.png)

**图 1 | 靶向人源 IL-7Rα 的计算设计、表面精修与多尺度结构验证体系。** **(A)** 四阶段设计与筛选流程：**（1）靶点结构与表位界定**——综合 9 种实验晶体构象比较，选用结合天然配体 IL-7 的受体胞外域晶体结构（PDB: `3DI3`）并将晶体构建体引入的表面替换位点恢复为人类野生型异亮氨酸（`Ile66`），锚定 D1–D2 结构域间 16 个天然配体接触残基及核心疏水三联体（`Val58`、`Leu80`、`Tyr139`），同时对周边四处 N-糖基化位点施加 ≥ 8.0 Å 的重原子净空约束；**（2）多范式从头序列与结构生成**——结合主链扩散生成、逆折叠序列设计与无半胱氨酸概率单纯形梯度幻觉（`PXDesign`、`RFdiffusion3`、`BindCraft` 以及基于 `Boltz-2` / `Protenix` 折叠主干的梯度优化），构建 3,513 个不含二硫键的独立设计；**（3）保守表面重设计**——固定距受体表位 < 8.0 Å 的界面核心残基，仅对远端溶剂暴露位点进行靶向替换以消除天冬酰胺脱酰胺及潜在糖基化基序，同时维持跨模型预测一致性；**（4）跨模型结构一致性筛选与动力学验证**——联合五种独立结构预测网络（`ESMFold2`、`Protenix`、`Boltz-2`、`Chai-1` 与靶点模板引导的 `AlphaFold2`）、全长跨膜同源二聚体（PDB: `9XEA`）膜面相容性检验以及全原子显式溶剂分子动力学（MD）模拟，最终通过全局组合优化确定 20 个低序列同源性的候选蛋白。 **(B)** 六个代表性谱系（`C1`、`C2`、`C47`、`C16`、`C44`、`C10`）在表面重设计前（空心圆）与重设计后（实心圆；星标为先导分子 `C1`）的独立结构预测置信度对比。左图为 `Protenix` 与 `Boltz-2` 双向界面预测对齐误差得分（`ipSAE`）的下界（筛选阈值 0.75），右图为 `Chai-1` 界面预测模板建模得分（`ipTM`，筛选阈值 0.60）。单一位点脱酰胺修复使 `C2` 的跨模型 `ipSAE` 下界由 0.70 提升至 0.78（+0.08），远端壳层重设计使 `C44` 的 `Chai-1 ipTM` 由 0.56 跨越阈值提升至 0.72（+0.17），先导分子 `C1` 在消除脱酰胺风险的同时将 `Chai-1 ipTM` 提升至 0.81（+0.03）。 **(C)** 代表性候选复合物在 310 K、0.15 M NaCl 显式溶剂（`Amber14/TIP3P`）中进行 10 ns 无约束分子动力学模拟时的结合蛋白主链折叠 Cα 均方根偏差（RMSD）轨迹。全部 20 个入选分子在模拟全程均保持紧凑折叠（主链 Cα RMSD ≤ 2.0 Å），其中 `C42` 与 `C1` 的平均主链偏差分别为 0.76 Å 与 0.99 Å，天然表位接触保持率分别达 87% 与 91%。

---

### 图 2 | 保守远端壳层重设计与单模型多轮迭代优化的跨模型泛化性对比

![图 2：保守壳层重设计对比单模型多轮迭代优化](docs/figures/main_fig1_evolution_ingenuity.png)

**图 2 | 保守表面重设计避免单模型多轮迭代优化引发的跨模型置信度退化。** **(A)** 两种序列精修策略在优化引导模型（`ESMFold2 ipSAE`）与独立验证模型（`Chai-1 ipTM`）平面上的轨迹对比。仅针对远端溶剂暴露位点的单步保守重设计（虚线箭头，由空心亲本指向实心精修分子 `C1`、`C2`、`C10`、`C16`、`C24`）在消除化学易损基序后均稳居 `Chai-1 ipTM = 0.60` 阈值上方；相反，仅依赖 `ESMFold2` 评分引导的多轮表面迭代筛选（实线轨迹，`C6` 第 1–5 轮与 `C88` 亲本至第 13 轮）虽维持高 `ESMFold2` 评分，却在独立模型上出现显著置信度崩塌。 **(B)** 单模型迭代优化过程中引导指标（实线，`ESMFold2 ipSAE`）与独立界面指标（虚线，`Chai-1 ipTM`）的逐轮分化：尽管 `ipSAE` 稳定在 0.85–0.89 的高位平台，`C6`（第 2 轮）与 `C88`（第 4–13 轮）的 `Chai-1 ipTM` 分别跌至 0.44 与 0.43，表明针对单一结构预测器过度优化易积累模型特异性的对抗性伪影。 **(C)** 统一受体叠合视角下结合蛋白表面突变位点（金色 Cα 球体）的空间分布：先导分子 `C1` 的 10 个替换位点全部位于距受体表位 ≥ 8.1 Å 的远端背面螺旋壳层，`C2` 仅涉及单一表面脱酰胺位点替换，而多轮迭代变体 `C88`（第 11 轮）的 14 个累积突变已侵入距表位 6.5 Å 的界面边缘区域。

---

### 图 3 | 先导设计分子 `C1` 与人源 IL-7Rα 预测复合物的界面作用机制

![图 3：先导分子 C1–IL-7Rα 预测复合物与原子级结合界面](docs/figures/main_fig2_hero_atomic_binding.png)

**图 3 | 先导分子 `C1`–IL-7Rα 预测复合物的三维架构与界面相互作用。** **(A)** `C1`（深蓝）结合于野生型序列回补受体胞外域（浅灰）D1–D2 铰链肘部的全局构象。将晶体结构解析的 N-乙酰葡糖胺（NAG，紫色球棍）叠合至受体 `Asn29` 与 `Asn131` 糖基化位点后，结合蛋白距糖链重原子的最近净空距离为 11.1 Å（未舍入值 11.09 Å），无空间冲突；受体回补位点 `Ile66` 位于距结合界面 27.6 Å 的远端环区。 **(B)** 界面外缘的极性盐桥与氢键锚定网络：结合蛋白 `Lys93` 侧链氨基同时与受体 `Asp102` 羧基及 `Thr104` 羟基形成静电与氢键配位（预测重原子距离分别为 2.2 Å 与 3.4 Å），并由 `Gln65` 与受体 `Gly55` 主链羰基氧之间的氢键（3.4 Å）协同固定。 **(C)** 核心疏水互补与主链氢键网络：`C1` 界面螺旋紧密包埋受体热点三联体 `Val58`、`Leu80` 与 `Tyr139`，侧翼由 `Asn16` 侧链对受体 `Leu81` 主链酰胺氮（2.7 Å）及 `Phe79` 主链羰基氧（3.1 Å）的双齿氢键加固。在 10 ns 显式溶剂动力学模拟中，`C1` 复合物界面帧均维持 9.1 条跨链氢键与 3.6 对跨链盐桥。

---

### 图 4 | 基于公开实验结合数据集的多模型集成评分校准

![图 4：公开湿实验队列上的多模型集成置信度校准](docs/figures/main_fig3_peak_valley_map.png)

**图 4 | 利用公开 IL-7Rα 实验测试数据集校准多模型集成筛选阈值。** **(A)** 在人源 IL-7Rα 独立复测一致的公开实验数据集（n = 74：35 个实验验证结合蛋白，39 个非结合蛋白）上，十种结构预测模型双向 `ipSAE` 集成均值（横轴）与最差单模型下界（纵轴）的二维分布（蓝色等值区为核回归局部结合概率）。以集成均值最低五分位（Q1）边界作为前置过滤线（竖向虚线），可在左侧剔除全部 15 个低分非结合物（左侧真阳性为 0/15），同时在右侧 100%（35/35）保留全部实测真阳性结合蛋白。 **(B)** 按多模型集成得分五等分划分后的实验结合率（由低到高依次为 0/15、8/15、8/15、9/15 与 10/14；误差线表示 Wilson 95% 置信区间，水平虚线表示队列总体基准结合率 47%）。 **(C)** 严格嵌套留一法交叉验证下，多模型集成评分在全部测试集（n = 90）、独立复测一致子集（n = 74，`AUROC = 0.74`，95% 置信区间 0.62–0.85）、不同生成方法子集及外部留出集（n = 27）上的受试者工作特征曲线下面积（AUROC）。

---

## 补充图 (Supplementary Figures)

### 补充图 S1 | 受体晶体构象比较与模板选择依据

![补充图 S1：人源 IL-7Rα 实验晶体结构比较](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png)

**补充图 S1 | 人源 IL-7Rα 不同功能态晶体结构的分辨率、热运动因子与表位构象比较。** 对比未结合游离态（`3UP1`）、天然配体 IL-7 结合态（`3DI2`、`3DI3`）、TSLP 三元复合物（`5J11`）、单克隆抗体复合物（`6P50`、`6P67`）及已发表拮抗微蛋白复合物（`7OPB`）。选用 `3DI3` 链 B 并将晶体工程替换残基恢复为野生型 `Ile66`，既保留了天然配体结合态的 D1–D2 结构域夹角与晶体糖链坐标参照，又完整覆盖 `Val58`、`Leu80`、`Tyr139` 疏水核心坐标。

---

### 补充图 S2 | 候选簇代表的多模型一致性分布与 AlphaFold2 自洽性评估

![补充图 S2：多模型一致性景观与 AlphaFold2 自洽性验证](docs/figures/supplementary/supp_fig2_four_model_landscape.png)

**补充图 S2 | 53 个非冗余结构簇的多模型交叉验证与模板引导 AlphaFold2 评估。** **(A)** 候选簇代表在 5 随机种子 `ESMFold2 ipSAE` 均值与 `min(Protenix, Boltz-2) ipSAE` 下界上的分布（颜色编码 `Chai-1 ipTM`，星标为先导分子 `C1`）。 **(B)** 候选分子的生成方法来源与链长分布（55–97 个氨基酸，0 半胱氨酸）。 **(C)** 靶点模板引导的 `AlphaFold2`（`AF2-initial-guess`）独立复核：50/53（94.3%）个结构簇代表同时满足五项单体折叠与复合物界面自洽标准（界面对齐误差 `ipAE < 7.0 Å`、结合蛋白 `pLDDT > 0.90`、单体折叠 `Cα RMSD < 1.5 Å` 及受体对齐下结合蛋白 `Cα RMSD < 2.5 Å`），其中先导分子 `C1` 达到 `ipAE = 4.84 Å` 与 `pLDDT = 0.950`。

---

### 补充图 S3 | 九种实验受体构象下的主链柔性分解

![补充图 S3：多晶体构象下的受体骨架塑性分析](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

**补充图 S3 | 跨 7 个 PDB 条目（9 条实验解析受体链）的受体主链构象变异性分析。** **(A)** 相对配体结合态参考结构逐残基计算的 Cα 原子位置偏移曲线，显示高构象柔性主要局限于远端环区（如残基 45–47 与 153 附近），而 `Val58`、`Leu80`、`Tyr139` 三联体保持高度刚性（游离态 `3UP1` 链 B 的 `Tyr139` 偏移源于晶格堆积接触）。 **(B)** 受体 D1–D2 核心区（193 个 Cα）与 16 残基正构表位区的 Cα RMSD 对比。

---

### 补充图 S4 | 已发表实验验证结合蛋白的同基准评分对比与逐级筛选规模

![补充图 S4：已发表阳性结合蛋白同口径基准与筛选漏斗](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png)

**补充图 S4 | 与文献报道 IL-7Rα 结合蛋白的统一计算基准比较及候选分子筛选流程。** **(A)** 在完全一致的 `ESMFold2` 预测流程下，本研究入选的 20 个候选分子与 38 个已发表湿实验验证结合蛋白（涵盖 Cao 等 2022、Watson 等 `RFdiffusion` 2023、Zambaldi 等 `AlphaProteo` 2024 及 `PXDesign` 2025）的界面置信度分布对比（文献对照最高分为 0.888，本研究先导分子 `C1` 多随机种子均值达 0.898）。 **(B)** 从 528 个四模型评估候选库经化学稳定性、糖盾净空、跨模型一致性、15,243 条公开序列新颖性核查及 `AlphaFold2` 自洽性复核至最终 20 个多样化代表分子的逐级保留规模。

---

### 补充图 S5 | 全长受体跨膜同源二聚体膜面相容性与候选分子 `C42` 界面结构

![补充图 S5：全长跨膜同源二聚体膜面放置与 C42 结合界面](docs/figures/supplementary/supp_fig5_9xea_and_c42.png)

**补充图 S5 | 细胞膜表面空间相容性建模与候选分子 `C42` 的原子级界面网络。** **(A)** 将预测的 `C1`–IL-7Rα 胞外复合物刚体叠合至溶液核磁共振（NMR）解析的跨膜同源二聚体结构（PDB: `9XEA`，残基 `236–266`，共 15 个构象系综模型）：全部 300 组构建构象（20 个入选分子 × 15 个 NMR 构象）均完全位于脂质双分子层胞外侧（`z = 0` 外叶平面上方 +18.5 Å 至 +61.5 Å，`C1` 在代表构象上高出膜面 +55.4 Å），无膜面空间冲突。 **(B)** 扩散生成路线代表分子 `C42` 的预测界面氢键与盐桥网络，其在 10 ns 显式溶剂动力学模拟中维持 0.76 Å 的主链折叠 Cα RMSD 以及帧均 9.2 条跨链氢键与 3.9 对盐桥。

---

## 设计方法与数学模型 (Design Methodology)

### 1. 无半胱氨酸概率单纯形上的连续松弛序列优化

在基于折叠网络梯度的从头序列幻觉与可变区重设计中，为从源头避免游离半胱氨酸引发的氧化错配或二聚化聚集，每个可设计残基位点的氨基酸分布被严格约束在剔除半胱氨酸后的 19 维概率单纯形流形上：

```math
\Delta^{18} = \left\{ \mathbf{p} \in \mathbb{R}^{19}_{\ge 0} \;\middle|\; \sum_{k=1}^{19} p_k = 1 \right\}
```

优化过程采用带两阶段温度退火（100 步软分布探索与 20 步尖锐投影坍缩）的加速近端梯度法，在单纯形流形上联合最小化涵盖单体紧致度、靶标热点接触势、界面对齐误差与蛋白质语言模型伪对数似然的复合目标函数：

```math
\mathcal{L}(\mathbf{P}_{19}) = 0.5\,\mathcal{L}_{\mathrm{within}} + 0.8\,\mathcal{L}_{\mathrm{contact}}(\mathcal{I}_{\mathrm{var}}, \mathcal{I}_{\mathrm{epitope}}) + 0.2\,\mathcal{L}_{R_g} + 0.05\,\mathcal{L}_{\mathrm{inter\text{-}PAE}} + 0.04\,\mathcal{L}_{\mathrm{ipTM}} + \lambda_{\mathrm{PLL}}\,\mathcal{L}_{\mathrm{ESMC\text{-}6B}}
```

其中单体内部接触项（`within`）与回旋半径项（`Rg`）约束结合蛋白折叠紧致度，界面接触势（`contact`）驱动结合蛋白可变位点集合与受体表位热点形成紧密堆积，跨链预测对齐误差（`inter-PAE`）与界面模板建模得分（`ipTM`）强化复合物界面几何置信度，蛋白质语言模型项（`ESMC-6B`）提供进化序列合理性正则化。解码阶段依据位置特异性概率分布的香农熵对表面脱酰胺（`NG`/`NS`）、天冬氨酸异构化（`DG`）及潜在糖基化序列子（`NxS/T`）执行优先定点消除。

### 2. 兼顾跨模型置信度与拓扑多样性的整数线性规划选择

为避免贪心排序导致入选分子集中于单一主链家族，本研究在通过全部生物物理与新颖性过滤的候选集合上构建 0-1 混合整数线性规划模型，求解全局最优的 20 个多样化代表分子集合：

```math
\max_{\mathbf{x} \in \{0,1\}^{|\mathcal{P}|},\; \mathbf{y} \in \{0,1\}^{|\mathcal{F}|}} \sum_{i \in \mathcal{P}} \left( W_{\mathrm{cap}} + S_{\mathrm{consensus}}(i) \right) x_i \quad \text{s.t.} \quad \sum_{i \in \mathcal{P}} x_i \le 20, \quad x_i + x_j \le 1 \;\;\forall (i,j) \in \mathcal{E}_{\mathrm{sim}}, \quad \sum_{k \in \mathcal{F}} y_k \ge M_{\min}
```

其中二元变量 `x_i ∈ {0, 1}` 表示候选设计 `i` 是否入选，`S_consensus(i)` 为跨模型综合结构置信度得分，`W_cap` 为容量满额权重，相似边集合 `E_sim` 编码两两全局序列一致性 ≥ 50% 的互斥关系（保证入选分子间两两序列一致性严格低于 50%），家族指示变量 `y_k ∈ {0, 1}` 与多样性下限 `M_min` 则确保最终集合覆盖多个独立的骨架拓扑与生成方法家族。

---

## 仓库文档与代码导览 (Repository Guide)

- **方法学与结构生物学专题文档：**
  - [`docs/01_LITERATURE_METHODOLOGY.md`](docs/01_LITERATURE_METHODOLOGY.md) — 已发表微蛋白设计文献的筛选准则复现与阈值校准分析
  - [`docs/02_RESULTS_AND_SCORING.md`](docs/02_RESULTS_AND_SCORING.md) — 多源生成规模、跨模型一致性评估与序列新颖性核查统计
  - [`docs/03_BIOLOGICAL_INTERPRETATION.md`](docs/03_BIOLOGICAL_INTERPRETATION.md) — IL-7Rα 结构域间肘部表位特征、多晶体构象塑性与糖盾几何分析
  - [`docs/04_VISUALIZATION_GALLERY.md`](docs/04_VISUALIZATION_GALLERY.md) — 主图与补充图的面板参数及原子级距离测量索引
  - [`docs/05_PEAK_VALLEY_RETHINK.md`](docs/05_PEAK_VALLEY_RETHINK.md) — 公开湿实验数据集上的嵌套交叉验证与尾部剪枝分析
  - [`docs/06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md`](docs/06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md) — 目录结构、核心计算脚本说明与复现指南
- **计算管线与验证数据：** [`scripts/`](scripts/) · [`runs/portfolio_nov30/`](runs/portfolio_nov30/)
- **其余六类受体与细胞因子靶点设计（`EGFR`、`TNF-α`、`GLP-1R`、`TfR1`、`TL1A`、`TNFR1`）：** [`other_tracks/`](other_tracks/) · [`docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md`](docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md)

---

## 参考文献 (References)

1. McElroy, C. A., Dohm, J. A. & Walsh, S. T. R. Structural and biophysical studies of the human IL-7/IL-7Rα complex. *Structure* **17**, 54–65 (2009).
2. McElroy, C. A. *et al.* Structural reorganization of the interleukin-7 signaling complex. *Proc. Natl. Acad. Sci. USA* **109**, 2503–2508 (2012).
3. Cao, L. *et al.* Design of protein-binding proteins from the target structure alone. *Nature* **605**, 551–560 (2022).
4. Bennett, N. R. *et al.* Improving de novo protein binder design with deep learning. *Nat. Commun.* **14**, 2625 (2023).
5. Watson, J. L. *et al.* De novo design of protein structure and function with RFdiffusion. *Nature* **620**, 1089–1100 (2023).
6. Zambaldi, V. *et al.* De novo design of high-affinity protein binders with AlphaProteo. Preprint at *arXiv* https://doi.org/10.48550/arXiv.2409.08022 (2024).
7. Pacesa, M. *et al.* BindCraft: one-shot design of functional protein binders. *Nature* (2025).
