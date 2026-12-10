# 补充说明 4 | 图表定量说明与预测界面原子距离测量表

本页汇总主图（`docs/figures/`）、方法机理图与补充图（`docs/figures/supplementary/`）的各子图定量内容、统计量定义及预测界面原子对精确几何测量值。所有图像文件均同时提供高分辨率位图（300 DPI `.png`）与矢量文件（`.pdf`），图中仅标注候选分子编号、残基位点与物理距离，不包含完整氨基酸序列。

---

## 1. 主图与方法图子图定量说明及原子级测量

### 图 1 | `main_fig0_pipeline_architecture.png`（A–I）
- **面板 A**：四阶段计算设计与多级筛选流程，依次展示无半胱氨酸初始库生成与初筛（`3,513 → 528`）、`< 8.0 Å` 核心锁定精修与四模型一致筛选及聚类（`528 → 84 → 53`）、`AF2-initial-guess`（`50/53`）、10 ns 显式溶剂 MD 与 `9XEA` 跨膜二聚体膜面净空校验（`+55.4 Å`）以及 `0–1 MILP` 组合优选（`53 → 20`）。
- **面板 B–C**：先导分子 `Lead C1`（`96 aa`，`H1–H4` 四螺旋束）中 `< 8.0 Å` 固定界面核心与 10 个 `≥ 8.0 Å` 远端精修位点的径向空间分布（B），以及 84 个四模型达标候选在成对全局序列一致性 `≥ 50%` 互斥约束（143 条冲突边）下的独立集优选网络 `G = (P, E_sim)`（C）。
- **面板 D–E**：20 个入选分子经完全连锁层次聚类排序的 `20 × 20` 成对全局序列一致性下三角矩阵及相对无约束贪心前 20 名的 190 对序列差异度分布对比（D，入选组差异度 `52%–80%`，中位数 `68%`）；统一物理比例尺下按四螺旋束（`4H`，`n = 10`，`70–96 aa`）与三螺旋束（`3H`，`n = 10`，`62–92 aa`）分组排列的全部 20 个预测单体主链结构（E）。
- **面板 F–I**：51 个非冗余簇与 20 个入选分子在三模型（`ESMFold2`、`Protenix`、`Boltz-2`）`ipSAE` 均值–最小值空间的分布及四个代表复合物结构（F）；五种独立结构预测模型上的跨模型置信度中位数与四分位区间（G）；`310 K`、`0.15 M NaCl`（`Amber14/TIP3P`）下 10 ns 显式溶剂 MD 的螺旋核心、全程均值与末 2 ns 骨架 `Cα RMSD` 分布（H，全部 `< 2.0 Å`；逐分子统计见 [`md_summary.csv`](../runs/portfolio_nov30/p1_md_openmm/md_summary.csv)）；以及 `Lead C1` 在热点三联体距离与极性钳制距离上的二维构象自由能投影（I，主势阱深度 `< 1 k_B T`）。

### 图 2 | `main_fig1_evolution_ingenuity.png`（A–F）
- **面板 A–B**：单步远端保守重设计（`C1`、`C2`、`C10`、`C16`、`C24`）与单一预测模型引导的多轮迭代序列优化（`C6` 第 1–5 轮、`C88` 亲本至第 13 轮）在 `ESMFold2 ipSAE` 与独立 `Chai-1 ipTM` 上的轨迹对比（A），以及突变位点相对受体表位热点中心的最小距离分布（B，`Lead C1` 10 个位点 `≥ 8.1 Å`，`C2` `Asn12` 位点 `8.4 Å`，而 `C88 R11` 侵入至 `6.5 Å`）。
- **面板 C–D**：26 条独立谱系在 `R1–R13` 单模型表面迭代中独立 `Chai-1 ipTM` 的逐轮退化矩阵与达标率（`≥ 0.60`）衰减趋势（C），以及代表谱系 `C6` 和 `C88` 引导得分与独立验证得分的逐轮背离曲线（D）。
- **面板 E–F**：保守远端重设计分子（`Lead C1`、`C2`）与单模型多轮迭代界面边缘侵入变体（`C88 R11`、`C6 R2`）在统一受体对齐视角下的预测复合物结构及 `Lead C1` `H1–H4` 突变序列位置对照。

### 图 3 | `main_fig2_hero_atomic_binding.png`（A–F，先导分子 `C1`–IL-7Rα 预测界面）
- **面板 A（全局构象）**：晶体 `Asn29` 与 `Asn131` 位点叠合的 N-乙酰葡糖胺（NAG）至 `Lead C1` 最近重原子距离为 **11.09 Å**（图中标为 `11.1 Å`）；野生型回补位点 `Ile66`（晶体编号 46）至 `Lead C1` 最近重原子距离为 **27.63 Å**（图中标为 `27.6 Å`）。
- **面板 B（极性锚定区）与面板 C（疏水热点核心）原子对测量明细**：

| 面板区域 | 图中标注距离 | 受体残基与原子 – 结合蛋白残基与原子 | 预测坐标精确距离 (Å) | 相互作用类型 |
| :--- | :---: | :--- | ---: | :--- |
| 极性锚定区 (Panel B) | `2.2 Å` | `Asp102 OD2 – Lys93 NZ` | 2.214 | 跨链盐桥 |
| 极性锚定区 (Panel B) | `3.4 Å` | `Thr104 OG1 – Lys93 NZ` | 3.441 | 侧链氢键 |
| 极性锚定区 (Panel B) | `3.4 Å` | `Gly55 O – Gln65 NE2` | 3.425 | 主链–侧链氢键 |
| 热点核心区 (Panel C) | `2.7 Å` | `Leu81 N – Asn16 OD1` | 2.713 | 主链–侧链短距氢键 |
| 热点核心区 (Panel C) | `3.1 Å` | `Phe79 O – Asn16 ND2` | 3.055 | 主链–侧链氢键 |
| 热点核心区 (Panel C) | `3.4 Å` | `Leu80 CA – Asn16 OD1` | 3.401 | 核心紧密范德华接触 |
| 热点核心区 (Panel C) | `3.4 Å` | `Val58 CG1 – Ala8 O` | 3.431 | 疏水核心堆积 |
| 热点核心区 (Panel C) | `3.6 Å` | `Tyr139 OH – Asn16 CB` | 3.557 | 肘部芳香环堆积 |
| 热点核心区 (Panel C) | `3.9 Å` | `Tyr139 O – Val20 CG1` | 3.871 | 疏水核心堆积 |
| 热点核心区 (Panel C) | `3.9 Å` | `Tyr139 CE1 – Leu17 N` | 3.938 | 肘部疏水接触 |

- **面板 D–F**：跨链核心接触残基对的静态最小重原子距离与 10 ns MD 接触占据率（`< 4.5 Å` 帧比例）矩阵（D）；`Lead C1` 10 ns MD（`500` 帧）二维构象自由能投影（E，`< 1 k_B T`）；以及在溶液 NMR 全长跨膜同源二聚体 `9XEA`（15 个构象 × 20 个入选分子 = `300` 组组装体）上的脂双层外叶垂直净空区间分布（F）。

### 图 4 | `main_fig3_peak_valley_map.png`（A–F）
- **面板 A–C**：基于公开湿实验复测一致队列（`n = 74`：35 个结合蛋白、39 个非结合物）拟合的十模型 `ipSAE` 均值–最小值局部核回归结合概率等高面（A，留一交叉验证选定带宽并限制于第 6 近邻数据支撑域）、五等分实测结合率及二项 Wilson 95% 置信区间（B，`Q1 = 0/15` 至 `Q5 = 10/14`），以及多队列零泄漏嵌套留一法 `AUROC` 与 2,000 次分层自助法 95% 置信区间（C）。
- **面板 D–F**：本研究 20 个入选分子与 38 个已发表湿实验阳性 `IL-7Rα` 结合蛋白的统一 `ESMFold2 ipSAE` 对比（D，`n ≥ 8` 组绘制核密度包络与四分位距，`n < 8` 组展示个体散点与中位数）、53 个非冗余簇代表的靶点模板引导 `AF2-initial-guess` 自洽性评估（E，`50/53` 通过五项标准），以及入选组合在三模型共识空间中的分布与代表复合物结构（F）。

### 图 M1 | `method_fig_math_framework.png`（A–F）
- **面板 A–B**：19 维无半胱氨酸概率单纯形 `Δ¹⁸` 连续松弛近端梯度序列优化机制（A）与基于 84 候选同源冲突图 `G = (P, E_sim)` 的 `0–1 MILP` 组合优选机制（B）。
- **面板 C–F**：220 条单纯形优化轨迹在复合损失与跨链 `PAE` 上的终端收敛分布（C）、20 个入选复合物在 `< 8.0 Å` 冻结核心与 `≥ 8.0 Å` 溶剂壳层的七类氨基酸理化组成对比（D）、`53 × 53` 层次聚类全局序列一致性矩阵（E），以及无约束贪心前 20 名与 `0–1 MILP` 入选 20 分子的 190 对序列一致性分布与生成路线覆盖度对比（F）。

---

## 2. 补充图说明与候选分子 `C42` 界面测量

- **图 S1（A–D）**：7 个 PDB 条目实验受体结构的分辨率与表位 `Cα` B 因子（A）、`D2` 对齐多构象叠合（B）、相对 `3UP1` 链 A 的热点 `Cα` 位移矩阵（C）及 20 个入选分子在各受体状态与糖链映射态下的空间相容比例（D）。
- **图 S2（A–C）**：53 个非冗余簇代表的四模型交叉置信度分布（A）、生成路线与链长组成（B）及 `AF2-initial-guess` 自洽性验证（C）。
- **图 S3（A–C）**：9 条实验受体链相对 `3DI3` 模板的逐残基 `Cα` 偏移（A）、`3UP1` 链 B `Tyr139` 环区 `4.55 Å` 摆动三维叠合（B）及全局核心与 16 残基正构表位 `Cα RMSD` 对比（C）。
- **图 S4（A–B）**：38 个已发表湿实验结合蛋白与本研究 20 个入选分子的同口径 `ESMFold2 ipSAE` 分布（A）及从 528 个四模型评估候选至最终 20 分子的逐级筛选保留统计（B）。

### 图 S5 面板 B（候选分子 `C42`–IL-7Rα 预测界面原子对明细）

| 图中标注距离 | 受体残基与原子 – 结合蛋白残基与原子 | 预测坐标精确距离 (Å) | 相互作用类型 |
| :---: | :--- | ---: | :--- |
| `2.6 Å` | `Glu59 N – Asp4 OD1` | 2.581 | 主链–侧链氢键 |
| `2.6 Å` | `Lys138 NZ – Glu44 OE1` | 2.606 | 跨链盐桥 |
| `2.8 Å` | `Val58 CG2 – Arg45 NH1` | 2.757 | 热点接触 |
| `2.8 Å` | `Leu80 O – Asn42 ND2` | 2.789 | 主链–侧链氢键 |
| `2.8 Å` | `Leu57 O – Asn7 ND2` | 2.813 | 主链–侧链氢键 |
| `3.1 Å` | `Tyr139 OH – Gly41 CA` | 3.139 | 酚羟基–主链极性接触 |

---

## 3. 图像文件清单

| 图号 | 高分辨率位图 (PNG, 300 DPI) | 矢量图文件 (PDF) |
| :--- | :--- | :--- |
| 图 1 | `docs/figures/main_fig0_pipeline_architecture.png` | `docs/figures/main_fig0_pipeline_architecture.pdf` |
| 图 2 | `docs/figures/main_fig1_evolution_ingenuity.png` | `docs/figures/main_fig1_evolution_ingenuity.pdf` |
| 图 3 | `docs/figures/main_fig2_hero_atomic_binding.png` | `docs/figures/main_fig2_hero_atomic_binding.pdf` |
| 图 4 | `docs/figures/main_fig3_peak_valley_map.png` | `docs/figures/main_fig3_peak_valley_map.pdf` |
| 图 5 | `docs/figures/main_fig4_exclusion_analysis.png` | `docs/figures/main_fig4_exclusion_analysis.pdf` |
| 图 M1 | `docs/figures/method_fig1_simplex_optimization.png` | `docs/figures/method_fig1_simplex_optimization.pdf` |
| 图 M2 | `docs/figures/method_fig2_milp_selection.png` | `docs/figures/method_fig2_milp_selection.pdf` |
| 图 S1 | `docs/figures/supplementary/supp_fig1_target_pdb_rationale.png` | `docs/figures/supplementary/supp_fig1_target_pdb_rationale.pdf` |
| 图 S2 | `docs/figures/supplementary/supp_fig2_four_model_landscape.png` | `docs/figures/supplementary/supp_fig2_four_model_landscape.pdf` |
| 图 S3 | `docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png` | `docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.pdf` |
| 图 S4 | `docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png` | `docs/figures/supplementary/supp_fig4_literature_gates_and_repro.pdf` |
| 图 S5 | `docs/figures/supplementary/supp_fig5_9xea_and_c42.png` | `docs/figures/supplementary/supp_fig5_9xea_and_c42.pdf` |
