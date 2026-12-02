# 补充说明 4 | 图表索引与预测界面原子距离测量表

本页汇总主图（`docs/figures/`）与补充图（`docs/figures/supplementary/`）的高分辨率位图（300 DPI `.png`）及可编辑矢量文件（`.pdf`）索引，并列出三维结构图中标注的界面原子对及未舍入几何测量值。所有结构渲染中仅展示分子编号、残基位点与物理距离，不包含候选分子完整氨基酸序列。

---

## 1. 主图面板参数与原子级几何测量

### 图 1 | `main_fig0_pipeline_architecture.png`
- **面板 A**：四阶段计算设计与多尺度验证流程，展示 9 晶体受体构象叠合、四类代表性无半胱氨酸生成骨架（`C42`、`C26`、`C105`、`C16`）、保守表面重设计与单模型迭代对比（`C2`、`C1` 对比 `C88`）以及 `9XEA` 跨膜同源二聚体全长组装。
- **面板 B**：6 个代表性谱系（`C1`、`C2`、`C47`、`C16`、`C44`、`C10`）在表面重设计前后的 `min(Protenix, Boltz-2) ipSAE` 与 `Chai-1 ipTM` 成对变化。
- **面板 C**：310 K、0.15 M NaCl 显式溶剂（`Amber14/TIP3P`）下 10 ns 无约束分子动力学模拟的结合蛋白折叠主链 Cα RMSD 轨迹（`C42`、`C47`、`C1`、`C6`、`C2`；全部 20 个入选分子汇总见 [`md_summary.csv`](../runs/portfolio_nov30/p1_md_openmm/md_summary.csv)）。

### 图 2 | `main_fig1_evolution_ingenuity.png`
- **面板 A–B**：保守远端壳层单步重设计（`C1`、`C2`、`C10`、`C16`、`C24`）与单一预测网络引导的多轮迭代优化（`C6` 第 1–5 轮、`C88` 亲本至第 13 轮）在 `ESMFold2 ipSAE` 与 `Chai-1 ipTM` 上的对比。
- **面板 C**：统一受体对齐相机视角下的突变位点空间分布（`C1` 远端壳层 10/96 个位点距表位最近重原子距离为 8.1 Å；`C88` 第 11 轮 14/68 个位点侵入至距表位 6.5 Å）。

### 图 3 | `main_fig2_hero_atomic_binding.png`（先导分子 `C1`–IL-7Rα 预测界面）
- **面板 A（全局构象）**：晶体 `Asn29` 与 `Asn131` 位点叠合的 N-乙酰葡糖胺（NAG）至 `C1` 最近重原子距离为 **11.09 Å**（图注标为 11.1 Å）；野生型回补位点 `Ile66`（晶体位点 46）至 `C1` 最近重原子距离为 **27.63 Å**（图注标为 27.6 Å）。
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

### 图 4 | `main_fig3_peak_valley_map.png`
- **面板 A–C**：基于公开实验结合数据集（n = 74 个独立复测一致样本：35 个结合蛋白、39 个非结合蛋白）校准的十模型集成均值与最差单模型下界分布、五等分实验结合率（Wilson 95% 置信区间）及嵌套留一法 AUROC 对比。

---

## 2. 补充图索引与候选分子 `C42` 界面测量

### 补充图 S5 面板 B（候选分子 `C42`–IL-7Rα 预测界面原子对明细）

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
| 补充图 S1 | `docs/figures/supplementary/supp_fig1_target_pdb_rationale.png` | `docs/figures/supplementary/supp_fig1_target_pdb_rationale.pdf` |
| 补充图 S2 | `docs/figures/supplementary/supp_fig2_four_model_landscape.png` | `docs/figures/supplementary/supp_fig2_four_model_landscape.pdf` |
| 补充图 S3 | `docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png` | `docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.pdf` |
| 补充图 S4 | `docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png` | `docs/figures/supplementary/supp_fig4_literature_gates_and_repro.pdf` |
| 补充图 S5 | `docs/figures/supplementary/supp_fig5_9xea_and_c42.png` | `docs/figures/supplementary/supp_fig5_9xea_and_c42.pdf` |
