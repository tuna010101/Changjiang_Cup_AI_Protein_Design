# 可视化画廊

公开图是四张主图和五张补图。主图在 `docs/figures/`，补图在 `docs/figures/supplementary/`。图中只有编号、分数、距离和结构偏差，没有氨基酸序列。首页只嵌主图与补图；本页给出每张图的面板定义。

PNG 与同名 PDF 成对存放。距离以成图像素所依据的坐标为准，并在下面写成图上标签和未舍入测量值。

---

## 主图 0　`main_fig0_pipeline_architecture.png`

![主图0 多范式设计、分步精修与 10 ns 动力学稳定性](figures/main_fig0_pipeline_architecture.png)

A 是端到端四阶段分子设计流程：1 · 靶点构象锁定（`3DI3_B_WT_I66` 野生型回补、9 晶体构象叠合、16 个 IL-7 表位残基与 `Val58/Leu80/Tyr139` 三联体、4 处 N-糖基化盾净空 ≥ 8.0 Å）；2 · 多源异构生成（`PXDesign-d`、`RFdiffusion3 + SolubleMPNN`、`BindCraft` 与 `Mosaic Boltz-2 / Protenix` 19 维无半胱氨酸单纯形梯度直优 `Simplex-APGM`，共生成 3,513 条唯一序列）；3 · 分步表面精修（PSSM 最大熵引导 `NG/NS/DG/NxST → 0` 化学风险擦除、冻结 `< 8.0 Å` 核心的单轮外缘 `SolubleMPNN` 保守外壳重设计、四模型方向下界止损规则）；4 · 五预言机筛选与 MILP 席位（`5-seed ESMFold2`、`3-seed Protenix`、`3-seed Boltz-2`、`3-seed Chai-1` 与 `True AF2-IG`、双供应商湿实验 Q1 峰谷过滤、`9XEA` 跨膜同源二聚体核查、20 × 10 ns OpenMM 显式溶剂动力学与 `SciPy MILP` 20 席组合优化）。

B 是六个代表性精修谱系（`C1`、`C2`、`C47`、`C16`、`C44`、`C10`）从精修前亲本（空心圆）到精修后子代（实心圆/星标）在 `min(Protenix, Boltz-2) ipSAE`（门槛 0.75）与 `Chai-1 ipTM`（门槛 0.60）上的跃迁：`C2` 单点修复 `NG12` 使正交下界从 0.699 跨过 0.75 门槛升至 0.780（+0.08）；`C44` 保守表面重设计使 `Chai-1 ipTM` 从 0.557 跨过 0.60 门槛升至 0.722（+0.17）；`C1` 消除 1 处 `NG` 并使 `Chai-1 ipTM` 从 0.777 提升至 0.809（+0.03）。

C 是代表性前排分子在 10 ns 显式溶剂 OpenMM 动力学中的结合蛋白内部主链折叠 Cα RMSD 轨迹及三维结构缩略图呼出（最终 20 席全部 20/20 稳定）。

---

## 主图 1　`main_fig1_evolution_ingenuity.png`

![主图1 两条表面策略](figures/main_fig1_evolution_ingenuity.png)

两条表面策略画在同一张图上。

策略 1 留在四模型共识里。C1（`boltz2_core_L96_b011_r0__mpnn_surf_6`）是保守外壳：相对进化前亲本净改 10/96 个位点。C2、C10、C16、C24 是单点化学负债修复。C1 的五种子 ESMFold2 ipSAE 均值是 0.898，Chai-1 ipTM 是 0.809，高于建池线 0.60。

策略 2 只按 ESMFold2 多轮改外缘。C6 画 R1–R5。C88 从 Parent 画到 R13。C6 的 R2 Chai-1 ipTM 是 0.441，C88 的 R11 是 0.428，都低于 0.60；对应节点的 ESMFold2 ipSAE 没有一起跌破。C88 是表面进化家族 `c088`，不是主榜 `cluster_id = 88`。

下排三张结构使用同一套靶点对齐的相机：C1 的外壳、C2 的一个修复位点、C88 R11 的多轮外缘。C1 上被改位点到 IL-7 表位的最近重原子距离是 8.1 Å，C88 R11 是 6.5 Å。这两个数是距离，不是安全或失败的判词。

## 主图 2　`main_fig2_hero_atomic_binding.png`

![主图2 预测的 C1–IL-7Rα 复合物](figures/main_fig2_hero_atomic_binding.png)

标题是 Predicted C1–IL-7Rα complex。坐标是 C1 的预测复合物，不是实验结构。膜上的 9XEA 放置和 C42 的口袋不在这张图里，它们在补图 5。

A 是复合物总览。N29 与 N131 的晶体 N-乙酰葡糖胺转到这个预测受体上之后，到结合蛋白的最近重原子距离是 11.09 Å，图上记为 11.1 Å。Ile66（作者残基 46）到结合蛋白的最近重原子距离是 27.63 Å，图上记为 27.6 Å。

B 是极性锚点，C 是热点核心。局部表面两侧分开上色：受体补丁 `#E69F00`，结合蛋白补丁 `#D63E2F`。图上距离标签对应的原子对如下。

| 面板 | 图上标签 | 原子对 | 测量 (Å) |
| --- | --- | --- | ---: |
| 极性锚点 | 2.2 Å | Asp102 OD2–Lys93 NZ | 2.214 |
| 极性锚点 | 3.4 Å | Thr104 OG1–Lys93 NZ | 3.441 |
| 极性锚点 | 3.4 Å | Gly55 O–Gln65 NE2 | 3.425 |
| 热点核心 | 3.4 Å | Val58 CG1–Ala8 O | 3.431 |
| 热点核心 | 3.4 Å | Leu80 CA–Asn16 OD1 | 3.401 |
| 热点核心 | 3.6 Å | Tyr139 OH–Asn16 CB | 3.557 |
| 热点核心 | 3.9 Å | Tyr139 O–Val20 CG1 | 3.871 |
| 热点核心 | 3.9 Å | Tyr139 CE1–Leu17 N | 3.938 |
| 热点核心 | 2.7 Å | Leu81 N–Asn16 OD1 | 2.713 |
| 热点核心 | 3.1 Å | Phe79 O–Asn16 ND2 | 3.055 |

热点核心的几何是 Val58、Leu80、Tyr139 与结合蛋白侧链的堆积。其中按氢键读的两条短接触是 Leu81–Asn16 2.7 Å 和 Phe79–Asn16 3.1 Å。

## 主图 3　`main_fig3_peak_valley_map.png`

![主图3 共识队列的 mean10 与 min10](figures/main_fig3_peak_valley_map.png)

队列是双供应商共识子集，n = 74：双方都判结合的 35 条，以及双方都判 non_binder 的 39 条。未表达的那一条不在这个分母里。51 个洁净簇没有十模型 mean10，所以没有画上这张坐标。

A 的横轴是 mean10（十个方向最小值 ipSAE 的平均），纵轴是 min10（这十个数里的最小）。对角线是 min = mean。竖线放在 mean10 第 15 名与第 16 名的中点，也就是最低五分位的边界。这条线左侧 0/15 个结合；35 个共识真阳性全部在线的右侧。背景只画有邻近样本支持的局部概率，稀疏区不是额外的观测。

B 是同一 mean10 的五个分位。命中计数是 0/15、8/15、8/15、9/15、10/14。误差线是 Wilson 95% 区间：Q1 为 0.000–0.204，所以 0/15 不是「命中概率等于 0」。水平参照是 35/74。

C 是分队列 AUROC，各自带 95% 区间和自己的样本量、分数定义。全库 mean10、共识子集 mean10、PXDesign 组内 mean10、BoltzGen 组内 mean10 放在一起，Blind-42 的 min4 单独一组。它们不是同一次测试上的名次。锁定的点估计见 `docs/05_PEAK_VALLEY_RETHINK.md`：共识子集 mean10 的留一 AUROC 是 0.737（0.620–0.850）。

---

## 补图 1　`supplementary/supp_fig1_target_pdb_rationale.png`

![补图1 靶点晶体选择](figures/supplementary/supp_fig1_target_pdb_rationale.png)

这张图说明设计参照为什么用 Ile66 修正的 3DI3，以及未结合、IL-7 复合物、TSLP、抗体和拮抗 minibinder 这几类晶体不能互相替代。表位与 Val58 / Leu80 / Tyr139 的 Cα 偏移相对未结合的 3UP1 链 A。另一面板是这些拷贝上的表位接触、热点覆盖、N-乙酰葡糖胺间隙和碰撞通过比例。6P50 缺 Tyr139，不能当成全表位证据。生物学读法在 `docs/03_BIOLOGICAL_INTERPRETATION.md`。

## 补图 2　`supplementary/supp_fig2_four_model_landscape.png`

![补图2 53 条池的四模型与 True AF2-IG](figures/supplementary/supp_fig2_four_model_landscape.png)

A 是 53 条验证池。横轴是五种子 ESMFold2 ipSAE 均值，纵轴是 Protenix 与 Boltz-2 方向最小值的较小者，颜色是 Chai-1 ipTM。星标是 C1。呼出的簇是 C1、C2、C6、C16、C26、C42、C47。

B 按生成路线和长度段堆叠这 53 条。

C 是 True AF2-IG。横轴 ipAE，纵轴 binder pLDDT，颜色是 binder 自身 Cα RMSD。50/53 通过五门标记。未通过的三点是 C2、C44 和 C187。图上的绿色参照带标的是 ipAE < 10 Å 与 pLDDT > 0.90，便于读散点；记入 `pass_pxd_af2ig_5gates` 的 ipAE 切线是 < 7 Å，另外还有 binder RMSD < 1.5 Å 和受体对齐后 binder RMSD < 2.5 Å。C1 落在通过的一侧（ipAE 4.84 Å，pLDDT 0.950）。

## 补图 3　`supplementary/supp_fig3_multipdb_receptor_plasticity.png`

![补图3 受体构象塑性](figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png)

七个 PDB、九个实验构象，参照是 `3DI3_B_WT_I66`。分组柱是核心 Cα RMSD、16 个 IL-7 表位残基的 Cα RMSD，以及 Val58、Leu80、Tyr139 在该叠合下的偏移。3UP1 链 B 的 Tyr139 偏离最大，读作晶格堆积，不作为未结合溶液态。6P50 只有 D1，Tyr139 一列为空。逐残基曲线标出表位、三个热点、Ile66 和四个 N-糖位点。

## 补图 4　`supplementary/supp_fig4_literature_gates_and_repro.png`

![补图4 文献复现与选择漏斗](figures/supplementary/supp_fig4_literature_gates_and_repro.png)

A 把文献重放的已发表结合蛋白与本项目前 20 席的五种子 ESMFold2 均值放在同一把尺子上。三条参照仍是 RFdiffusion 0.8299、PXDesign 0.8434、AlphaProteo 0.8884。C1 的五种子均值标为 0.898。

B 是选择漏斗：主榜、洁净化学、糖与表位、四模型共识（84 条 / 51 簇）、扩展库原创性 53/53、True AF2-IG 五门 50/53、最终 20 席。漏斗计数的分母各不相同，柱高不能连成一条存活曲线来相减。

## 补图 5　`supplementary/supp_fig5_9xea_and_c42.png`

![补图5 9XEA 膜放置与 C42 界面](figures/supplementary/supp_fig5_9xea_and_c42.png)

A 是 C1 的预测胞外复合物刚体接到 `9XEA` model 1 上的跨膜同源二体。外叶参考平面画在 z = 0，胞外为正。这条 model 1 上结合蛋白最低重原子高度是 +55.4 Å（测量 55.436 Å）。V253G 相对野生型跨膜序列的 ΔipTM 是 0.000。这不是已解析的四链实验结构。20×15 的全体膜高见 README，不在这一格里重复成另一套范围。

B 是 C42（`il7ra_wide_L92_rank_1`，席位 #6，PXDesign）的预测界面，配色与主图 2 的两侧补丁相同。图上距离如下。

| 图上标签 | 原子对 | 测量 (Å) |
| --- | --- | ---: |
| 2.6 Å | Glu59 N–Asp4 OD1 | 2.581 |
| 2.6 Å | Lys138 NZ–Glu44 OE1 | 2.606 |
| 2.8 Å | Leu80 O–Asn42 ND2 | 2.789 |
| 2.8 Å | Leu57 O–Asn7 ND2 | 2.813 |
| 2.8 Å | Val58 CG2–Arg45 NH1 | 2.757 |
| 3.1 Å | Tyr139 OH–Gly41 CA | 3.139 |

图下两块字来自已经落盘的摘要，不是新的测量。C1：五种子 ESM 0.898，True AF2-IG ipAE 4.84 Å；10 ns 的表位接触保持 90.9%，跨链氢键 9.1，盐桥 3.6。C42：10 ns 折叠 Cα RMSD 0.76 Å，表位接触保持 87.1%，氢键 9.2，盐桥 3.9。折叠 RMSD 是结合蛋白内部 Cα，不是复合物平移。未写入 `md_summary.csv` 的体系不出现在这两块字里。

---

## 文件

| 图 | PNG | PDF |
| --- | --- | --- |
| 主图 0 | `docs/figures/main_fig0_pipeline_architecture.png` | `docs/figures/main_fig0_pipeline_architecture.pdf` |
| 主图 1 | `docs/figures/main_fig1_evolution_ingenuity.png` | `docs/figures/main_fig1_evolution_ingenuity.pdf` |
| 主图 2 | `docs/figures/main_fig2_hero_atomic_binding.png` | `docs/figures/main_fig2_hero_atomic_binding.pdf` |
| 主图 3 | `docs/figures/main_fig3_peak_valley_map.png` | `docs/figures/main_fig3_peak_valley_map.pdf` |
| 补图 1 | `docs/figures/supplementary/supp_fig1_target_pdb_rationale.png` | `docs/figures/supplementary/supp_fig1_target_pdb_rationale.pdf` |
| 补图 2 | `docs/figures/supplementary/supp_fig2_four_model_landscape.png` | `docs/figures/supplementary/supp_fig2_four_model_landscape.pdf` |
| 补图 3 | `docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png` | `docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.pdf` |
| 补图 4 | `docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png` | `docs/figures/supplementary/supp_fig4_literature_gates_and_repro.pdf` |
| 补图 5 | `docs/figures/supplementary/supp_fig5_9xea_and_c42.png` | `docs/figures/supplementary/supp_fig5_9xea_and_c42.pdf` |
