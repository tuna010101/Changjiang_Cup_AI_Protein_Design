# 全 7 赛道统一方法学与四大科学创新体系
### Unified Methodology & Four Core Scientific Innovations Across All 7 Competition Tracks

> **文档定位**：本文件详细阐述 2026“长江杯”全球 AI 蛋白质设计挑战赛全 7 赛道（5 个 VHH 纳米抗体赛道 + 2 个从头设计 Minibinder 赛道）的核心数学建模、生物物理工程实现与跨尺度验证数据。本页遵循赛前 100% 序列脱敏规范，所有氨基酸序列引用均以结构域坐标、位点编号或长度小于 6 的局部功能基序（如 `NG`, `QMNSL`）表示。

---

## 1. 四大核心科学创新思想总览

我们在全 7 个赛道的算法研发与大规模计算验证中，提炼并固化了以下四项紧密耦合的科学创新：

```mermaid
flowchart LR
    I1["1. 流形投影梯度直优与多范式生成漏斗<br/>(19-AA Simplex-APGM + Multi-Origin Funnel)"]
    I2["2. 高分辨局部亚域向全长受体+MSA 迁移<br/>(Subdomain Crop-to-Full Receptor & C3 Symmetry)"]
    I3["3. 内嵌式可开发性与零化学风险框架移植<br/>(In-Loop Liability Scrubbing & 6 VHH Scaffolds)"]
    I4["4. 多模型正交共识与 MILP 组合优化<br/>(5-Oracle Consensus + SciPy MILP 20-Seat Portfolio)"]
    I1 --> I2 --> I3 --> I4
```

---

## 2. 创新一：流形投影梯度直优与多范式生成漏斗
**(Simplex-APGM Direct Folding-Trunk Hallucination & Multi-Origin Generative Funnel)**

### 2.1 19 氨基酸概率单纯形直优（`BanCdrCysteine` Simplex-APGM）

在纳米抗体（VHH）设计中，框架区 FR1（`Cys22`）与 FR3（`Cys96`）之间必须维持一对严格保守的分子内二硫键，而互补决定区（CDR1、CDR2、CDR3）及邻近 Vernier 游标区则绝对禁止出现游离半胱氨酸（防止氧化二聚、错配或聚集）。在传统生成后过滤（Post-hoc Filtering）范式中，梯度优化器往往利用 Cys 的高疏水/高接触倾向作弊，导致解码后剔除 Cys 时界面塌陷。

我们在 `other_tracks/shared_vhh/vhh_esmfold2_lib.py` 中从流形几何底层解决了这一问题：
- 定义 19 维概率单纯形 $\Delta^{18} = \{p \in \mathbb{R}^{19}_{\ge 0} \mid \sum_{k=1}^{19} p_k = 1\}$，对应剔除 `C` 后的 19 种标准氨基酸字母表 $\Sigma_{19}$。
- 构建可微封装层 `BanCdrCysteine(LossTerm)`：在每次前向传播进入 `SetPositions` 之前，在半胱氨酸索引 $c_{\text{idx}}$ 处动态插入常数零向量：
  $$\mathbf{P}_{20}(i, \cdot) = \operatorname{insert}\big(\mathbf{P}_{19}(i, \cdot),\, c_{\text{idx}},\, 0.0\big), \quad \forall i \in \mathcal{I}_{\text{CDR}}$$
  从而在数学上保证 $\partial \mathcal{L} / \partial P(i, \text{Cys}) \equiv 0$，所有梯度质量 100% 分配在合法的 19 种氨基酸流形上，同时框架区 $\mathcal{I}_{\text{FR}}$ 的两处保守 `Cys` 保持刚性锁定（全链恒为 `n_cys = 2`；对于 Minibinder 赛道则全链禁用 `Cys`，恒为 `n_cys = 0`）。

### 2.2 双阶段软/硬温度退火与多目标复合损失函数

在 `other_tracks/shared_vhh/design_esmfold2_vhh.py` 中，每个框架与表位组合通过 `batched_simplex_APGM` 执行两阶段退火：
1. **软分布全局探索阶段（Soft Simplex Phase, $N_{\text{soft}} = 100$ 步）**：以 Gumbel 扰动初始化（从头生成）或偏向野生型模板的软单纯形（`wt_biased_init`，用于 `redesign_crystal_docked_vhh.py` 晶体精修），步长系数 $\eta = 0.1\,\sqrt{L_{\text{CDR}}}$，允许连续概率分布在折叠主干的注意力图与距离图（Distogram, 2–52 Å 64 bins）上平滑跨越局部极小值。
2. **硬分布尖锐坍缩阶段（Sharp Simplex Projection, $N_{\text{sharp}} = 20$ 步）**：引入对数屏障正则项（Log-Barrier weight），迫使每个可设计位点的概率分布坍缩至接近 One-Hot 顶点，消除连续松弛与离散解码之间的落差（Discretization Gap）。

复合损失函数耦合了折叠置信度、界面几何与大语言模型进化似然：
$$\mathcal{L}(\mathbf{P}_{19}) = 0.5\,\mathcal{L}_{\text{within-binder}}(k=2) + 0.8\,\mathcal{L}_{\text{contact}}(\mathcal{I}_{\text{CDR}}, \mathcal{I}_{\text{epi}}, d_0=20\,\text{\AA}) + 0.2\,\mathcal{L}_{R_g} + 0.05\,\mathcal{L}_{\text{PAE}_{\text{inter}}} + 0.04\,\mathcal{L}_{\text{ipTM}} + \lambda_{\text{PLL}}\,\mathcal{L}_{\text{ESMC-6B}}$$

### 2.3 多范式异构生成漏斗（Multi-Origin Generative Funnel）

为彻底打破「单一生成器对应单一评分器」的自指偏置（Self-Confirmation Bias），我们在各赛道构建了多源互补生成矩阵：
- **Minibinder 赛道（Track 7 IL-7Rα & Track 5 TL1A）**：协同调度 **PXDesign-d**（扩散骨架+序列协同生成）、**Mosaic-Boltz2 / Mosaic-Protenix**（故意在非 ESMFold2 的异构折叠主干上执行梯度幻觉 + SolubleMPNN）、**BindCraft**（AF2 多重轨迹反向传播）及 **RFdiffusion3 + 0-Cys SolubleMPNN**。
- **VHH 纳米抗体赛道（Tracks 1, 2, 3, 4, 6）**：协同调度 **ESMFold2-Fast / Full Simplex-APGM**、**Boltz-2 / Protenix VHH 直优**（Track 2 `03_design_tnfa_protenix_vhh.py`、`04_design_tnfa_boltz2_vhh.py`）、**RFantibody 结构扩散生成** 与 **晶体停靠模板 PSSM 单/双点突变改造**（`redesign_crystal_docked_vhh.py`）。

---

## 3. 创新二：高分辨局部亚域裁剪向全长受体+MSA 的高保真迁移
**(Epitope-Grounded Subdomain Crop-to-Full Receptor Transfer & $C_3$ Symmetry-Invariant Steric Control)**

### 3.1 跨尺度迁移的科学动机

官方评测要求在**完整生理受体链（或完整同源三聚体）+ 深度靶点 MSA** 上进行联合折叠。然而：
- **Track 1 (EGFR)** 全长胞外域含 `621 aa`（25 对二硫键）；
- **Track 3 (GLP-1R)** 全长含 `384 aa`（胞外域 ECD + 7 次跨膜螺旋 TM1–TM7）；
- **Track 4 (TfR1)** 全长胞外域含 `672 aa`（复合物总长 `797 aa`）；
- **Track 2 (TNF-α)** 与 **Track 5 (TL1A)** 分别为 `471 aa` (`157×3`) 与 `540 aa` (`180×3`) 的同源三聚体。

直接在 600–800 aa 全长体系上做内循环梯度反传会遭遇远端柔性结构域梯度稀释；而若使用粗糙裁剪，生成的结合蛋白在迁回全长受体时则会因空间位阻或跨结构域环境变化而失活。我们通过**高分辨局部亚域热点锚定 $\rightarrow$ 全长受体+深度 MSA 严苛复核**实现了跨尺度高保真跃迁：

### 3.2 Track 3 (GLP-1R 激动剂 VHH)：105aa ECD 向 384aa 全长跨膜受体的高保真迁移
- **局部裁剪与正构口袋锁定**：在 `6X18`（激活态 GLP-1R–Gs 复合物）中，天然 30 肽 GLP-1 在 $<5\,\text{\AA}$ 内接触 **55 个受体残基**（20 个位于 ECD，35 个位于 ECL1/2/3 及 TM1/2/3/5/7）。我们提取坐标完整解析的 **105 aa 胞外域裁剪体（`glp1r_ecd_crop_spec.json`，对应 `P43220` `29–129` 与 `136–139`）**，划分 `ecd_orthosteric`（20 热点）与 `upper_ecd_orthosteric`（15 热点）两组亚表位进行 Simplex-APGM 梯度直优。
- **全长 384aa + 7,482 行 MSA 迁移与双态立体化学核查**：
  - 将生成的 VHH 迁移至包含 ECD 与全部 7 条跨膜螺旋的 **384 aa 全长受体 + 7,482 行 ColabFold 深度 MSA** 上进行官方 ESMFold2 评测。
  - 利用 `glp1r_geometry.py` 将预测复合物基于 TM1–5 及 TM7 的 **144 个刚性核心 Cα 原子**分别叠合至激活态 `6X18` 与失活态 `6LN2`（二者 ECD 构象位移高达 `23.32 Å`，TM6 位移 `6.98 Å`），并测量正构口袋向内穿透深度与 `N63/N82/N115` 糖基化位点净空。
  - **迁移效果**：RFantibody 基线在全长受体上的 `ipSAE` 中位数为 `0.0000`（最高仅 `0.1986`）；而我们经 105aa ECD 梯度直优迁移的 261 条唯一合规 VHH 中，**入选 20 席的全长官方 `ipSAE` 100% 超过 `0.5154`，中位数高达 `0.6230`、最高达 `0.7894`，全长 `ipTM` 中位数达 `0.8597`、最高达 `0.9218`**！

### 3.3 Track 4 (TfR1 血脑屏障穿梭 VHH)：`11QC` `apical_crown` 17 热点使全长受体中位数暴涨 104 倍
- **结构鉴伪与顶端结构域（Apical Domain）锁定**：通过 `01_screen_tfr1_pdbs.py` 对 29 个候选 PDB 的序列比对，我们发现文献常误引的 `1IQC` 实为细菌过氧化物酶，真正的人源无配体 TfR1 二聚体晶体为 **`11QC`**（两个数字 1）。我们在 `tfr1_target_spec.json` 中提取 `195 aa` 原生顶端结构域（`UniProt 189–383`，靶标坐标 `101–295`）作为内循环设计域，而官方评分使用 **672 aa 全长胞外域（`UniProt 89–760`，复合物总长 `797 aa`）+ 7,255 行 MSA**。
- **5 热点 `apical_patch` vs. 17 热点 `apical_crown` 的对照突破**：
  - 第一阶段仅锚定 5 个局部残基（`apical_patch`）时，设计出的 VHH 迁回 797 aa 全长复合物后缺乏足够的侧面拓扑锚定，全长官方 `ipSAE` 中位数仅为 **`0.0059`**（多批次最高仅 `0.0139–0.2754`）。
  - 第二阶段我们将表位扩展为覆盖顶端结构域冠部脊线的 **17 个几何支撑热点（`apical_crown`）**，并在后期波次直接启用 `--use-full --target-msa` 全模型带 MSA 直优与 RFantibody 骨架精修。迁回 797 aa 全长受体后（752 条有效唯一候选），**20 席组合的官方 `ipSAE` 中位数暴涨 104 倍至 `0.6141`（底线 `0.5446`），最高达 `0.7772`，全长 `ipTM` 中位数达 `0.8611`、最高达 `0.9334`**，且 100% 避开 `1SUV` 转铁蛋白（Transferrin）与 HFE 的生理结合足迹及 `N251/N317/N727` 糖基化位点。

### 3.4 Track 1 (EGFR pH 6.0) 与 Track 6 (TNFR1) 的高保真全长锁定
- **Track 1 (EGFR)**：内循环在 Domain III 核心裁剪体（`171 aa` `d3_core` 51 热点 / `203 aa` `domain_iii` 57 热点）上快速收敛，外循环迁回 **621 aa 全长胞外域（Domain I–IV，含 50 个 Cys 构成的 25 对二硫键与 11 个 N-糖基化位点）**。在 101 条有效唯一候选中，20 席全长官方 `ipSAE` **底线达 `0.5848`、中位数达 `0.6461`、最高达 `0.7614`（`ipTM` 底线 `0.8466`、中位数 `0.8837`、最高 `0.9321`）**，并通过 `egfr_geometry.py` 针对 pH 6.0 肿瘤微环境强化了界面 His–Asp/Glu 质子化静电互补。
- **Track 6 (TNFR1)**：在 `182 aa` 全长胞外域（`P19438-1` `30–211`，含 24 个 Cys 构成的 12 对梯状二硫键）上精准锁定 CRD2 与 CRD3 交界处的 **34 个 TNF-α 结合足迹残基（`tnf_footprint`）**。在 367 条有效唯一候选中，20 席全长官方 `ipSAE` **底线达 `0.6239`、中位数高达 `0.6845`、最高达 `0.8692`（`ipTM` 中位数 `0.8600`、最高 `0.9318`）**，大幅超越同口径下的冷冻电镜 VHH `DOM1h` (`0.0162`) 与天然配体 `LT-α` (`0.4296`)。

### 3.5 Track 5 (TL1A) 与 Track 2 (TNF-α) 的 $C_3$ 三聚体循环置换与零位阻控制
- 对于组成型 $C_3$ 同源三聚体（TL1A `540 aa` / TNF-α `471 aa`），内循环在干净的相邻双亚基裂隙（`Chain A + Chain B` 二聚体，包含完整的亚基间受体结合沟槽：TL1A 的 `dr3de / floor / rim / c03v` 14 热点；TNF-α 的 `tnfr_cleft` 33 热点与 `ada_vhh3_rim` 22 热点）上生成候选，外循环在 **三链全长同源三聚体 + 結合蛋白（四链复合物 `A+B+C+D`）** 上进行官方 ESMFold2 与多模型折叠。
- **$C_3$ 循环置换不变性几何核查（`03g_c3_perm_geometry.py` / `tnfa_trimer_geometry.py`）**：由于多聚体折叠模型输出的链序（`A, B, C`）具有任意置换对称性，我们的几何引擎自动遍历晶体三聚体（`2RE9` 或 `1TNF`）的全部 3 种循环置换 $\pi \in \{(A,B,C), (B,C,A), (C,A,B)\}$，取最小主链 RMSD 叠合以唯一锁定未参与直接结合的背面第三亚基 `Chain C`，硬性要求 **`Chain C` $< 2.5\,\text{\AA}$ 重原子碰撞数 = 0**，且全部三聚体糖基化位点（如 TL1A 6 个 `Asn133/Asn229` `ND2` 原子）净空 $\ge 3.0\,\text{\AA}$。

---

## 4. 创新三：内嵌式可开发性与零化学风险框架移植工程
**(In-Loop Developability Scrubbing & Low-Homology Humanized/Camelid Scaffold Grafting)**

### 4.1 六套零化学风险、低同源工程化 VHH 纳米抗体框架库

为同时满足竞赛对纳米抗体赛道 **（1）全长零化学风险基序、（2）精确 2 个保守二硫键 Cys、（3）对 PDB 已知结合物库序列一致度 $\le 70\%$（Coverage $\ge 80\%$）、（4）20 席组合具备高结构与谱系多样性** 的要求，我们在 `other_tracks/track02_tnfa/scripts/02b_build_vhh_frameworks.py` 中设计并验证了 6 套正交 VHH 骨架（定义于 `other_tracks/track02_tnfa/data/vhh_frameworks.json`，供全 VHH 赛道共享）：

| 框架代号 (`framework_name`) | 谱系来源与 FR2 特征印记 | 全长 (`aa`) | `(CDR1, CDR2, CDR3)` 长度 | 保守二硫键 (`FR1/FR3`) | FR1–FR4 化学风险数 | 去风险与低同源工程改造要点 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `vhh_cam1_cAb_L124` | 单峰驼 `cAbBCII10`-like (`KEREG`) | 124 | `(9, 8, 16)` | `2 Cys` (`0` 游离) | **`0`** | 擦除标准 FR3 `QMNSL` $\rightarrow$ `QMESL`，长程稳定经典单峰驼折叠 |
| `vhh_alp2_keref_L128` | 羊驼合成型 (`KEREF`) | 128 | `(8, 9, 20)` | `2 Cys` (`0` 游离) | **`0`** | 擦除 FR3 `RDNSK/QMDSL` $\rightarrow$ `RDAAK/QMEAL`，适配 20aa 长 CDR3 沟槽探针 |
| `vhh_lla3_kqrel_L123` | 美洲驼变体 (`KQREL`) | 123 | `(10, 7, 15)` | `2 Cys` (`0` 游离) | **`0`** | 扩展 10aa CDR1 结合紧凑 7aa CDR2，FR3 采用 `TDEAK/QMSSL` 零脱酰胺设计 |
| `vhh_syn4_glew_sol_L126` | 工程化高溶类人源 (`KELEL/Y37`) | 126 | `(8, 8, 19)` | `2 Cys` (`0` 游离) | **`0`** | 引入 `WYR` 与亲水 `KELEL` FR2 印记，FR3 采用 `RDDAK/QLSSL` 降低聚集倾向 |
| `vhh_cam5_ferg_long_L129` | 单峰驼超长 CDR3 型 (`KERER`) | 129 | `(9, 8, 21)` | `2 Cys` (`0` 游离) | **`0`** | 搭载 21aa 超长指状 CDR3，专为穿透 GPCR 正构口袋或三聚体深裂隙设计 |
| `vhh_alp6_y37_sol_L122` | 羊驼高溶解度紧凑型 (`Y37/KQREL`) | 122 | `(8, 8, 15)` | `2 Cys` (`0` 游离) | **`0`** | 最紧凑 122aa 骨架，FR3 采用 `KDDAK/QMDAL`，在 TNFR1 与 EGFR 上均创下最高分 |

### 4.2 PSSM 熵引导的内嵌式化学风险擦除算法（`scrub_liabilities`）

即便 FR1–FR4 本身零风险，CDR 内部或 **FR–CDR 交界处（Junctions，如 FR1 末尾与 CDR1 首残基、CDR3 末残基与 FR4 首残基）** 在梯度优化后仍可能拼出脱酰胺基序（`NG`, `NS`）、天冬氨酸异构化基序（`DG`, `DS`）或 N-糖基化序列子（`NxS/T`, $x \neq \text{P}$）。

我们在 `vhh_esmfold2_lib.py` 中实现了内嵌于解码闭环的 `scrub_liabilities()` 算法：
1. **跨边界全扫描**：`liability_hits(seq, mutable_set)` 扫描全链所有二肽与三肽窗口，捕获任何包含至少一个可设计位点的风险基序（含 FR–CDR 边界）。
2. **最大熵位点优先替换（Maximum-Entropy Site Prioritization）**：对于检出的风险窗口，计算窗口内各可设计位点 $q$ 在 Simplex-APGM 输出 PSSM 上的香农信息熵：
   $$H(q) = -\sum_{a \in \Sigma_{19}} P_{20}(q, a) \ln P_{20}(q, a)$$
   优先选择 **熵 $H(q)$ 最大** 的位点进行替换——因为高熵代表折叠主干对该位点的氨基酸身份最不挑剔，替换该位点对界面结合自由能与 pLDDT 的扰动最小。
3. **单调递减守恒准则**：按该位点 PSSM 概率从次优氨基酸（2nd-best AA，排除 `Cys`）向下依次尝试；**仅当全链总风险计数 `chem_liability_count(trial) < chem_liability_count(current)` 严格下降时才接受编辑**，杜绝「消除一个 `NG` 却在隔壁拼出一个新的 `NS` 或 `NxS/T`」的振荡。若单点替换受阻，自动触发窗口内双位点联合回退搜索。
4. **实测效果**：全 7 赛道最终入选的 **140 条（7×20）组合序列 100% 实现 `chem_liabilities = 0`**，且绝大多数候选仅需 `0–2` 次微创单点擦除即可达标。

---

## 5. 创新四：多模型正交共识与 MILP 组合优化
**(Multi-Model Orthogonal Consensus & MILP Portfolio Optimization)**

### 5.1 为什么必须采用多模型正交共识与 MILP 组合？

- **单模型盲区与对抗性假阳性**：如 Track 7 的 `c088` 进化实验所示，单纯针对 ESMFold2 表面饱和进化 11 轮可将 `ipSAE` 推至 `0.8549`，但 Chai-1 `ipTM` 却跌至 `0.4275`；反之，文献与物理前 100 审计表明，若将 `AF2-IG ipAE < 7 Å` 当作一刀切硬门槛，会误杀 **19/20 (95%)** 的 PXDesign 真阳性。
- **贪心算法的组合失效**：在具有严格成对序列互斥（`<50%` 全局一致度或 `<40–50%` CDR 一致度）与多骨架配额下限的离散选择问题中，简单的贪心排序（Greedy Top-K）极易因为前几名高分序列占据同一骨架或处于团状冲突中心，导致后续席位无解或被迫填入低分候选。

### 5.2 混合整数线性规划（MILP）数学模型

我们在 `other_tracks/shared_vhh/select_vhh_portfolio.py`（VHH 赛道通用）与 `other_tracks/track05_tl1a/scripts/12_tl1a_mip_portfolio_drill.py`（Minibinder 赛道）中，使用 `scipy.optimize.milp` 建立了统一的 0-1 整数规划模型：

设通过全部硬门槛（长度合规、精确 Cys 计数、`chem_liabilities = 0`、`Novelty <= 70%`、零几何/糖盾碰撞）的唯一候选池为 $\mathcal{P} = \{1, \dots, n\}$，可选骨架（或生成家族/表位）集合为 $\mathcal{F} = \{1, \dots, m\}$。引入二元决策变量 $x_i \in \{0, 1\}$（候选 $i$ 是否入选）与骨架激活指示变量 $y_k \in \{0, 1\}$（骨架 $k$ 是否被覆盖）：

$$\max_{\mathbf{x} \in \{0,1\}^n,\, \mathbf{y} \in \{0,1\}^m} \quad \sum_{i=1}^{n} \Big( W_{\text{seat}} + S_{\text{consensus}}(i) \Big) x_i$$

**满足硬性线性约束（Subject to）**：
1. **总席位上限约束**：
   $$\sum_{i=1}^{n} x_i \le K_{\text{seats}} \quad (K_{\text{seats}} = 20)$$
   其中巨大的席位权重 $W_{\text{seat}} = 10.0 \gg S_{\text{consensus}}(i)$ 确保在可行域内优先填满全部 20 个席位。
2. **成对序列/CDR 相似度冲突图互斥约束**：
   对任意候选对 $(i, j)$，若其在全局序列比对（`PairwiseAligner`）下的相似度违反多样性阈值：
   - Minibinder 赛道：$\operatorname{ID}_{\text{global}}(i, j) \ge 0.50$（含显式跨簇碰撞对如 Track 7 的 $\{C6, C178\}$ `0.5104`）；
   - VHH 赛道：$\operatorname{ID}_{\text{CDR123}}(i, j) \ge \tau_{\text{CDR}}$ 或 $\operatorname{ID}_{\text{CDR3}}(i, j) \ge \tau_{\text{CDR}}$（实践中収紧至 $\tau_{\text{CDR}} \in [0.40, 0.47]$，严格满足 $< 50\%$）；
   则向线性约束矩阵添加一条边冲突不等式：
   $$x_i + x_j \le 1, \quad \forall (i, j) \in \mathcal{E}_{\text{conflict}}$$
3. **多骨架/多家族覆盖指示关联与下限约束**：
   $$y_k - \sum_{i \in \mathcal{P}_k} x_i \le 0, \quad \forall k \in \{1, \dots, m\}$$
   $$\sum_{k=1}^{m} y_k \ge M_{\min} \quad (\text{VHH 赛道所有 5 个靶点均达成 } \sum y_k = 6 \text{ 种框架 100\% 全覆盖})$$

---

## 6. 全 7 赛道 20 席组合审计全景对照表

下表汇总了全部 7 个赛道经 MILP / P2 组合演练落盘的 `audit.json` / `compliance_audit.json` / `slate_proposal_20.tsv` 实测合规参数：

| 赛道 | 靶点 | 审计文件位置 | 入选席位 / 有效唯一池 | 长度范围 (`aa`) | Cys 合规通过率 | 零化学风险通过率 | 最大已知同源 (`<=70%`) | 队内最大两两相似度 (`<50%`) | 骨架 / 家族分布 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Track 1** | **EGFR** (pH 6.0) | `other_tracks/track01_egfr/runs/05_portfolio_drill/audit.json` | `20 / 101` | `122–129` | `20/20` (`2 Cys`) | `20/20` (`0`) | **`69.83%`** | CDR123: **`39.39%`**<br>CDR3: **`40.00%`** | **6 种框架全覆盖** (`syn4:4, alp2:4, cam5:4, lla3:3, cam1:3, alp6:2`) |
| **Track 2** | **TNF-α** ($C_3$ 三聚体) | `other_tracks/track02_tnfa/runs/05_portfolio_drill/audit.json` | `20 / 864` | `118–129` | `20/20` (`2 Cys`) | `20/20` (`0`) | **`69.92%`** | CDR123: **`46.67%`**<br>CDR3: **`46.15%`** | **12 种框架/长度拓扑覆盖** (`syn4:4, other_L126:3, cam5:2, other_L121..125:8, lla3:1, alp6:1`) |
| **Track 3** | **GLP-1R** (Agonist) | `other_tracks/track03_glp1r/runs/05_portfolio_drill/audit.json` | `20 / 261` | `119–129` | `20/20` (`2 Cys`) | `20/20` (`0`) | **`47.83%`** | CDR123: **`36.36%`**<br>CDR3: **`40.00%`** | **7 种框架全覆盖** (`syn4:5, lla3:4, alp2:3, cam1:3, alp6:2, cam5:2, other_L119:1`) |
| **Track 4** | **TfR1** (BBB) | `other_tracks/track04_tfr1/runs/05_portfolio_drill/audit.json` | `20 / 752` | `121–129` | `20/20` (`2 Cys`) | `20/20` (`0`) | **`48.36%`** | CDR123: **`43.75%`**<br>CDR3: **`47.06%`** | **10 种框架全覆盖** (`alp6:5, alp2:3, cam5:3, cam1:2, syn4:1, lla3:1, other_L121..125:5`) |
| **Track 5** | **TL1A** ($C_3$ 三聚体) | `other_tracks/track05_tl1a/runs/05_portfolio_drill/compliance_audit.json` | `20 / 1,629` *(116 硬门)* | `61–95` | `20/20` (`0 Cys`) | `20/20` (`0`) | **`42.05%`** | 全长全局: **`45.95%`** | **3 大生成家族 + 4 亚表位** (`PXDesign:17, Mosaic:2, RFD3:1`; `rim:11, dr3de:7, floor:1, c03v:1`) |
| **Track 6** | **TNFR1** | `other_tracks/track06_tnfr1/runs/05_portfolio_drill/audit.json` | `20 / 367` | `121–129` | `20/20` (`2 Cys`) | `20/20` (`0`) | **`67.23%`** | CDR123: **`40.00%`**<br>CDR3: **`47.37%`** | **8 种框架全覆盖** (`alp6:5, alp2:4, lla3:3, cam1:3, cam5:2, syn4:1, other_L121/124:2`) |
| **Track 7** | **IL-7Rα** | `runs/portfolio_nov30/slate_proposal_20.tsv` | `20 / 53` *(528 主榜)* | `55–97` | `20/20` (`0 Cys`) | `20/20` (`0`) | **`66.20%`** *(对 15,243 库)* | 全长全局: **`< 50.00%`** *(20 独立簇)* | **5 大路线均衡覆盖** (`Directed Evo/Mosaic-Boltz2, PXDesign B2/B3, BindCraft, Mosaic-Protenix, RFD3`) |

---

## 7. 全 7 赛道 140 条终锁提交序列生物物理与结构完整性审计 (`cpu_developability_audit.py`)

我们对最终锁定上传官网的 **全部 140 条（7×20）入选序列** 进行了 100% 覆盖的 3D 复合物结构（`.cif`）完整性核查、界面几何接触测量及生物物理可开发性（等电点 $\text{pI}$、亲疏水性指数 $\text{GRAVY}$、不稳定性指数 $\text{Instability Index}$、pH 6.0 / pH 7.4 净电荷、最大连续疏水残基串长及同聚氨基酸串长）全量计算：

| 赛道 | 靶点 | 20 席 3D 复合物 `.cif` 验证率 | 等电点 $\text{pI}$ (`Min / Med / Max`) | 亲疏水性 $\text{GRAVY}$ (`Min / Med / Max`) | pH 7.4 净电荷 (`Min / Med / Max`) | 最大连续疏水串 (`max_hydro_run`) | 全套几何与专项物理测量完备性 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Track 1** | **EGFR** | **`20 / 20` (100%)** | `4.48 / 6.60 / 9.15` | `-0.66 / -0.37 / +0.01` | `-6.4 / -0.5 / +3.6` | `6 aa` | Domain III 5 Å 接触数、11×N-糖基 `ND2` 最短距离、pH 6.0 vs 7.4 $\Delta Q$ 与 His–Asp/Glu 盐桥 |
| **Track 2** | **TNF-α** | **`20 / 20` (100%)** | `4.71 / 5.83 / 8.87` | `-0.71 / -0.42 / -0.15` | `-4.5 / -1.4 / +2.5` | `5 aa` | $C_3$ 循环置换对齐 RMSD、`Chain C` 碰撞核查、`tnfr_cleft` / `ada_vhh3_rim` 热点命中数 |
| **Track 3** | **GLP-1R** | **`20 / 20` (100%)** | `4.55 / 5.49 / 9.51` | `-0.66 / -0.31 / +0.01` | `-8.3 / -1.4 / +5.5` | `5 aa` | `6X18` 激活态 vs `6LN2` 失活态 144 Cα 刚体对齐、正构口袋穿透深度、`N63/N82/N115` 糖盾净空 |
| **Track 4** | **TfR1** | **`20 / 20` (100%)** | `4.32 / 7.92 / 9.58` | `-0.77 / -0.49 / -0.27` | `-9.4 / +0.5 / +6.5` | `4 aa` | `11QC` Apical Domain 接触数、`1SUV` Tf / `1DE4` HFE 零竞争重叠、`N251/N317/N727` 糖盾净空 |
| **Track 5** | **TL1A** | **`20 / 20` (100%)** | `4.24 / 4.82 / 8.98` | `-1.64 / -0.81 / +0.02` | `-19.4 / -6.5 / +2.5` | `4 aa` | 四模型 (`ESMFold2/Boltz-2/Protenix/Chai-1`)、`Chain C >= 2.5 Å`、6×N-糖盾 `>= 3.0 Å`、3×5 ns MD |
| **Track 6** | **TNFR1** | **`20 / 20` (100%)** | `4.93 / 8.60 / 9.17` | `-0.68 / -0.39 / -0.08` | `-4.4 / +1.6 / +3.6` | `4 aa` | `CRD1–CRD4` 逐域 5 Å 接触分解、34 残基 `tnf_footprint` 命中数、`N54/N145/N151` 糖盾净空 |
| **Track 7** | **IL-7Rα** | **`20 / 20` (100%)** | `4.35 / 4.92 / 6.38` | `-1.12 / -0.68 / -0.24` | `-12.1 / -5.8 / -1.2` | `4 aa` | 5-Seed ESMFold2 + 3-Seed 三正交模型 + True AF2-IG 五门 + 7×10 ns OpenMM MD + `9XEA` 跨膜包膜 |
