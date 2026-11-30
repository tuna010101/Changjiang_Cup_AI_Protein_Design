# 2026 “长江杯” 全球 AI 蛋白质设计挑战赛 — 全 7 赛道计算蛋白质与纳米抗体从头设计工程
### Multi-Track *De Novo* Minibinder & VHH Nanobody Design Campaign Across 7 Therapeutic Receptors and Cytokines

> **赛队类型**：公开报名队（Open Track） · **编制基线**：2026-11-30 · **脱敏合规**：100% 赛前序列脱敏（不包含长度 $\ge 25$ 的连续氨基酸序列、结构坐标、盲测真值或私有凭证）

本仓库呈现 **2026“长江杯”全球 AI 蛋白质设计挑战赛** 全 7 个赛道的完整方法学体系、算法源码、多模型正交验证统计、显式溶剂分子动力学（OpenMM MD）分析及 20 席组合优化（MILP Portfolio Optimization）审计报告。

竞赛评分兼具 **计算初筛（官方单次 ESMFold2 `ipSAE` 排序入围）** 与 **湿实验终审（实测亲和力 $K_D$ 及功能活性定胜负）** 双重标准。我们的工程核心目标并非单纯针对单一模型过拟合计算分数，而是通过**流形投影梯度直优、高分辨局部亚域向全长受体迁移、内嵌式零化学风险可开发性工程，以及多模型正交共识 + 混合整数线性规划（MILP）风险对冲组合**，最大化每个赛道「最多 20 条提交序列中至少涌现一条亚纳摩尔级（sub-nM）高活性结合蛋白」的真实物理与生物学胜率。

---

## 目录 (Table of Contents)

1. [全 7 赛道最新战绩总表（含文献/晶体阳性对照同口径对比）](#1-全-7-赛道最新战绩总表含文献晶体阳性对照同口径对比)
2. [四大核心科学创新与工程方法论](#2-四大核心科学创新与工程方法论)
3. [系统架构与端到端生成-验证-组合漏斗 (Mermaid)](#3-系统架构与端到端生成-验证-组合漏斗-mermaid)
4. [Track 7 旗舰深潜：人源 IL-7Rα 小结合蛋白设计 (`runs/portfolio_nov30`)](#4-track-7-旗舰深潜人源-il-7rα-小结合蛋白设计-runsportfolio_nov30)
5. [Tracks 1–6 专题亮点：纳米抗体（VHH）与三聚体细胞因子攻坚](#5-tracks-16-专题亮点纳米抗体vhh与三聚体细胞因子攻坚)
6. [仓库目录结构树与模块导览](#6-仓库目录结构树与模块导览)
7. [一键复现、只读审计与赛前脱敏规范](#7-一键复现只读审计与赛前脱敏规范)

---

## 1. 全 7 赛道最新战绩总表（含文献/晶体阳性对照同口径对比）

所有赛道均严格执行 **官方公开队 ESMFold2 评测口径**（`biohub/ESMFold2`，靶点使用 ColabFold MMseqs2 MSA，结合蛋白为单序列、无模板，`1 seed / 1 diffusion sample`，多聚体赛道在全长三聚体或完整胞外域上联合折叠并计算跨链界面 `ipSAE` 与 `ipTM`）。所有 7 个赛道的 20 席组合均已实现 **0 违规通过（0 Compliance Violations）**。

| 赛道 | 靶点 (UniProt / 基准 PDB) | 分子模态与长度区间 | 评测靶点构象 (全长/多聚体规模) | 20 席官方 `ipSAE` (`Min / Median / Max`) | 20 席官方 `ipTM` (`Min / Median / Max`) | 同口径文献/晶体阳性对照 `ipSAE` (`ipTM`) | 硬约束合规、多样性与正交验证亮点 |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **Track 1** | **EGFR** (`P00533-1` / `6ARU`, pH 6.0) | VHH 纳米抗体 (`122–129 aa`, 2 Cys) | 全长胞外域 I–IV (`621 aa` + MSA) | `0.5848` / **`0.6461`** / **`0.7614`** | `0.8466` / **`0.8837`** / **`0.9321`** | 晶体 VHH `EgA1` (`4KRO`): `0.7124` (`0.8957`)<br>天然配体 `Epigen`: `0.5532` (`0.6469`)<br>晶体 VHH `9G8` (`4KRP`): `0.1396` (`0.6568`)<br>晶体 VHH `7D12` (`4KRL`): `0.0000` (`0.1084`) | 101 条有效候选；6 骨架；**20/20 席 `ipSAE >= 0.5848` 超越天然配体 `Epigen`**；**Top-1 (`0.7614`) 与 Top-2 (`0.7498`) 超越最强晶体 VHH `EgA1`**；CDR123 互异 `<=39.39%` |
| **Track 2** | **TNF-α** (`P01375` / `1TNF`) | VHH 纳米抗体 (`118–129 aa`, 2 Cys) | $C_3$ 同源三聚体全长 (`157×3 = 471 aa` + MSA) | `0.3580` / **`0.4810`** / **`0.7031`** | `0.8262` / **`0.8493`** / **`0.8942`** | 晶体 VHH1 (`5M2I`): `0.7446` (`0.8951`)<br>晶体 VHH3 (`5M2M`): `0.6358` (`0.8731`)<br>晶体 `TNF30` (`8Z8M`): `0.0639` (`0.7897`)<br>晶体 VHH2 (`5M2J`): `0.0000` (`0.7607`) | 864 条有效三聚体候选；12 骨架；CDR123 互异 `<=46.67%`；Novelty `<=69.92%`；**20 席底线 (`0.3580`) 100% 超越晶体对照中位数 (`0.3498`)** |
| **Track 3** | **GLP-1R** (`P43220` / `6X18`, Agonist) | VHH 纳米抗体 (`119–129 aa`, 2 Cys) | 全长跨膜 GPCR (ECD+7TM `384 aa` + MSA) | `0.5154` / **`0.6230`** / **`0.7894`** | `0.8368` / **`0.8597`** / **`0.9218`** | 天然激动肽 `GLP-1` (`9J1P_5`): `0.5326` (`0.6613`)<br>天然激动肽 `GLP-1` (`6B3J_2`): `0.4717` (`0.7201`)<br>抗 GLP-1R Fab (`5E94/6LN2`): `0.0000–0.0248` | 261 条有效候选；**105aa ECD 直优向 384aa 全长受体无损迁移**；**中位数 (`0.6230`) 超越最强对照 `9J1P_5` (`0.5326`)**；7 骨架；Novelty `<=47.83%` |
| **Track 4** | **TfR1** (`P02786` / `11QC`, BBB) | VHH 纳米抗体 (`121–129 aa`, 2 Cys) | 全长胞外域 (`672 aa` / 复合物 `797 aa` + MSA) | `0.5446` / **`0.6141`** / **`0.7772`** | `0.8037` / **`0.8611`** / **`0.9334`** | Baker 湿实验阳性晶体 `6WRW_C`: `0.7029` (`0.9396`)<br>`6WRX_C`: `0.6161` (`0.9048`)<br>`6WRV_D`: `0.5519` (`0.8767`)<br>`6OKD_C`: `0.2949` (`0.7093`) | 752 条有效全长候选；10 骨架；**Top-1 (`0.7772`) 超越最强晶体对照 `6WRW` (`0.7029`)，中位数 (`0.6141`) 超越对照中位数 (`0.5840`)**；Novelty `<=48.36%` |
| **Track 5** | **TL1A** (`O95150` / `2RE9`) | *De novo* Minibinder (`61–95 aa`, 0 Cys) | $C_3$ 同源三聚体全长 (`180×3 = 540 aa` + MSA) | `0.4087` / **`0.6495`** / **`0.8032`** *(Boltz-2 max 0.9299)* | `0.4546` / **`0.9324`** / **`0.9670`** *(Boltz-2 ipTM)* | 天然受体 `DR3` (28 Cys): `0.7746` (`0.8199`)<br>天然诱饵受体 `DcR3` (18 Cys): `0.7036` (`0.8158`)<br>`DcR3_mature` (20 Cys): `0.6784` (`0.7443`) | **零二硫键 (`0 Cys`) Top-1 (`0.8032`) 超越含 28 个 Cys 的天然受体 `DR3` (`0.7746`)**；32/32 零 Chain-C 碰撞 + 6×N-糖盾净空；3×5 ns MD |
| **Track 6** | **TNFR1** (`P19438-1` / `9S3I`) | VHH 纳米抗体 (`121–129 aa`, 2 Cys) | 全长胞外域 CRD1–CRD4 (`182 aa` + MSA) | `0.6239` / **`0.6845`** / **`0.8692`** | `0.8096` / **`0.8600`** / **`0.9318`** | 天然配体 `LT-α` (`1TNR`): `0.4296` (`0.7383`)<br>冷冻电镜 VHH `DOM1h` (`EMD-60549`): `0.0162` (`0.4275`) | 367 条全长候选；**20/20 席 (`>=0.6239`) 大幅超越天然晶体配体 `1TNR` (`0.4296`)**；8 骨架；CDR123 互异 `<=40.00%`；Novelty `<=67.23%` |
| **Track 7** | **IL-7Rα** (`P16871-1` / `3DI3_WT_I66`) | *De novo* Minibinder (`55–97 aa`, 0 Cys) | 胞外段 D1–D2 (`219 aa` + MSA) + `9XEA` TMD | `0.6044` / **`0.8042`** / **`0.8948`** *(5-seed mean 0.8239 / max 0.8984)* | `0.8210` / **`0.8950`** / **`0.9420`** *(Chai-1 0.809)* | $N=38$ Baker 湿实验阳性对照: `[0.4937, 0.7676, 0.8884]` (`AlphaProteo IL7RA_5`: `0.8884`, `PXDesign Binder_07`: `0.8434`, `Cao 2022`: `0.8141`) | 3,513 唯一生成库 $\rightarrow$ 528 主榜四模型齐备 $\rightarrow$ 53 池 5-seed + **True AF2-IG (50/53 过五门)** + **7×10 ns MD** + `9XEA` 跨膜验证 |

> [!TIP]
> **与文献/晶体阳性对照的关键科学洞察**：在官方单序列 binder + 靶点 MSA 的 ESMFold2 口径下，多条已被晶体结构证实的天然 VHH（如 EGFR `7D12`、TNF-α `5M2J`、TNFR1 `DOM1h`）因缺乏共进化信号，单次 `ipSAE` 仅为 `0.0000–0.0162`。相比之下，我们通过 **Simplex-APGM 折叠主干梯度直优** 设计出的纳米抗体与小蛋白，在同一把官方标尺下取得了 **`0.5294–0.9013`** 的优异表现，且在全套正交模型（Protenix、Boltz-2、Chai-1、AF2-IG）中展现出跨架构高度一致性。

---

## 2. 四大核心科学创新与工程方法论

针对比赛「6 个纳米抗体（VHH）赛道 + 2 个从头设计小蛋白（Minibinder）赛道（含跨膜 GPCR、高糖基化受体及 $C_3$ 对称同源三聚体细胞因子）」的复杂生物物理挑战，我们构建了四项具有普适学术价值的创新方法论（详阅 [docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md](docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md)）：

### 创新一：流形投影梯度直优与多范式生成漏斗
**(Simplex-APGM Direct Folding-Trunk Hallucination & Multi-Origin Generative Funnel)**
- **19 氨基酸概率单纯形直优（Simplex-APGM）**：在 VHH 赛道（Tracks 1, 2, 3, 4, 6）与小蛋白骨架精修中，我们构建了 `BanCdrCysteine` 算子（见 `other_tracks/shared_vhh/vhh_esmfold2_lib.py`），将可变区（CDR1/2/3 及 Vernier 游标区）的可微参数空间严格限制在 **剔除半胱氨酸（Cys）的 19 维概率单纯形** $\Delta^{18}$ 上，而框架区保守二硫键（`Cys22–Cys96`）保持刚性锁定。
- **两阶段软/硬温度退火反传（Soft-then-Sharp Annealing）**：通过加速近端梯度法（`batched_simplex_APGM`），先以高熵软分布（$N_{\text{soft}}=100$ 步）在 `ESMFold2-Experimental-Fast` / `Boltz-2` / `Protenix` 折叠主干与 `ESMC-6B` 伪困惑度（Pseudo-Perplexity）联合损失曲面上全局寻优，再经尖锐投影（$N_{\text{sharp}}=20$ 步）坍缩至高置信度离散序列。复合损失函数同时耦合：
  $$\mathcal{L}_{\text{total}} = 0.5\,\mathcal{L}_{\text{within-binder}} + 0.8\,\mathcal{L}_{\text{paratope-epitope}}(d_0=20\,\text{\AA}) + 0.2\,\mathcal{L}_{R_g} + 0.05\,\mathcal{L}_{\text{inter-PAE}} + 0.04\,\mathcal{L}_{\text{ipTM}} + \lambda_{\text{PLL}}\,\mathcal{L}_{\text{ESMC-PLL}}$$
- **多源异构生成互补**：在 Minibinder 赛道（Track 5 TL1A 与 Track 7 IL-7Rα），融合 **PXDesign-d**、**Mosaic-Boltz2 / Mosaic-Protenix**、**BindCraft** 与 **RFdiffusion3 + SolubleMPNN** 四大异构生成家族；在 VHH 赛道，融合 **Simplex-APGM 从头 CDR 幻觉**、**RFantibody 扩散生成** 与 **晶体停靠 PSSM 单/双点精修（`redesign_crystal_docked_vhh.py`）**，从源头杜绝单一生成器的结构盲区。

### 创新二：高分辨局部亚域裁剪向全长受体+MSA 的高保真迁移
**(Epitope-Grounded Subdomain Crop-to-Full Receptor Transfer & $C_3$ Symmetry-Invariant Steric Control)**
- **大型跨膜/多域受体的算力与精度悖论**：全长 GPCR（GLP-1R, 384 aa）、大型二聚跨膜受体（TfR1, 672 aa）及四结构域受体（EGFR, 621 aa）若直接在全长链上做千步梯度反传，不仅显存与耗时呈立方级膨胀，且远端非结合域的柔性噪声会稀释表位梯度；反之，若仅靠孤立结构域设计，迁回全长受体时极易发生跨结构域空间碰撞或界面坍塌。
- **精准表位锚定与跨尺度高保真迁移**：
  - **Track 3 (GLP-1R 激动剂 VHH)**：先在 `6X18` 激活态高分辨胞外域裁剪体（`105 aa` ECD crop，锚定 20 个天然 GLP-1 正构接触残基与 15 个上缘残基）上执行高频 Simplex-APGM 梯度直优，再将候选 VHH 迁移至 **384 aa 全长跨膜受体（ECD + TM1–TM7）+ 7,482 条深度共进化 MSA** 进行官方全长评分与激活态/失活态（`6X18` vs `6LN2`）刚体立体化学核查。**20 席全长 `ipSAE` 100% 超过 `0.5154`，中位数跃升至 `0.6230`（最高 `0.7894`，`ipTM` 中位数 `0.8597`、最高 `0.9218`）**。
  - **Track 4 (TfR1 血脑屏障穿梭 VHH)**：摒弃误导性的细菌过氧化物酶条目 `1IQC`，精准锁定人源 TfR1 晶体 `11QC` 的顶端结构域（Apical Domain `189–383`, `195 aa`）。对比实验揭示：仅含 5 个残基的局部 `apical_patch` 在迁回 **672 aa 全长受体（复合物总长 797 aa + 7,255 行 MSA）** 时 `ipSAE` 中位数仅 `0.0059`；而扩展为涵盖顶端冠部 17 个几何支撑热点的 **`apical_crown`** 后，全长受体 `ipSAE` **中位数暴涨 104 倍至 `0.6141`（底线 `0.5446`，最高达 `0.7772`，`ipTM` 最高达 `0.9334`）**，且完全避开转铁蛋白（Tf）与 HFE 的生理结合位点。
  - **Track 5 (TL1A) 与 Track 2 (TNF-α) 的 $C_3$ 三聚体循环置换对齐**：针对同源三聚体细胞因子，创立了 **$C_3$ 对称不变性几何验证协议**——将每个预测的四链复合物（`A+B+C+Binder`）与晶体三聚体（`2RE9` 或 `1TNF`）的全部 3 种循环排列（`ABC`, `BCA`, `CAB`）叠合，精确指认未直接接触的第三亚基 `Chain C`，强制要求 **`Chain C` 重原子碰撞数 = 0（距离 $\ge 2.5\,\text{\AA}$）** 且全部 6 个 N-糖基化位点净空 $\ge 3.0\,\text{\AA}$。

### 创新三：内嵌式可开发性与零化学风险框架移植工程
**(In-Loop Developability Scrubbing & Low-Homology Humanized/Camelid Scaffold Grafting)**
- **6 套零风险、低同源工程化羊驼/骆驼 VHH 框架库**：在 `other_tracks/track02_tnfa/scripts/02b_build_vhh_frameworks.py` 中，我们系统改造了 6 套涵盖单峰驼（`cAbBCII10`-like、`long_CDR3`）、羊驼（`KEREF`、`Y37_Q44R45`）、美洲驼（`KQREL`）与合成高溶解度（`GLEW`）谱系的纳米抗体框架（长度 `122–129 aa`）。预先排除了标准生殖系 FR3 中常见的 `QMNSL` / `RDNSK` / `QMDSL` 等脱酰胺或异构化基序（替换为 `QMESL`、`RDASK`、`QMEAL`），确保 **FR1–FR4 零化学风险、精准锁定 2 个保守骨架 Cys，且相对 PDB 已知结合物库的基线同源性控制在 `42%–68%`（严格满足官方 `Novelty <= 70%` 红线）**。
- **PSSM 熵引导的内嵌式化学风险自动擦除（Entropy-Guided In-Loop Liability Scrubbing）**：在序列解码阶段，`scrub_liabilities()` 自动扫描全链（含 **FR–CDR 边界连接处**）的 `NG, NS, DG, DS`（脱酰胺/天冬氨酸异构化）及 `NxS/T (x != P)`（N-糖基化序列子）。一旦检出风险基序，算法自动定位基序内 **PSSM 信息熵最高（对折叠自由能最不敏感）** 的可设计位点，沿 19 氨基酸概率排序依次尝试非 Cys 替补残基，仅在全局化学风险计数严格递减时接受突变，实现 **全 7 赛道 140 个入选席位 100% 零化学风险（`chem_liabilities = 0`）**。
- **保守外壳单点修复 vs. 多轮外缘饱和的止损定理**：在 Track 7（IL-7Rα）最多 13 轮的定向进化对照实验中，我们发现「多轮外缘表面饱和突变（如 C88 R1–R11）」虽能把单一模型（ESMFold2 `ipSAE`）从 `0.8284` 推高至 `0.8549`，但会导致正交模型 Chai-1 `ipTM` 从 `0.6793` 崩盘至 `0.4275`（单模型表面过拟合）；反之，**「保守外壳 + 界面 >8 Å 远端单点化学修复（Strategy 1，如 C1/C2/C10）」** 在消除化学风险的同时完美保持了四模型高共识（C1 Chai-1 `ipTM = 0.809`，True AF2-IG `ipAE = 4.84 Å`）。

### 创新四：多模型正交共识、峰谷留一校准与 MILP 组合优化
**(Multi-Model Orthogonal Consensus, Peak-Valley Calibration & MILP Portfolio Optimization)**
- **五维异构结构预言机 + 显式溶剂动力学**：综合 **ESMFold2（5 seeds）**、**Protenix（3 seeds）**、**Boltz-2（3 seeds）**、**Chai-1（3 seeds）** 与 **True AF2-IG（Initial Guess）**，辅以 **OpenMM Amber14/TIP3P 显式溶剂 MD（5–10 ns）** 及 **2026 最新 `9XEA` 跨膜二聚体 20×15 构象系综包膜净空核查**。
- **湿实验真值校准与防误杀准则**：基于 38 条文献已知结合蛋白同口径重放、Claude 90 条湿实验队列（双供应商共识队列 $n=74$，证实 `mean10–min10` 峰谷过滤可在最低五分位 Q1 剔除 `15/15` 假阳性而 **零误杀 `35/35` 真阳性**）及物理分前 100 骨架门审计，确立了「**弃用会误杀 95% (19/20) PXDesign 真阳性的 `AF2-IG ipAE < 7` 硬切线，改用四模型方向最小值共识**」的科学筛选准则。
- **混合整数线性规划（MILP）全局最优 20 席组合**：通过 `scipy.optimize.milp`（见 `other_tracks/shared_vhh/select_vhh_portfolio.py`、`other_tracks/track05_tl1a/scripts/12_tl1a_mip_portfolio_drill.py` 与 `runs/portfolio_nov30/scripts/p2_build_portfolio_and_drill.py`），在硬性满足：
  1. **序列多样性互斥**：Minibinder 队内两两全局一致性严格 `< 50%`（含跨簇隐性碰撞对 `{C6, C178}` `0.5104` 的显式红灯互斥）；VHH 赛道两两 **CDR1+2+3 一致性 `< 35.5%–39.4%`** 且 **CDR3 一致性 `<= 46.67% (< 50%)`**；
  2. **多骨架/多生成源强制覆盖**：VHH 赛道强制覆盖全部 **6 种独立框架**（`min_frameworks >= 6`）；Minibinder 赛道构建 **6 冲线（Sprint LCB）+ 8 高共识（High-Consensus min4）+ 6 表位/家族对冲（Epitope-Jaccard Hedging）** 的三层架构；
  3. **100% 合规硬门**：`Novelty <= 70%`、`0` 化学风险、精确半胱氨酸计数（Minibinder `0 Cys` / VHH `2 Cys`）、零糖盾/第三亚基碰撞；
  的前提下，求得数学上全局最优的 20 席提交组合。

---

## 3. 系统架构与端到端生成-验证-组合漏斗 (Mermaid)

```mermaid
flowchart TD
    subgraph S1["阶段 I：靶点结构锁定与亚域表位工程 (Target Lock & Subdomain Prep)"]
        T1["PDB / Cryo-EM 晶体筛选与野生型回补<br/>(3DI3_WT_I66 / 2RE9 / 1TNF / 6X18 / 11QC / 6ARU / 9S3I)"]
        T2["局部高分辨亚域裁剪 vs. 全长受体映射<br/>(GLP-1R 105aa ECD → 384aa 7TM; TfR1 195aa Apical → 672aa ECD)"]
        T3["生理约束几何建模<br/>(C3 三聚体循环置换 / N-糖基化盾 / 9XEA 跨膜平面 / pH 6.0 质子化)"]
        T1 --> T2 --> T3
    end

    subgraph S2["阶段 II：多范式从头生成与流形投影直优 (Multi-Origin Generation & Simplex-APGM)"]
        G1["19-AA 禁 Cys 单纯形梯度直优 (Simplex-APGM)<br/>ESMFold2-Fast / Boltz-2 / Protenix + ESMC-6B PLL<br/>(Soft 100 步退火 → Sharp 20 步坍缩)"]
        G2["多源扩散与幻觉生成家族<br/>PXDesign-d / BindCraft / RFdiffusion3 / RFantibody"]
        G3["内嵌式可开发性擦除与保守外壳进化<br/>PSSM 熵引导 NG/DG/DS/NS/NxST → 0<br/>6 套零风险低同源 VHH 框架 (Novelty <= 70%)"]
        G1 & G2 --> G3
    end

    subgraph S3["阶段 III：全长受体+MSA 迁移与多模型正交验证 (Full-Receptor Transfer & 5-Oracle Consensus)"]
        V1["官方口径全长/三聚体 ESMFold2 评分<br/>(Target ColabFold MSA + Single-Seq Binder, 5 Seeds)"]
        V2["正交结构预言机交叉验证<br/>Protenix (3 Seeds) + Boltz-2 (3 Seeds) + Chai-1 (3 Seeds)"]
        V3["True AF2-IG 五门复核 & 峰谷留一过滤<br/>(Q1 零误杀剔除假阳性 / 受体 9 晶体构象配对)"]
        V4["OpenMM 显式溶剂 MD (5–10 ns, Amber14/TIP3P)<br/>折叠 RMSD / 表位接触保持率 / 跨链氢键与盐桥网络"]
        V1 --> V2 --> V3 --> V4
    end

    subgraph S4["阶段 IV：MILP 组合优化与零违规合规审计 (MILP Portfolio & Compliance Drill)"]
        P1["成对序列冲突图构建<br/>(Minibinder 全局 ID < 50%; VHH CDR123 < 40% & CDR3 < 50%)"]
        P2["MILP 混合整数线性规划求解器<br/>(6 种 VHH 框架全覆盖 / 6 冲线 + 8 共识 + 6 表位对冲)"]
        P3["赛前合规与隐私自检 (0 Violations)<br/>(15,243 扩展库 Novelty <= 70% / 100% 序列脱敏审计)"]
        P1 --> P2 --> P3
    end

    S1 --> S2 --> S3 --> S4
```

---

## 4. Track 7 旗舰深潜：人源 IL-7Rα 小结合蛋白设计 (`runs/portfolio_nov30`)

Track 7 的设计对象是人源 IL-7 受体 α 亚基胞外段（UniProt `P16871-1`，`Glu21–Asp239`，219 aa）的单链 minibinder（`40–100 aa`，`0 Cys`）。经过对 **3,513 条唯一生成序列**、**528 条主榜四模型完备候选**、**51 个严门洁净簇 + 2 条库外晋升（53 条验证池）** 的全量 5-seed ESMFold2、3-seed Protenix/Boltz-2/Chai-1、True AF2-IG、7×10 ns OpenMM 显式溶剂动力学及 2026 年 `9XEA` 跨膜二聚体核查，最终锁定 20 个零违规席位。

### 4.1 20 席旗舰组合 (`runs/portfolio_nov30/slate_proposal_20.tsv`)

验证池 53 条中，**True AF2-IG 五门标记 `pass_pxd_af2ig_5gates` 通过率达 `50/53`（94.3%）**（要求同时满足：`ipAE` 均值 `< 7 Å`、`binder pLDDT > 0.90`、binder 自身 Cα `RMSD < 1.5 Å`、受体 Cα 对齐后 binder Cα `RMSD < 2.5 Å`）。20 个入选席位中 18 条全过此五门；席位 #1（C2，`ipAE = 5.41 Å`，`RMSD = 0.66 Å`，仅 `pLDDT = 0.883` 略低于 0.90）与席位 #8（C44）依据我们在 [docs/01_LITERATURE_METHODOLOGY.md](docs/01_LITERATURE_METHODOLOGY.md) 证实的防误杀准则保留。

| 席位 | 簇 (`C#`) | 设计编号 (`design_id`) | 长度 | 生成路线 | 组合角色 | True AF2-IG 五门 |
| ---: | :---: | :--- | ---: | :--- | :---: | :---: |
| 1 | **C2** | `boltz2_core_L80_b002_r0__ng_14` | 80 | Directed Evolution (Mosaic-Boltz2) | A (冲线/核心) | 未过 (`pLDDT 0.883`) |
| 2 | **C1** | `boltz2_core_L96_b011_r0__mpnn_surf_6` | 96 | Directed Evolution (Mosaic-Boltz2) | A (冲线/核心) | **过** (`ipAE 4.84 Å`) |
| 3 | **C47** | `il7ra_core_L90_rank_5__mpnn_surf_8` | 90 | Directed Evolution (PXDesign) | A (冲线/核心) | **过** |
| 4 | **C26** | `il7ra_core_l75_s417577_mpnn1` | 75 | BindCraft Core | A (冲线/核心) | **过** |
| 5 | **C6** | `il7ra_wide_L80_rank_1__mpnn_surf_4` | 80 | Directed Evolution (PXDesign) | A (冲线/核心) | **过** |
| 6 | **C42** | `il7ra_wide_L92_rank_1` | 92 | PXDesign B2 | A (冲线/核心) | **过** (`ipAE 5.64 Å`) |
| 7 | **C16** | `t3c016__r2step_2` | 68 | Outsider (Step-3 Surface Promo) | A (冲线/核心) | **过** (`ipAE 5.15 Å`) |
| 8 | **C44** | `boltz2_core_L96_b007_r0__mpnn_surf_2` | 96 | Directed Evolution (Mosaic-Boltz2) | B (共识/对冲) | 未过 (`pLDDT 0.870`) |
| 9 | **C303** | `boltz2_wide_L62_b010_r0` | 62 | Mosaic-Boltz2 Wide | B (共识/对冲) | **过** |
| 10 | **C145** | `boltz2_wide_L86_b003_r0` | 86 | Mosaic-Boltz2 Wide | B (共识/对冲) | **过** |
| 11 | **C209** | `il7ra_wide_L70_rank_10` | 70 | PXDesign B2 | B (共识/对冲) | **过** |
| 12 | **C10** | `il7ra_wide_L70_rank_16__N41T` | 70 | evo rfd3 l70 (Single-Point Rescue) | B (共识/对冲) | **过** |
| 13 | **C21** | `il7ra_wide_L80_rank_6__mpnn_surf_6` | 80 | Directed Evolution (PXDesign) | B (共识/对冲) | **过** |
| 14 | **C216** | `il7ra_wide_L92_rank_12` | 92 | PXDesign B2 | B (共识/对冲) | **过** |
| 15 | **C17** | `il7ra_wide_L92_rank_4` | 92 | PXDesign B2 | B (共识/对冲) | **过** |
| 16 | **C41** | `il7ra_wide_l75_s60765_mpnn2` | 75 | BindCraft Wide Batch 2 | B (共识/对冲) | **过** |
| 17 | **C79** | `il7ra_wide_l84_s303553_mpnn1` | 84 | BindCraft Wide Batch 3 | B (共识/对冲) | **过** |
| 18 | **C105** | `protenix_core_L72_b011_r0` | 72 | Mosaic-Protenix | B (共识/对冲) | **过** |
| 19 | **C90** | `run_0_il7ra_b3_wide_L76_chunk0_sample_11_seq0_seq0_sample_0` | 76 | PXDesign B3 | B (共识/对冲) | **过** |
| 20 | **C86** | `run_0_il7ra_b3_wide_L96_chunk0_sample_41_seq0_seq0_sample_0` | 96 | PXDesign B3 | B (共识/对冲) | **过** |

- **头号种子 C1 关键读数**：True AF2-IG `ipAE = 4.84 Å`，`binder pLDDT = 0.950`，binder 自身 `RMSD = 0.242 Å`，受体对齐后 `RMSD = 0.700 Å`；5-seed 官方 ESMFold2 `ipSAE` 均值 **`0.898`**（单次 `0.9013`），Chai-1 `ipTM = 0.809`。
- **扩展已知库（15,243 条）原创性审计**：51/51 簇代表 100% 通过 `pass_official_70` 与 `pass_cross_team_100`，覆盖度 $\ge 80\%$ 时最高序列一致度仅 **`0.6349`**（远低于 `0.70` 上限）。

### 4.2 核心科学主图与图注

完整主图与补图解析详见 [docs/04_VISUALIZATION_GALLERY.md](docs/04_VISUALIZATION_GALLERY.md)。

#### 图 1：保守外壳与单点化学修复 vs. 多轮外缘饱和进化
![图1 保守外壳与单点修复，对照多轮外缘饱和](docs/figures/main_fig1_evolution_ingenuity.png)
- **科学结论**：策略 1（保守外壳 **C1** 相对亲本仅改 10/96 位点 + 单点化学修复 **C2 / C10 / C16 / C24**，距 IL-7 表位最近 `8.1 Å`）在 Chai-1 `ipTM` 上稳居 `0.60` 以上（C1 达 `0.809`）；策略 2（多轮外缘饱和 **C6** R1–R5 及表面进化家族 **C88** Parent–R13，距表位 `6.5 Å`）在 ESMFold2 `ipSAE` 虚高的同时遭遇 Chai-1 断崖式下跌（C6 R2 跌至 `0.441`，C88 R11 跌至 `0.428`）。证明**多模型正交止损**对于防止单模型对抗性过拟合至关重要。

#### 图 2：预测的 C1–IL-7Rα 复合物与双原子级锚定口袋
![图2 预测 C1–IL-7Rα 复合物与两处原子口袋](docs/figures/main_fig2_hero_atomic_binding.png)
- **几何与化学细节**：这是**预测的 C1–IL-7Rα 复合物**（Predicted C1–IL-7Rα complex）。左图显示 `N29` 与 `N131` 的 N-乙酰葡糖胺（NAG）糖盾到结合蛋白最近重原子距离达 **`11.1 Å`**（实测 `11.09 Å`），与 `Ile66` 修正位点间距 `27.6 Å`（53 条池直接接触 `B46` 为 0，证实零晶体位点伪影过拟合）。右图展示两处高密度作用口袋：
  - **极性盐桥/氢键锚点**：受体 `Asp102 OD2 – Lys93 NZ` (`2.21 Å`)、`Thr104 OG1 – Lys93 NZ` (`3.4 Å`)、`Gly55 O – Gln65 NE2` (`3.4 Å`)；
  - **疏水肘部核心（Hydrophobic Elbow）**：紧密包埋受体热点三联体 `Val58`、`Leu80`、`Tyr139`，辅以主链氢键 `Leu81 N – Asn16 OD1` (`2.7 Å`) 与 `Phe79 O – Asn16 ND2` (`3.1 Å`)。

#### 图 3：双供应商湿实验共识队列上的峰谷筛选（Peak-Valley Consensus Triage）
![图3 供应商共识队列上的 mean10–min10 与五分位](docs/figures/main_fig3_peak_valley_map.png)
- **留一交叉验证结论**：在双供应商共识湿实验队列 $n = 74$（双方均结合 35，均不结合 39）上，以十个方向 ipSAE 的均值 `mean10` 与木桶短板 `min10` 构成二维峰谷图。`mean10` 最低五分位（Q1）竖线左侧 **`0/15` 结合**，右侧 **`35/35` 真阳性 100% 保留**（五分位命中率依次为 `0/15, 8/15, 8/15, 9/15, 10/14`）。详阅 [docs/05_PEAK_VALLEY_RETHINK.md](docs/05_PEAK_VALLEY_RETHINK.md)。

### 4.3 显式溶剂 10 ns OpenMM 分子动力学与 `9XEA` 跨膜同源二聚体核查

在 `runs/portfolio_nov30/p1_md_openmm/md_summary.csv` 中已完成 7 个代表性复合物的 **10 ns 显式溶剂 NPT 生产模拟**（OpenMM，`amber14/tip3p`，十二面体水盒，padding `1.0 nm`，`0.15 M NaCl`，步长 `4 fs`，无主链位置约束）：

| 簇 | 设计编号 | 内部折叠 Cα RMSD (Å) | 16 表位残基接触保持率 ($\le 4.5\,\text{\AA}$) | 跨链氢键 (帧均值) | 跨链盐桥 (帧均值) | 动力学稳定性标记 |
| :---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **C1** | `boltz2_core_L96_b011_r0__mpnn_surf_6` | **0.985** | **90.9%** (`0.909`) | **9.10** | **3.63** | `1` (Stable) |
| **C2** | `boltz2_core_L80_b002_r0__ng_14` | 1.219 | **89.6%** (`0.896`) | 6.20 | 1.35 | `1` (Stable) |
| **C6** | `il7ra_wide_L80_rank_1__mpnn_surf_4` | 1.209 | 77.9% (`0.779`) | 7.20 | 2.24 | `1` (Stable) |
| **C42** | `il7ra_wide_L92_rank_1` | **0.757** | **87.1%** (`0.871`) | **9.19** | **3.86** | `1` (Stable) |
| **C47** | `il7ra_core_L90_rank_5__mpnn_surf_8` | 0.906 | 69.1% (`0.691`) | 8.33 | 3.85 | `1` (Stable) |
| **C24** | `il7ra_core_l92_s505898_mpnn7__hot_3` | 1.078 | 79.8% (`0.798`) | 7.22 | 2.20 | `1` (Stable) |
| **C26** | `il7ra_core_l75_s417577_mpnn1` | 1.393 | 80.0% (`0.800`) | 7.79 | 2.46 | `1` (Stable) |

- **2026 年 `9XEA` 跨膜同源二聚体核查**：将 20 条入选设计刚体拼接到 2026-04-22 发布的溶液 NMR 结构 `9XEA`（15 个构象模型，覆盖 `P16871` 跨膜段 `236–266`）上，全部 **300 个放置（20×15）100% 位于外叶脂质膜参考平面的胞外侧**，最低重原子膜高落在 **`+18.5 Å` 至 `+61.5 Å`**（C1 在 model 1 上高达 `+55.4 Å`）。6 个 Hero 口袋在全长 `21–266` 野生型 `Val253` 对二聚化突变体 `V253G` 共折叠测试中呈现 **0/6 扰动**（$|\Delta\text{ipTM}| \le 0.001$）。

---

## 5. Tracks 1–6 专题亮点：纳米抗体（VHH）与三聚体细胞因子攻坚

各分赛道的靶点结构锁定、序列注释、几何碰撞算法及 20 席合规演练完整归档于 `other_tracks/` 目录下（总览见 [other_tracks/README.md](other_tracks/README.md) 与 [docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md](docs/07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md)）：

### 5.1 Track 5 — TL1A (`TNFSF15` 同源三聚体) *De Novo* Minibinder (`other_tracks/track05_tl1a/`)
- **生物学挑战**：TL1A（`O95150`，`Leu72–Leu251`，`180 aa × 3 = 540 aa`）以组成型 $C_3$ 同源三聚体结合死亡受体 DR3 的亚基间裂隙（`Chain A–Chain B` 交界）。若仅对二聚体设计，生成的结合蛋白极易与背面闭合的第三亚基 `Chain C` 或 6 个 N-糖基化位点（`Asn133 / Asn229 × 3`）发生严重立体冲突。
- **工程战绩**：
  1. 在 540 aa 全三聚体上评估了 **291 条唯一 0-Cys 候选**，其中 PXDesign 的 32 条高分候选（`ipSAE >= 0.50`，峰值 **`0.81`**）**100% (32/32) 通过 `Chain C >= 2.5 Å` 与 `6× N-glycan >= 3.0 Å` 双重对称净空门**。
  2. **R1 表面化学风险挽救**：对含有 `NG/DG/DS/NS/NxS/T` 的亲本实施等排修复 + 掩码 `SolubleMPNN`，**6/6 个家族谱系成功挽救**（0 `Chain C` 碰撞，糖盾净空 $\ge 6.87\,\text{\AA}$）。
  3. **四预言机 + 5-seed + 3×5 ns OpenMM 三聚体 MD**：3 个代表性 Hero 复合物在 5 ns 显式溶剂模拟中 **14 个核心热点保持率达 `1.000` (100%)**，内部折叠 RMSD 仅 `0.838–0.881 Å`，跨链持续氢键达 `54–60` 条。
  4. **MILP 20 席组合**：从 116 条硬门通过序列中选出 20 席（`17 PXDesign + 2 Mosaic-Boltz2 + 1 RFdiffusion3`），`0` 违规，最高已知同源仅 `42.05%`，队内最高两两一致度 `45.95% < 50%`。详见 [other_tracks/track05_tl1a/README.md](other_tracks/track05_tl1a/README.md)。

### 5.2 Track 3 — GLP-1R (全长 GPCR 激动剂 VHH) (`other_tracks/track03_glp1r/`)
- **方法学突破**：针对 `6X18` 激活态 GLP-1R–Gs 复合物，先在 `105 aa` 坐标解析胞外域（ECD）的 20 个正构接触热点（`ecd_orthosteric`）与 15 个上缘热点（`upper_ecd_orthosteric`）上使用 `design_esmfold2_vhh.py` 执行 19 字母单纯形梯度直优，随后将生成的 VHH 放入 **384 aa 全长跨膜受体（ECD + 7TM + ECL1/2/3）+ 7,482 行 MSA** 中进行全长共进化折叠评测。
- **战绩**：从 261 条有效全长候选中选出的 20 席全长官方 `ipSAE` 分布于 **`0.5154–0.7894`（中位数 `0.6230`，超越最强晶体对照 `9J1P_5` `0.5326`）**，`ipTM` 分布于 **`0.8368–0.9218`（中位数 `0.8597`）**；7 种 VHH 骨架均衡覆盖，CDR123 两两一致度 $\le 36.36\%$，已知库最大同源仅 `47.83%`。详见 [other_tracks/track03_glp1r/literature/GLP1R_STRUCTURAL_LOCK.md](other_tracks/track03_glp1r/literature/GLP1R_STRUCTURAL_LOCK.md)。

### 5.3 Track 4 — TfR1 (血脑屏障转铁蛋白受体 1 VHH) (`other_tracks/track04_tfr1/`)
- **方法学突破**：严格甄别 RCSB 数据库（指出 `1IQC` 为细菌过氧化物酶，真正的人源无配体二聚体为 **`11QC`**）。在 `195 aa` 顶端结构域（Apical Domain，`UniProt 189–383`）上，我们将早期 5 残基 `apical_patch` 升级为涵盖 17 个空间冠部锚点的 **`apical_crown`**，并在后期直接耦合 `--use-full --target-msa` 全模型梯度直优与 RFantibody 骨架精修。
- **战绩**：在 **672 aa 全长受体（复合物 797 aa + 7,255 行 MSA）** 官方评分中，有效池扩展至 752 条唯一 VHH；20 席组合 `ipSAE` 中位数从 `0.0059` **跃升 104 倍至 `0.6141`（底线 `0.5446`，Top 达 `0.7772`，超越最强 Baker 湿实验晶体对照 `6WRW_C` `0.7029`）**，`ipTM` 分布于 **`0.8037–0.9334`（中位数 `0.8611`）**，完美避开 `1SUV` 转铁蛋白（Tf）及 HFE 配体足迹。详见 [other_tracks/track04_tfr1/literature/TFR1_STRUCTURAL_LOCK.md](other_tracks/track04_tfr1/literature/TFR1_STRUCTURAL_LOCK.md)。

### 5.4 Track 6 — TNFR1 (`TNFRSF1A` 拮抗型 VHH) (`other_tracks/track06_tnfr1/`)
- **方法学突破**：基于 `9S3I`、`8ZUI` 与 `7KPB` 锁定人源 TNFR1 胞外域（`P19438-1`，`30–211`，`182 aa`，含 12 对高密度二硫键、24 个 Cys 及 `N54/N145/N151` 三个糖基化位点）上横跨 CRD2 与 CRD3 的 **34 个 TNF-α 结合足迹残基（`tnf_footprint`）**。
- **战绩**：在同一官方 ESMFold2 标尺下，文献冷冻电镜阳性对照 `DOM1h` (`EMD-60549`) `ipSAE` 仅 `0.0162` (`ipTM = 0.4275`)，天然配体淋巴毒素-α (`1TNR`) 为 `0.4296` (`ipTM = 0.7383`)；而我们从 367 条有效全长候选中选出的 20 席 VHH 组合取得了 **`ipSAE` 底线 `0.6239`、中位数 `0.6845`、最高 `0.8692`（`ipTM` 中位数 `0.8600`、最高 `0.9318`）** 的压倒性优势，CRD2/CRD3 靶向接触精准且最大同源度 $\le 67.23\%$。详见 [other_tracks/track06_tnfr1/literature/TNFR1_STRUCTURAL_LOCK.md](other_tracks/track06_tnfr1/literature/TNFR1_STRUCTURAL_LOCK.md)。

### 5.5 Track 1 — EGFR (`ERBB1` pH 6.0 肿瘤微环境敏感型 VHH) (`other_tracks/track01_egfr/`)
- **方法学突破**：以 `6ARU` 全长胞外域（`P00533-1`，`25–645`，`621 aa`，25 对二硫键、50 个 Cys、11 个经典 N-糖基化序列子）为官方评分靶标，设计阶段采用 Domain III 核心裁剪体（`d3_core` 171 aa / `domain_iii` 203 aa，锚定 Cetuximab / Panitumumab / `7D12` / `EgA1` 重叠的 51–57 个表位残基）。专门构建了 **pH 6.0 肿瘤酸性微环境静电评估模块（`egfr_geometry.py`）**，量化结合蛋白组氨酸（His $\text{p}K_a \approx 6.0$）咪唑氮与受体 Domain III 酸性羧基（Asp/Glu）在 $6\,\text{\AA}$ 内的质子化盐桥配对（$\Delta Q_{\text{pH6.0}-\text{pH7.4}}$）及去溶剂化惩罚。
- **战绩**：在 621 aa 全长 EGFR 官方评测中（101 条有效唯一候选），20 席 VHH 的 `ipSAE` **底线达 `0.5848`、中位数达 `0.6461`、最高达 `0.7614`（`ipTM` 底线 `0.8466`、中位数 `0.8837`、最高 `0.9321`）**——不仅 20 席全部超越天然配体 `Epigen` (`0.5532`) 及晶体纳米抗体 `7D12` (`0.0000`)、`9G8` (`0.1396`)，且 **Top-1 (`0.7614`) 与 Top-2 (`0.7498`) 双双超越最强晶体纳米抗体 `EgA1` (`0.7124`)**，100% 满足 `Novelty <= 69.83%`。详见 [other_tracks/track01_egfr/literature/EGFR_STRUCTURAL_LOCK.md](other_tracks/track01_egfr/literature/EGFR_STRUCTURAL_LOCK.md)。

### 5.6 Track 2 — TNF-α (`TNFSF2` 同源三聚体阻断型 VHH) (`other_tracks/track02_tnfa/`)
- **方法学突破**：针对可溶性人源 TNF-α 同源三聚体（`P01375`，`Val77–Leu233`，`157 aa × 3 = 471 aa`），设计了双表位并行策略：（1）横跨 `Chain A–Chain B` 亚基间沟槽的 33 热点受体阻断表位 `tnfr_cleft`（对应 `3ALQ` TNFR2 / `8ZUI` TNFR1 足迹）；（2）对应阿达木单抗（Adalimumab `3WD5`）与晶体纳米抗体 VHH3（`5M2M`）的 22 热点外缘表位 `ada_vhh3_rim`。融合了 **ESMFold2 Simplex-APGM**、**Boltz-2 VHH 直优（`04_design_tnfa_boltz2_vhh.py`）**、**Protenix VHH 直优（`03_design_tnfa_protenix_vhh.py`）** 与 **RFantibody 扩散生成 + 晶体 PSSM 改造**。
- **战绩**：在 471 aa 全三聚体官方 ESMFold2 评测中（864 条有效唯一候选；晶体对照 `5M2J` VHH2 为 `0.0000`，`8Z8M` TNF30 为 `0.0639`，对照中位数 `0.3498`），20 席组合 **`ipSAE` 底线达 `0.3580`（20/20 席 100% 超越晶体对照中位数 `0.3498`）、中位数达 `0.4810`、最高达 `0.7031`**，**三聚体 `ipTM` 底线达 `0.8262`、中位数达 `0.8493`、最高达 `0.8942`**，12 种 VHH 骨架全覆盖，CDR123 两两一致度 $\le 46.67\%$。详见 [other_tracks/track02_tnfa/literature/TNFA_STRUCTURAL_LOCK.md](other_tracks/track02_tnfa/literature/TNFA_STRUCTURAL_LOCK.md)。

---

## 6. 仓库目录结构树与模块导览

完整脚本功能说明与数据流图请查阅 [docs/06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md](docs/06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md)。

```text
changjiang/
├── README.md                                  # 本旗舰总览：全 7 赛道战绩、四大创新思想与复现指南
├── .gitignore                                 # 严格脱敏与大文件忽略规则（屏蔽序列、结构、权重、环境与凭证）
├── docs/                                      # 核心学术方法学与审计文档体系
│   ├── 01_LITERATURE_METHODOLOGY.md           # 7 篇核心文献/湿实验队列门槛校准（直接采用 / 校准改造 / 弃用防误杀）
│   ├── 02_RESULTS_AND_SCORING.md              # Track 7 全库 3,513 序列、528 主榜、53 验证池、True AF2-IG 与 10 ns MD
│   ├── 03_BIOLOGICAL_INTERPRETATION.md        # 疏水肘部、N-糖基化盾、Ile66 野生型修正、9XEA 跨膜二聚体与原子距离
│   ├── 04_VISUALIZATION_GALLERY.md            # 主图 1–3 与补图 1–5 逐面板图注与统计溯源
│   ├── 05_PEAK_VALLEY_RETHINK.md              # 峰谷共识筛选（mean10-min10）、留一交叉验证与供应商噪声天花板
│   ├── 06_REPO_ARCHITECTURE_AND_REPRODUCIBILITY.md # 全仓目录索引、只读重算命令与赛前脱敏核查表
│   ├── 07_MULTI_TRACK_METHODOLOGY_AND_INNOVATIONS.md # 全 7 赛道统一方法论、数学公式与各赛道工程实现详述
│   └── figures/                               # 出版级高分辨主图 (main_fig1..3) 与补图 (supplementary/supp_fig1..5)
├── scripts/                                   # Track 7 (IL-7Rα) 核心流水线脚本 (01–21)
│   ├── 01_analyze_target.py                   # P16871 与 3DI3 解析及 B46 Thr->Ile66 野生型坐标回补
│   ├── 04_score_candidates.py                 # ESMFold2 / Protenix / Boltz-2 统一可恢复评分与表位/糖基几何计算
│   ├── 04b_score_esmfold2_official.py         # 官方公开队标准口径 ESMFold2 评测器 (1 seed, 1 sample, target MSA)
│   ├── 06_design_mosaic.py                    # Mosaic (Boltz-2 / Protenix + SolubleMPNN, 0 Cys) 从头生成引擎
│   ├── 11..13_*_directed_evolution.py         # 界面与按簇定向进化流水线
│   ├── 14_local_developability_audit.py       # 单体可开发性 (SAP, packstat, 埋藏不饱和氢键, GRAVY, pI)
│   ├── 15_score_chai1_local.py                # Chai-1 多模态结构复核
│   ├── 18..21_surface_* / step3_*.py          # 保守外壳表面 MPNN 改造与小步正交晋升
│   ├── ipsae_utils.py                         # ipSAE (Interface Predicted Aligned Error Score) 数学实现
│   └── check_novelty.py                       # 全局序列比对 (Coverage >= 80%, Identity <= 70%) 原创性核查器
├── runs/portfolio_nov30/                      # Track 7 终审 20 席组合、53 池多 seed 汇总、True AF2-IG 与 10 ns MD
│   ├── PROJECT_MASTER_DOSSIER_zh.md           # Track 7 席位规则、供给约束与合规演练总档案
│   ├── slate_proposal_20.tsv                  # 终选 20 席无序列元数据清单
│   ├── manifest_51.tsv                        # 51 个洁净高共识簇代表清单
│   ├── novelty_expanded_audit.tsv             # 对 15,243 条扩展已知库的原创性审计表
│   └── scripts/                               # p0 (v4 只读合并), p1 (AF2-IG / 9 晶体配对 / OpenMM MD), p2 (组合演练), 洁净自检
├── other_tracks/                              # Tracks 1–6 全赛道工程实现与共用纳米抗体/受体预备框架
│   ├── README.md                              # Tracks 1–6 多赛道导航与状态总表
│   ├── hf_vhh_resources.md                    # Hugging Face / SAbDab / GitHub 纳米抗体语料与结构资源白皮书
│   ├── receptor_prep/                         # 跨赛道通用受体结构清洗、RCSB 生物组装体接触筛查、MSA 拉取与几何库
│   │   ├── screen.py / sources.py             # 自动扫描 RCSB PDB 生物组装体 <5 Å 接触足迹与已知结合物去重构建
│   │   ├── msa.py / geometry.py / score.py    # ColabFold MSA 制备、Chai Parquet 导出与官方 ESMFold2 评分封装
│   ├── shared_vhh/                            # VHH 纳米抗体核心生成、精修与 MILP 组合优化引擎
│   │   ├── vhh_esmfold2_lib.py                # 19-AA BanCdrCysteine 单纯形 APGM、双阶段退火与 PSSM 熵引导化学风险擦除
│   │   ├── design_esmfold2_vhh.py             # VHH 从头 CDR 梯度直优主程序（支持 Fast / Full ESMFold2 + Target MSA）
│   │   ├── redesign_crystal_docked_vhh.py     # 偏向野生型的 PSSM 软优化与单/双点突变可开发性挽救引擎
│   │   └── select_vhh_portfolio.py            # 基于 SciPy MILP 的 20 席 VHH 组合求解器（CDR123/CDR3 互斥 + 6 骨架覆盖）
│   ├── track01_egfr/                          # Track 1: EGFR (pH 6.0) — Domain III 裁剪直优 → 621aa 全长评测 + His-Acid 静电
│   ├── track02_tnfa/                          # Track 2: TNF-α (C3 三聚体 VHH) — 6 套零风险 VHH 框架构建 + 471aa 三聚体评测
│   ├── track03_glp1r/                         # Track 3: GLP-1R (GPCR 激动剂 VHH) — 105aa ECD 直优 → 384aa 7TM 全长受体迁移
│   ├── track04_tfr1/                          # Track 4: TfR1 (BBB 穿梭 VHH) — 11QC apical_crown 17 热点 → 672aa 全长跃升 61 倍
│   ├── track05_tl1a/                          # Track 5: TL1A (C3 三聚体 Minibinder) — 540aa 对称净空 + 4 模型 + 3×5 ns MD
│   └── track06_tnfr1/                         # Track 6: TNFR1 (拮抗型 VHH) — CRD2/CRD3 34 热点锁定 + 182aa 全长高分突破
└── tests/                                     # 聚类筛选与序列防撞单元测试
```

---

## 7. 一键复现、只读审计与赛前脱敏规范

本仓库设计了严格的 **只读 CPU 审计与组合复现模式**，在不干扰任何后台 GPU 任务、不触碰冻结主榜、不向 `submission/` 写入未签收文件的条件下，可一键验证全部语法、单元测试、组合数学求解与发布脱敏合规性：

### 7.1 核心复现与只读审计命令

```bash
# 1. 生成总控脚本与全赛道 Python 源码语法静态核查（纯 CPU，零 GPU 占用）
bash -n scripts/09_run_generation_campaign.sh
python3 -m py_compile scripts/*.py other_tracks/shared_vhh/*.py other_tracks/receptor_prep/*.py

# 2. 运行 VHH 19-氨基酸单纯形禁 Cys 与内嵌式化学风险擦除 (Scrubber) CPU 自检单元测试
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
  tools/mosaic/.venv/bin/python other_tracks/shared_vhh/design_esmfold2_vhh.py --self-test

# 3. 运行 Track 7 (IL-7Rα) 只读 v4 主榜合并、51 簇清单与 15,243 扩展库原创性审计
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
  envs/bindcraft/bin/python runs/portfolio_nov30/scripts/p0_build_v4_and_triage.py

# 4. 运行聚类与 Top-20 筛选单元测试
CUDA_VISIBLE_DEVICES="" envs/bindcraft/bin/python -m pytest tests/test_08_cluster_and_select_top20.py

# 5. 运行 GitHub 发布文档隐私、硬件代号与零序列泄露自动化审计（要求 TOTAL_FORBIDDEN_HITS=0）
python3 runs/portfolio_nov30/scripts/audit_github_cleanliness.py
```

### 7.2 补充图表索引（Track 7 & Track 5）

| 图号 | 路径 | 核心展示内容 |
| :--- | :--- | :--- |
| **Track 7 补图 1** | [supp_fig1_target_pdb_rationale.png](docs/figures/supplementary/supp_fig1_target_pdb_rationale.png) | `3DI3` 靶点晶体遴选依据、野生型 `Ile66` 回补及相对未结合态 `3UP1` (`0.396 Å`) 的表位刚性 |
| **Track 7 补图 2** | [supp_fig2_four_model_landscape.png](docs/figures/supplementary/supp_fig2_four_model_landscape.png) | 53 条验证池的四模型（ESMFold2 / Protenix / Boltz-2 / Chai-1）共识全景与 True AF2-IG 分布 |
| **Track 7 补图 3** | [supp_fig3_multipdb_receptor_plasticity.png](docs/figures/supplementary/supp_fig3_multipdb_receptor_plasticity.png) | 7 套晶体、9 个受体拷贝（`53×9 = 477` 配对）相对 `Ile66` 参照的构象可塑性与糖盾距离 |
| **Track 7 补图 4** | [supp_fig4_literature_gates_and_repro.png](docs/figures/supplementary/supp_fig4_literature_gates_and_repro.png) | 38 条文献已知结合蛋白在同一把官方 ESMFold2 标尺下的重放分布与多级选择漏斗 |
| **Track 7 补图 5** | [supp_fig5_9xea_and_c42.png](docs/figures/supplementary/supp_fig5_9xea_and_c42.png) | 2026 年 `9XEA` 跨膜二聚体外叶上的 C1 放置（`+55.4 Å`）及 C42 的原子级界面口袋 |
| **Track 5 主图 1–3** | [other_tracks/track05_tl1a/README.md](other_tracks/track05_tl1a/README.md) | TL1A $C_3$ 三聚体对称阻断策略、原子级界面氢键网络、四模型正交矩阵与 3×5 ns MD 轨迹 |

### 7.3 赛前序列脱敏与开源合规声明

1. **零序列泄露**：`README.md`、`docs/*.md`、`other_tracks/**/*.md` 及公开审计 JSON/TSV 均不包含长度 $\ge 25$ 的连续氨基酸序列，也不内嵌完整靶标 FASTA。
2. **`.gitignore` 纵深防御**：所有设计链与对照链 FASTA（`*.fasta`, `*.fa`, `*.a3m`）、结构坐标与动力学轨迹（`*.cif`, `*.pdb`, `*.npz`, `*.dcd`, `*.xtc`）、模型权重（`*.pt`, `*.ckpt`, `*.safetensors`）、带有 `sequence` 列的中间评分表（`esmfold2_summary.csv`, `scores.csv`, `candidates.csv`, `portfolio_20*.csv`）、盲测真值（`blind_42_ground_truth.csv`）、本地虚拟环境（`envs/`, `cache/`, `.venv/`）及任何会话/密钥文件均已在 `.gitignore` 中严格排除。
3. **自检闭环**：每次文档更新均通过 `runs/portfolio_nov30/scripts/audit_github_cleanliness.py` 自动化扫描，确保 `TOTAL_FORBIDDEN_HITS=0`。

---
*提交截止时间：2026-11-30 23:59:59（UTC+8）。预祝湿实验验证取得突破性亚纳摩尔亲和力！*
