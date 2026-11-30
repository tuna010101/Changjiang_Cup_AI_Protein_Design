# Multi-Track *De Novo* Protein Binder & VHH Nanobody Design Campaign (Tracks 1–6)

本目录承载 2026“长江杯”全球 AI 蛋白质设计挑战赛除主赛道（Track 7 `IL-7Rα`）以外的全部 **6 个分赛道（5 个 VHH 纳米抗体赛道 + 1 个同源三聚体细胞因子 Minibinder 赛道）** 的完整数据锁、共享生成与精修算法、全长/三聚体官方 ESMFold2 评测、正交验证以及 20 席混合整数线性规划（MILP）组合优化演练。

---

## 1. 六大分赛道战绩与合规总览 (All 6 Additional Tracks Completed)

所有 6 个赛道均已完成 **全长生理受体 / 同源三聚体 + ColabFold 深度 MSA 的官方口径 ESMFold2 评测**，并通过 MILP 组合优化锁定期末 20 席名单（**0 违规，100% 满足 Cys 计数、零化学风险、`Novelty <= 70%` 及序列/CDR 互异硬约束**）：

| 赛道 | 靶点 (`UniProt` / 基准 `PDB`) | 模态与长度区间 | 官方评测全长靶点规模 | 20 席官方 `ipSAE` (`Min / Median / Max`) | 20 席官方 `ipTM` (`Min / Median / Max`) | 同口径文献/晶体阳性对照 `ipSAE` (`ipTM`) | 组合多样性、骨架覆盖与核心技术亮点 |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| **[Track 1](track01_egfr/README.md)** | **EGFR (`ERBB1`, pH 6.0)**<br>`P00533-1` / `6ARU` | VHH 纳米抗体<br>(`122–129 aa`, `2 Cys`) | 全长胞外域 I–IV<br>(`621 aa` + MSA) | `0.5848` / **`0.6461`** / **`0.7614`** | `0.8466` / **`0.8837`** / **`0.9321`** | 晶体 `EgA1` (`4KRO`): `0.7124` (`0.8957`)<br>天然配体 `Epigen`: `0.5532` (`0.6469`)<br>晶体 `9G8` (`4KRP`): `0.1396` (`0.6568`)<br>晶体 `7D12` (`4KRL`): `0.0000` (`0.1084`) | 101 条有效全长候选；**20/20 席 `ipSAE >= 0.5848` 超越天然配体 `Epigen`**；**Top-1 (`0.7614`) 与 Top-2 (`0.7498`) 超越最强晶体对照 `EgA1`**；6 骨架；CDR123 `<=39.39%` |
| **[Track 2](track02_tnfa/README.md)** | **TNF-α (`TNFSF2` 三聚体)**<br>`P01375` / `1TNF` | VHH 纳米抗体<br>(`118–129 aa`, `2 Cys`) | $C_3$ 同源三聚体全长<br>(`157×3 = 471 aa` + MSA) | `0.3580` / **`0.4810`** / **`0.7031`** | `0.8262` / **`0.8493`** / **`0.8942`** | 晶体 `VHH1` (`5M2I`): `0.7446` (`0.8951`)<br>晶体 `VHH3` (`5M2M`): `0.6358` (`0.8731`)<br>晶体 `TNF30` (`8Z8M`): `0.0639` (`0.7897`)<br>晶体 `VHH2` (`5M2J`): `0.0000` (`0.7607`) | 864 条有效候选；12 骨架；CDR123 `<=46.67%`；Novelty `<=69.92%`；**20 席底线 (`0.3580`) 100% 超越晶体对照中位数 (`0.3498`)** |
| **[Track 3](track03_glp1r/README.md)** | **GLP-1R (GPCR Agonist)**<br>`P43220` / `6X18` | VHH 纳米抗体<br>(`119–129 aa`, `2 Cys`) | 全长跨膜 GPCR<br>(ECD+7TM `384 aa` + MSA) | `0.5154` / **`0.6230`** / **`0.7894`** | `0.8368` / **`0.8597`** / **`0.9218`** | 天然 `GLP-1` 肽 `9J1P_5`: `0.5326` (`0.6613`)<br>`6B3J_2`: `0.4717` (`0.7201`)<br>抗 GLP-1R Fab (`5E94/6LN2`): `0.0000–0.0248` | 261 条有效候选；**105aa ECD 直优向 384aa 全长 7TM 受体无损迁移**；**中位数 (`0.6230`) 超越最强晶体对照 `9J1P_5`**；7 骨架；CDR123 `<=36.36%`；Novelty `<=47.83%` |
| **[Track 4](track04_tfr1/README.md)** | **TfR1 (`TFRC`, BBB)**<br>`P02786` / `11QC` | VHH 纳米抗体<br>(`121–129 aa`, `2 Cys`) | 全长胞外域<br>(`672 aa` / 复合物 `797 aa` + MSA) | `0.5446` / **`0.6141`** / **`0.7772`** | `0.8037` / **`0.8611`** / **`0.9334`** | Baker 湿实验阳性晶体 `6WRW_C`: `0.7029` (`0.9396`)<br>`6WRX_C`: `0.6161` (`0.9048`)<br>`6WRV_D`: `0.5519` (`0.8767`)<br>`6OKD_C`: `0.2949` (`0.7093`) | 752 条有效全长唯一候选；10 骨架；**Top-1 (`0.7772`) 超越最强晶体对照 `6WRW` (`0.7029`)，中位数 (`0.6141`) 超越对照中位数 (`0.5840`)**；Novelty `<=48.36%` |
| **[Track 5](track05_tl1a/README.md)** | **TL1A (`TNFSF15` 三聚体)**<br>`O95150` / `2RE9` | *De novo* Minibinder<br>(`61–95 aa`, `0 Cys`) | $C_3$ 同源三聚体全长<br>(`180×3 = 540 aa` + MSA) | `0.4087` / **`0.6495`** / **`0.8032`** *(Boltz-2 max 0.9299)* | `0.4546` / **`0.9324`** / **`0.9670`** *(Boltz-2)* | 天然受体 `DR3` (28 Cys): `0.7746` (`0.8199`)<br>天然诱饵受体 `DcR3` (18 Cys): `0.7036` (`0.8158`)<br>`DcR3_mature` (20 Cys): `0.6784` (`0.7443`) | **零二硫键 (`0 Cys`) Top-1 (`0.8032`) 超越含 28 个 Cys 的天然受体 `DR3` (`0.7746`)**；32/32 `Chain C` 与 6×N-糖盾净空；3×5 ns MD |
| **[Track 6](track06_tnfr1/README.md)** | **TNFR1 (`TNFRSF1A`)**<br>`P19438-1` / `9S3I` | VHH 纳米抗体<br>(`121–129 aa`, `2 Cys`) | 全长胞外域 CRD1–4<br>(`182 aa` + MSA) | `0.6239` / **`0.6845`** / **`0.8692`** | `0.8096` / **`0.8600`** / **`0.9318`** | 天然配体 `LT-α` (`1TNR`): `0.4296` (`0.7383`)<br>冷冻电镜 VHH `DOM1h` (`EMD-60549`): `0.0162` (`0.4275`) | 367 条全长候选；**20/20 席 (`>=0.6239`) 大幅超越天然晶体配体 `1TNR` (`0.4296`)**；8 骨架；CDR123 `<=40.00%`；Novelty `<=67.23%` |

---

## 2. 共享基础设施与核心模块 (`receptor_prep/` & `shared_vhh/`)

| 模块路径 | 核心职责 |
| :--- | :--- |
| `receptor_prep/screen.py` & `sources.py` | 自动化 RCSB PDB 生物组装体（Biological Assembly）接触足迹筛查（`< 5 Å` 重原子距离）、序列与坐标映射、二硫键与 N-糖基化序列子注释、去重已知结合物 Novelty 库构建 |
| `receptor_prep/msa.py` & `score.py` | ColabFold MMseqs2 靶点 MSA 拉取、Chai-1 Parquet 对齐导出、官方公开队口径 ESMFold2 全长评分器封装 |
| `shared_vhh/vhh_esmfold2_lib.py` | **核心引擎**：`BanCdrCysteine` 19-氨基酸单纯形梯度优化器（`batched_simplex_APGM`）、两阶段软/硬退火、离线 CPU-staged `bfloat16` 权重加载（峰值显存 ~17 GB）、以及 **PSSM 信息熵引导的 FR–CDR 全链化学风险自动擦除器 `scrub_liabilities()`** |
| `shared_vhh/design_esmfold2_vhh.py` | VHH 纳米抗体 CDR 从头梯度直优主程序（支持 `Experimental-Fast-Cutoff2025` 与带靶点 `.a3m` MSA 的全长 `biohub/ESMFold2`） |
| `shared_vhh/redesign_crystal_docked_vhh.py` | 面向 RFantibody / IgGM / 早期命中模板的野生型偏置 PSSM 软优化与单/双点突变可开发性精修引擎 |
| `shared_vhh/select_vhh_portfolio.py` | 基于 `scipy.optimize.milp` 的 20 席 VHH 组合优化求解器（强制 `2 Cys`、`0` 化学风险、`Novelty <= 70%`、`CDR123 & CDR3 < 50%` 成对互斥、以及 $\ge 6$ 种独立 VHH 框架覆盖） |
| [hf_vhh_resources.md](hf_vhh_resources.md) | 纳米抗体公开语料（`VHHCorpus-2M`、`SAbDab`、`ProteinBase`）与预训练抗体语言模型调研白皮书 |
