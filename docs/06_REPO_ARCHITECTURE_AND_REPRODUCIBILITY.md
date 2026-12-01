# Repository map and how to recompute the tables | 目录、脚本与复现

本页是发布索引。它不改 `scripts/16`、`scripts/19`，不改主榜，不向 `submission/` 写文件。含机器代号、地址或密钥的外壳脚本可以留在本地，公开索引只列 Python 入口。

---

## 1. 顶层

```text
changjiang/
├── README.md                      中文首页（主图 1–4 与补充图 S1–S5）
├── README_en.md                   英文版首页
├── .gitignore
├── docs/                          本套说明、主图与补充图
├── scripts/                       01–21、09 总控、共用函数
├── data/
│   ├── target/                    P16871、3DI3、I66 修正、MSA
│   ├── novelty_db/                95 + 25 + 2 条公开对照
│   ├── experimental/              Claude 90、Overath 171 行标签、ProteinBase、Cao 2022
│   └── benchmark/                 盲测序列与答案分文件
├── figures/                       成图原件
├── runs/
│   ├── literature_read/           七篇读后笔记与物理前 100 骨架门
│   ├── literature_ipsae_repro/    38 条文献结合蛋白的 ESMFold2 重放
│   ├── leaderboard_v4_readonly/   528 行只读合并
│   ├── master_leaderboard_v3/     冻结主榜
│   ├── master_coverage_nov27/     合并前的缺分盘点
│   ├── portfolio_nov30/           20 席、53 人池、10 ns 摘要、9XEA
│   ├── pdb_overfit_check/         表位过拟合核查
│   ├── feasibility/               90 条与盲测 42 条的校准
│   ├── directed_evo_r4_to_r10/    第 4–10 轮状态
│   ├── evo_queue/                 表面大改协议
│   ├── esmfold2_*/                官方口径打分
│   ├── orthogonal_*/              Protenix 与 Boltz-2
│   ├── chai1_*/                   Chai-1
│   └── analysis/                  早期笔记；10 ns 不从这里引用
├── other_tracks/                  Tracks 1–6 全赛道代码与无序列合规审计
│   ├── README.md                  六大分赛道导航与战绩总览
│   ├── hf_vhh_resources.md        公开 VHH 数据集与预训练模型索引
│   ├── receptor_prep/             跨赛道通用受体筛查、MSA 拉取与几何评分模块
│   ├── shared_vhh/                19-AA 禁 Cys 单纯形 APGM、内嵌式风险擦除与 MILP 组合求解器
│   ├── track01_egfr/              Track 1: EGFR (pH 6.0) VHH 设计与 20 席审计
│   ├── track02_tnfa/              Track 2: TNF-α 同源三聚体 VHH 设计与 6 套框架定义
│   ├── track03_glp1r/             Track 3: GLP-1R 激动剂 VHH (105aa ECD -> 384aa 全长)
│   ├── track04_tfr1/              Track 4: TfR1 (11QC apical_crown -> 672aa 全长)
│   ├── track05_tl1a/              Track 5: TL1A 同源三聚体 Minibinder (540aa + 3×5 ns MD)
│   └── track06_tnfr1/             Track 6: TNFR1 (CRD2/CRD3 34 热点) VHH 设计与审计
├── tests/                         聚类筛选的单元测试
└── tools/                         本地生成代码；虚拟环境不提交
```

`envs/`、`cache/`、`logs/`、`stdout`、`submission/` 不进入版本库。权重、坐标、轨迹、FASTA 和带序列列的摘要表也不进入。发布图是 `docs/figures/main_fig0_pipeline_architecture.png`、`main_fig1_evolution_ingenuity.png`、`main_fig2_hero_atomic_binding.png`、`main_fig3_peak_valley_map.png`，以及 `docs/figures/supplementary/supp_fig1_target_pdb_rationale.png` 到 `supp_fig5_9xea_and_c42.png`。同名 PDF 放在同一目录。

总览稿里曾写「没有 `scripts/09`」。磁盘上有 `scripts/09_run_generation_campaign.sh`。它是生成总控，直接执行会启动结构模型。审计只做 `bash -n`。

---

## 2. `scripts/01`–`21`

| 脚本 | 作用 |
| --- | --- |
| `01_analyze_target.py` | 解析 P16871 Glu21–Asp239 与 3DI3，写靶点 FASTA、clean PDB 和分析 JSON |
| `02_prepare_benchmark_and_novelty.py` | 把盲测 42 条的序列和答案分开，建立最初 novelty 库 |
| `03_fetch_target_msa.py` | 为靶点拉取并缓存 a3m |
| `04_score_candidates.py` | 可恢复的 ESMFold2 / Protenix / Boltz-2 打分，含表位、糖基和 ipSAE |
| `04b_score_esmfold2_official.py` | 公开报名队口径：1 seed、1 sample、无模板、仅靶点 MSA |
| `05_unblind_and_plot.py` | 唯一允许读取盲测答案的步骤，并出图 |
| `06_design_mosaic.py` | Mosaic 从头设计。序列模型不直接优化 ESMFold2 |
| `07_pyrosetta_interface_score.py` | CPU，ref2015 界面分 |
| `08_cluster_and_select_top20.py` | 早期至多 20 条的过滤与聚类 |
| `09_run_generation_campaign.sh` | 生成轮换总控。准备阶段只做语法检查 |
| `10_rfd3_solublempnn_0cys.py` | RFdiffusion3 骨架上的 CPU 序列设计，省略 Cys |
| `11_local_directed_evolution.py` | PXDesign 冠军的 CPU 定点进化 |
| `12_boltz2_directed_evolution.py` | 三条 Mosaic-Boltz2 头名的 CPU 进化 |
| `13_cluster_directed_evolution.py` | 按簇进化 |
| `13_v2_cluster_directed_evolution.py` | 覆盖更多尚未进化的高分簇 |
| `14_local_developability_audit.py` | CPU 单体可开发性：SAP、packstat、埋藏不饱和氢键、GRAVY、pI |
| `15_score_chai1_local.py` | Chai-1 |
| `16_build_master_v3.py` | **冻结。** 主榜 v3。现有主榜 528 行 |
| `17_consensus_rmsd193_audit.py` | 只读：四模型把靶点 193 个 Cα 对齐后的 binder RMSD |
| `18_surface_evolve_front.py` | 五个此前未进化、已过严门的亲本，只改表面 |
| `19_surface_mpnn_batch.py` | **冻结。** 表面序列批处理 |
| `20_step3_mpnn_batch.py` | 小步表面重设计 |
| `21_step3_promote.py` | 小步晋升：ESM 不低于亲本，Protenix/Boltz-2 跌幅不超过 0.02 |
| `ipsae_utils.py` | ipSAE 共用函数 |
| `check_novelty.py` | 已知库比对共用函数 |

`16` 与 `19` 只调用、不修改。聚类用的空位罚分在主榜和在 51 人互斥里不是同一套：队内防撞以 `p0_build_v4_and_triage.py` 的全局比对为准（match 1，mismatch 0，open −1，extend −0.5；长度比 < 0.35 记 0）。簇 6 与簇 178 的 0.5104 是用这套算的。

---

## 3. `runs/portfolio_nov30`

| 路径 | 作用 |
| --- | --- |
| `scripts/p0_build_v4_and_triage.py` | 只读合并 v4、51 人清单、15,243 库审计、库外分诊 |
| `scripts/p1_score_af2ig.py` | 53 条池的 AF2-IG 复合物与单体 |
| `scripts/p1_multipdb_pairing.py` | 七套晶体、九个拷贝、53×9 配对 |
| `manifest_51.tsv` | 51 行，无序列 |
| `novelty_expanded_audit.tsv` | 51 行原创性 |
| `outsider_triage.tsv` | 122 行库外分诊，无序列 |
| `multi_pdb_panel/receptor_conformers_landscape.tsv` | 九拷贝塑性 |
| `multi_pdb_panel/multipdb_candidate_summary_53.tsv` | 53 行摘要 |
| `multi_pdb_panel/multipdb_pairing_53x9.tsv` | 477 行配对 |
| `PROJECT_MASTER_DOSSIER_zh.md` | 席位规则与冻结边界 |
| `p1_esm_s0`–`s4` | 各种子官方 ESMFold2，目前各 53 行 |
| `p1_af2ig` | AF2-IG 摘要，目前 53 行 |
| `p1_orth_s1` | Protenix 与 Boltz-2 的 seed 1，53 行 |
| `p1_c036_s0` | 库外晋升条的 seed 0 正交与 Chai-1，各 1 行 |

同一目录下还有带内部流程代号的启动外壳，以及 FASTA。FASTA 被忽略。外壳里的机器代号和任何地址都不写入本页。席位演练脚本若尚未落盘，就不要把总览里的计划文件名当成已经能跑的命令。

---

## 3.5 `other_tracks/`（Tracks 1–6 核心入口）

| 路径 | 作用 |
| --- | --- |
| `receptor_prep/screen.py` / `sources.py` | 自动筛查 RCSB PDB 生物组装体 `<5 Å` 接触足迹，输出结构接触 JSON 与去重 Novelty 库 |
| `receptor_prep/msa.py` / `score.py` | 拉取 ColabFold 靶点 MSA，生成 Chai Parquet，并执行官方口径全长/多聚体 ESMFold2 评分 |
| `shared_vhh/vhh_esmfold2_lib.py` | 19-AA 禁 Cys 单纯形 (`BanCdrCysteine`)、双阶段退火 (`batched_simplex_APGM`) 与 PSSM 熵引导化学风险擦除 (`scrub_liabilities`) |
| `shared_vhh/design_esmfold2_vhh.py` | VHH 纳米抗体 CDR 从头梯度直优主程序（支持 `--self-test` 纯 CPU 自检与 `--use-full --target-msa`） |
| `shared_vhh/redesign_crystal_docked_vhh.py` | 偏向野生型模板的 PSSM 软优化与单/双点突变可开发性精修 |
| `shared_vhh/select_vhh_portfolio.py` | 基于 SciPy MILP 的 20 席 VHH 组合优化求解器（写出无序列的 `audit.json`） |
| `track01_egfr/scripts/` | EGFR (`P00533-1`) PDB 筛查、MSA、全长 621aa 评分与 pH 6.0 His–Asp/Glu 静电几何 (`egfr_geometry.py`) |
| `track02_tnfa/scripts/` | TNF-α (`P01375`) 三聚体几何 (`tnfa_trimer_geometry.py`)、6 套零风险 VHH 框架构建 (`02b_build_vhh_frameworks.py`)、Protenix/Boltz-2 VHH 直优 |
| `track03_glp1r/scripts/` | GLP-1R (`P43220`) 105aa ECD 向 384aa 全长 7TM 受体迁移评分与激活态/失活态刚体碰撞核查 (`glp1r_geometry.py`) |
| `track04_tfr1/scripts/` | TfR1 (`P02786`) `11QC` 顶端结构域 `apical_crown` 17 热点验证与 672aa 全长受体评分 (`tfr1_geometry.py`) |
| `track05_tl1a/scripts/` | TL1A (`O95150`) 540aa 三聚体 $C_3$ 循环置换净空核查 (`03g_c3_perm_geometry.py`)、R1 表面挽救、3×5 ns OpenMM MD 与 MILP 20 席演练 (`12_tl1a_mip_portfolio_drill.py`) |
| `track06_tnfr1/scripts/` | TNFR1 (`P19438-1`) 182aa 全长 CRD1–CRD4 接触分解 (`tnfr1_geometry.py`) 与官方评分 |

---

## 4. 数据从哪来到哪去

1. `scripts/01` 从 UniProt 与 3DI3 写出靶点描述。作者 46 相对野生型差一个残基，这一事实写在 `data/target/target_analysis.json` 的差异字段里；设计坐标用 I66 修正。JSON 里有全长靶序列，该文件不应当作公开文本粘贴。
2. `scripts/02` 把盲测答案与序列拆开。答案文件被 `.gitignore` 排除。
3. `scripts/03` 缓存靶点 MSA。`*.a3m` 不提交。
4. 生成经 `06`、`09`、`10` 与 BindCraft / RFdiffusion3 目录进入 `runs/gen_*` 与随后的 `runs/esmfold2_*`。
5. `04` 与 `04b` 写 ESMFold2。`04` 的正交模式写 Protenix 与 Boltz-2。`15` 写 Chai-1。
6. `07` 与 `14` 在 CPU 上写界面分和单体可开发性。
7. `16` 合并冻结主榜。此后只许另写 `runs/leaderboard_v4_readonly/`。
8. `p0` 在不改主榜的前提下挂上四模型、PXDesign 服务器指标和外部可开发性注释，并做 51 簇与原创性。
9. `p1_multipdb_pairing.py` 把 53 条姿势放到九个拷贝上。多种子 ESMFold2 仍走 `04b`。
10. `05` 只在需要对照盲测图时读取答案。

显式溶剂生产的入口是 `runs/portfolio_nov30/scripts/run_openmm_complex_md.py`，默认 10 ns。最终入选 20 席及对照候选已完成 10 ns 生产模拟并写入 `runs/portfolio_nov30/p1_md_openmm/md_summary.csv`（不含序列列，20/20 席位通过稳定性核验）。9XEA 的 20×15 膜高在 `runs/portfolio_nov30/exp_9xea_tmd/9xea_membrane_ensemble_20x15.tsv`，V253G 对照在 `9xea_folding_summary.tsv`。

---

## 5. 可复现命令

语法检查，不生成：

```bash
bash -n scripts/09_run_generation_campaign.sh
```

只读重建清单与审计：

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
  envs/bindcraft/bin/python \
  runs/portfolio_nov30/scripts/p0_build_v4_and_triage.py
```

发布文本的自检（禁止硬件代号、内部流程代号、外部预测服务商品名、连续氨基酸串）：

```bash
envs/bindcraft/bin/python \
  runs/portfolio_nov30/scripts/audit_github_cleanliness.py
```

官方 ESMFold2 与 AF2-IG 的参数以 `04b` 和 `p1_score_af2ig.py` 的命令行帮助为准：seed、靶点 FASTA、靶点 a3m、掩模后的 I66 坐标、两个 AF2 模型、3 次 recycle。这两步不是纯 CPU 刷新，本索引不把它们写成默认的一键任务。

单元测试只覆盖早期聚类筛选：

```bash
envs/bindcraft/bin/python -m pytest tests/test_08_cluster_and_select_top20.py
```

解释器路径取决于本地 `envs/`。环境本身不随仓库分发。

---

## 6. 脱敏与不提交清单

`.gitignore` 至少排除：

| 类别 | 规则 |
| --- | --- |
| 凭证与会话导出 | 根目录的认证导出压缩包、`*.key`、`*.pem`、`*.env`、私钥文件名 |
| 私有 PDF | `GPT-6-Protein-Biology.pdf` |
| 环境与缓存 | `envs/`、`cache/`、`logs/`、`stdout`、`*.log`、`*.pid` |
| 提交目录 | `submission/` |
| 结构与轨迹 | `*.cif`、`*.pdb`、`*.npz`、`*.dcd`、`*.xtc`、`*.trr` |
| 压缩包与权重 | `*.tar`、`*.tar.gz`、`*.zip`、`*.pt`、`*.ckpt`、`*.safetensors` |
| 序列与 MSA | `*.fasta`、`*.fa`、`*.a3m` |
| 带序列列的表 | `runs/**/esmfold2_summary.csv`、正交与 Chai-1 摘要、冻结主榜与 v4 的 csv |
| 盲测答案 | `data/benchmark/blind_42_ground_truth.csv` |
| 实验标签表 | `data/experimental/**/*.csv` |

可以提交的是：本套 Markdown、无序列的 TSV 清单、`docs/figures` 的三张主图和五张补图（含同名 PDF）、`scripts/` 下不含密钥的源码，以及 `tests/`。提交前用第 5 节的自检扫 `README.md` 与 `docs/`。自检不管 `.gitignore` 自身。

赛前不把设计链放进 `submission/`。当前 20 席写在 `runs/portfolio_nov30/slate_proposal_20.tsv`：多种子矩阵在 `funnel_report.tsv` 里已是 ESMFold2 五个 seed、Protenix / Boltz-2 / Chai-1 各三个 seed，True AF2-IG 五门标记是 50/53。复制进 `submission/` 仍由人来做，并且不把序列贴进 Markdown。簇 6 与簇 178 的全局一致性 0.5104 仍是互斥项，定义见第 2 节。
