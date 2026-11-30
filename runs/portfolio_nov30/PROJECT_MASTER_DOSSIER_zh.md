# 长江杯 2026 靶点 7（IL-7Rα minibinder）项目总览

编制日期：2026-11-27。本文只记录已落盘结论与现行规则，供 P2 席位筛选和 P3 合规演练追溯。文中不出现任何原始氨基酸序列。

数字来源：`runs/portfolio_nov30/astra_payload/FACTS_zh.md`（2026-11-27 16:40 盘点）、`runs/portfolio_nov30/manifest_51.tsv`、`runs/leaderboard_v4_readonly/master_joined_v4.csv`、`runs/pdb_overfit_check/REPORT_zh.md`、`runs/master_coverage_nov27/COVERAGE_zh.md`、`runs/feasibility/CALIB_GEN_zh.md`。P1 多 seed / AF2-IG 尚未写完时，以本文第 4 节的设计为准，不以空目录冒充结果。

只读边界：不改 `runs/master_leaderboard_v3/master_ranked_v3.csv`，不改 `scripts/16_build_master_v3.py` 与 `scripts/19_surface_mpnn_batch.py`，不向 `submission/` 写任何文件。GPU 进程与 `gpu_pulse.py`（PID 1136）不在本文档的执行路径上。

---

## 1. 项目目标与赛制

目标是为人类 IL-7Rα 胞外段设计可提交的单链 minibinder，并在公开报名队规则下同时过两道关：

1. **入围初筛。** 官方用单次 ESMFold2 ipSAE 排序，决定谁进入湿实验。口径是 biohub ESMFold2，靶点只带 MSA，binder 单序列、无模板，1 个 seed、1 个 diffusion sample。同参数重放 38 条文献已知 binder 时，seed 0 的 |ΔipSAE| 最大约 0.035。文献锚点：AlphaProteo IL7RA_5 复现 0.8884，PXDesign Binder_07 为 0.8434，RFdiffusion 最高 0.8299。
2. **终审排名。** 入围之后只看湿实验实测 KD。计算分不能代替 KD，只能用来提高「20 条里至少出现一条亚纳摩尔 binder」的概率，并降低同骨架一起落空的风险。

赛队身份：**公开报名队**（不是封闭种子队）。截止时间：**2026-11-30 23:59:59（UTC+8）**。

靶点：UniProt P16871-1，Glu21–Asp239，219 aa。设计坐标是 WT 修正晶体 `data/target/3DI3_B_WT_I66.pdb`（作者编号 B46 由晶体 Thr 改回野生型 Ile66）。IL-7 接触表位 16 个作者编号残基：31、33、57、58、59、77、78、79、80、81、82、83、138、139、192、193。

提交硬规（公开队）：

| 项目 | 规则 |
| --- | --- |
| 条数 | 最多 20 条成熟单链；本项目另留 8 条备选，备选不进入 `submission/` |
| 长度与字母 | 40–100 aa，20 种标准氨基酸，无 tag / Fc / 信号肽 |
| 化学与几何 | 0 Cys，0 化学热点（NG/NS/DG/NXS/NXT），0 个 8 Å 内糖基化冲突，IL-7 表位接触 ≥ 8 |
| 已知库 | 覆盖 ≥ 80% 时 identity ≤ 70%（扩展库，不是只对最初 122 条） |
| 跨队 | 覆盖 > 90% 且 100% 相同视为碰撞，必须为 0 |
| 队内 | 两两全局一致性严格 < 0.50，且每个聚类簇最多 1 条 |

全局一致性的操作定义与 `runs/portfolio_nov30/scripts/p0_build_v4_and_triage.py` 相同：`PairwiseAligner(mode=global, match=1, mismatch=0, open_gap=-1, extend_gap=-0.5)`，identity = 精确匹配数 / max(len(a), len(b))。长度比 < 0.35 的对直接记 0。这与 `scripts/16` 里 open_gap=-2 的主榜聚类不是同一套参数；队内防撞以 P0 这套为准，因为簇 6 与簇 178 的 0.5104 就是用它算出来的。

---

## 2. 文件夹与核心管线地图

### 2.1 `data/`

| 路径 | 作用 |
| --- | --- |
| `data/target/` | P16871 序列、`IL7Ra_21_239.fasta`、ColabFold MSA、`3DI3.pdb`、`3DI3_B_clean.pdb`、`3DI3_B_WT_I66.pdb`、`target_analysis.json` |
| `data/novelty_db/` | 最初公开 IL-7Rα minibinder（文献 + RFdiffusion 95 + public extra，合计 122 条唯一序列） |
| `data/experimental/claude_il7ra/` | Claude 90 条湿实验标签，校准 min4 与生成器斜率 |
| `data/experimental/overath_2025/` | 76 条 |
| `data/experimental/proteinbase/` | 33 条 |
| `data/experimental/cao2022/` | 14,922 条 |
| `data/benchmark/` | Adaptyv Blind-42 序列与真值（打分脚本不得读真值；解盲只在 `scripts/05`） |

扩展已知库 = novelty_db 122 + claude 90 + overath 76 + proteinbase 33 + cao2022 14,922 = **15,243** 条唯一序列。审计表：`runs/portfolio_nov30/novelty_expanded_audit.tsv`（当前是 51 个簇代表；库外晋升条要等表里出现对应行才算审计闭合）。

### 2.2 `scripts/01`–`21`

没有 `scripts/09`。`scripts/16` 与 `scripts/19` 冻结，只调用、不改。

| 脚本 | 职责 |
| --- | --- |
| `01_analyze_target.py` | 解析 P16871 与 3DI3，写出靶点 FASTA / clean PDB / 分析 JSON |
| `02_prepare_benchmark_and_novelty.py` | 分开 Blind-42 序列与真值，建立最初 novelty_db |
| `03_fetch_target_msa.py` | ColabFold MMseqs2，缓存靶点 a3m |
| `04_score_candidates.py` | 可恢复的 ESMFold2 / Protenix / Boltz-2 打分（含表位、糖基、ipSAE） |
| `04b_score_esmfold2_official.py` | 官方公开队口径：1 seed、1 sample、无模板、仅靶点 MSA |
| `05_unblind_and_plot.py` | Blind-42 解盲与图（唯一允许读真值的步骤） |
| `06_design_mosaic.py` | Mosaic 从头设计（Protenix 或 Boltz-2 + SolubleMPNN，0 Cys；故意不直接优化 ESMFold2） |
| `07_pyrosetta_interface_score.py` | CPU ref2015 界面分（SC、dG、dSASA、不饱和氢键） |
| `08_cluster_and_select_top20.py` | 早期 ≤20 条筛选与聚类（身份阈值 0.50） |
| `10_rfd3_solublempnn_0cys.py` | RFdiffusion3 骨架上的 CPU SolubleMPNN，省略 Cys |
| `11_local_directed_evolution.py` | PXDesign 冠军的 CPU 定点进化（界面饱和 + FastDesign + 表面 MPNN） |
| `12_boltz2_directed_evolution.py` | 三条 Mosaic-Boltz2 头名的 CPU 进化 |
| `13_cluster_directed_evolution.py` / `13_v2_*.py` | 按簇进化；v2 覆盖更多未进化高分簇 |
| `14_local_developability_audit.py` | CPU 单体可开发性（SAP、packstat、埋藏不饱和氢键、GRAVY、pI） |
| `15_score_chai1_local.py` | 本机 Chai-1（chai_lab 0.6.1，RTX 5090 需要 cu128 轮子） |
| `16_build_master_v3.py` | **冻结。** 主榜 v3 合并。现有主榜 528/528 |
| `17_consensus_rmsd193_audit.py` | 只读：四模型靶点 193 Cα 对齐后的 binder RMSD |
| `18_surface_evolve_front.py` | 五个此前未进化、已过严门亲本的表面 SolubleMPNN |
| `19_surface_mpnn_batch.py` | **冻结。** 表面 MPNN 批处理 |
| `20_step3_mpnn_batch.py` | step3 小步表面 MPNN（每条子代最多改 3 个位点） |
| `21_step3_promote.py` | step3 晋升：ESM 不低于亲本，且 Protenix/Boltz 跌幅不超过 0.02；缺 Chai 不单独否决 |
| `ipsae_utils.py` / `check_novelty.py` | ipSAE 与可开发性、已知库比对的共用函数 |

生成路线在磁盘上的对应关系：`runs/esmfold2_pxdesign_b1|b2|b3*`、`runs/esmfold2_mosaic_boltz2*`、`runs/esmfold2_mosaic_protenix*`、`runs/esmfold2_bindcraft_*`、`runs/esmfold2_rfd3*`、`runs/esmfold2_directed_evo_*` 与 `runs/directed_evo_*`，正交分在 `runs/orthogonal_*`，Chai 在 `runs/chai1_*`，云端 VenusG/NetSolP 在 `runs/cloud_submissions_nov25/`。

### 2.3 核心资产

| 路径 | 状态 |
| --- | --- |
| `runs/master_leaderboard_v3/master_ranked_v3.csv` | 528 行唯一 `design_id`。冻结，禁止改写 |
| `runs/leaderboard_v4_readonly/master_joined_v4.csv` | 只读合并。528/528 齐 ESMFold2 + Protenix + Boltz-2 + Chai-1，并挂上 PXDesign 服务器指标与云端可开发性 |
| `runs/portfolio_nov30/manifest_51.tsv` | 84 条严门四模型命中里，51 个独立簇各 1 名代表（按官方 ipSAE、Chai、min3 排序后每簇取首） |
| `runs/portfolio_nov30/p1_pool_53.fasta` | 51 代表 + 库外晋升 `t3c016__r2step_2`、`c036__mpnn_surf_8` |
| `runs/portfolio_nov30/novelty_expanded_audit.tsv` | 51 代表对 15,243 库的覆盖/身份/跨队结论 |
| `runs/portfolio_nov30/outsider_triage.tsv` | 主榜外 ESM ≥ 0.85 且洁净的 122 条分诊：74 条与 51 簇同簇，仅 2 条新簇进入 53 人池（`r11c088__mpnn_surf_8` 已因 Chai 崩盘淘汰） |
| `runs/pdb_overfit_check/` | 表位过拟合核查 |
| `runs/feasibility/` | Claude 90 与 Blind-42 校准 |
| `runs/directed_evo_r4_to_r10/STATUS_zh.md` | 表面进化第 4–10 轮触顶记录 |

P2/P3 演练只写在 `runs/portfolio_nov30/` 下：`funnel_report.tsv`、`slate_proposal_20.tsv`、`alternates_8.tsv`、`pack_drill/`。脚本是 `runs/portfolio_nov30/scripts/p2_build_portfolio_and_drill.py`。

---

## 3. 关键里程碑与已定案结论

### 3.1 PDB 无表位过拟合

`3DI3_B_WT_I66.pdb` 相对原始 3DI3 B 链，作者编号 17–209 只有 B46 从 Thr 换成 Ile；该位点 Cα RMSD 为 0.000 Å，三个热点（Val58、Leu80、Tyr139）侧链重原子 RMSD 也是 0.000 Å。未结合配体的 3UP1 链 A（2.15 Å）在 16 个 IL-7 接触残基上相对 I66 的 Cα RMSD 为 **0.396 Å**。主榜物理分前 8 名的 ESMFold 靶点 193 Cα 偏差中位数约 0.5 Å，最大偏差落在高 B 因子环，不是三个热点一起被挪走。结论：**没有表位级过拟合**。设计继续用 I66 文件。

### 3.2 定向进化 r1–r13 触顶，簇 88 四模型分化

表面定向进化做到 r12，r13 的 step3 也已做完。继续改序列不再同时抬升四个模型。簇 88 相对母本净改 7/68：ESMFold2 ipSAE 升到 0.8549（+0.0265），Protenix 持平（约 0.795），Boltz-2 min 从 0.804 降到 0.761，Chai 从 0.679 掉到 0.428。库外分诊里的 `r11c088__mpnn_surf_8` 因此淘汰。簇 6 停在 0.8942，后续轮次没有稳定超过亲本。**已决定止损：不再新开进化，也不再大规模生成。**

### 3.3 Claude 90 与 Blind-42

Claude IL-7Rα 90 条湿实验：min4 ≥ 0.80 的结合率是 25/34（73.5%）。按生成器看十维概率每升高 0.10 的结合率增幅，PXDesign 最陡（+26.9 个百分点），BoltzGen 10/15 全部落在高箱，RFdiffusion3 较弱（5/19）。这是样本内描述，不是新的硬阈值。

Adaptyv Blind-42：高分段仍有纯序列指标和单体指标剔不掉的假阳性；跨实验室一致率约 0.72。因此 VenusG Tm、NetSolP、SAP、GRAVY 只作软信息，不单独否决一条已经过四模型硬门的候选。

物理分前 100 的文献骨架门（PXDesign 自己的 20 条）：AF2 binder RMSD < 1 Å 为 20/20，Protenix binder pTM > 0.88 为 19/20，但 AF2-IG ipAE < 7 只有 1/20，pLDDT > 0.9 只有 8/20。**ipAE < 7 会误杀 PXDesign 真阳性，禁止当作硬淘汰。**

### 3.4 主榜 528/528 解锁 51 个洁净高共识簇

远端 `orthogonal_gap_nov26`（497）与 Chai 补缺（本机 + 远端各 253）合并进只读 v4 之后，528 条全部具备 ESMFold2、Protenix、Boltz-2、Chai-1。

严门 + 四模型硬门（0 Cys、0 化学热点、0 糖基冲突、表位接触 ≥ 8、40–100 aa、当时已知同源 ≤ 0.70、ptx_min ≥ 0.75、btz_min ≥ 0.75、Chai ipTM ≥ 0.60）命中 **84 条、51 个簇**。其中 **34 个簇**是这次补缺前主榜缺分、现在才解锁的。代表清单与路线、长度、分数见 `manifest_51.tsv`（51 行，不含序列）。

51 个代表的路线供给（manifest 实测）：PXDesign B1/B1-rest/B2/B3 共 33 条，Directed Evolution 7 条，BindCraft 5 条，Mosaic-Boltz2 4 条，Mosaic-Protenix 1 条，evo rfd3 1 条。长度带：≤70 为 9，71–80 为 20，81–90 为 10，≥91 为 12。P2 脚本按设计 ID 与路线把 Directed Evolution 子代归回亲本生成器（`boltz2_*` → Mosaic-Boltz2，`il7ra_*_l<数字>_s<数字>` → BindCraft，`*_rank_*` / `run_0_il7ra_*` → PXDesign，路线写明 rfd3 → Other）。

### 3.5 扩展库 15,243：51/51 原创性通过

`novelty_expanded_audit.tsv`：51/51 `pass_official_70`，51/51 `pass_cross_team_100`。覆盖 ≥ 80% 时的最高 identity 是 **0.6349**（低于 0.70）。两条库外晋升的 P0 记录是 max identity 0.5735 与 0.5781；它们还没有写进审计 TSV，P2 在缺行时把原创性标成 pending，不放进硬通过池。

### 3.6 簇 6 与簇 178：0.5104 碰撞红灯

51 个代表里只有一对全局一致性 ≥ 0.50：

- 簇 6：`il7ra_wide_L80_rank_1__mpnn_surf_4`（Directed Evolution，80 aa，官方 ipSAE 0.8929）
- 簇 178：`run_0_il7ra_b3_wide_L96_chunk3_sample_103_seq0_seq0_sample_0`（PXDesign B3，96 aa，官方 ipSAE 0.8375）

一致性 **0.5104**。两簇编号不同，只靠「每簇 ≤ 1」拦不住。P2 同时用三道锁：全局一致性 ≥ 0.50 互斥、同一 `cluster_id` 互斥、以及簇号 {6, 178} 的显式红灯互斥。

---

## 4. 正在运行的 P1 全量验证（53 条池）

池子是 `p1_pool_53.fasta`。P1 的任务是把单次分数变成可估计波动的分布，并补上统一的 AF2 结构门。设计（见 `scripts/run_local_5090_p1.sh` 与 `scripts/run_remote_5090_p1.sh`）如下，完成前演练状态保持 `partial`。

| 执行面 | 内容 | 落盘 |
| --- | --- | --- |
| 本机 RTX 5090 | 官方口径 ESMFold2，seed 0–4（seed 0 重放 + 4 个新 seed） | `p1_esm_s{0,1,2,3,4}/esmfold2_summary.csv` |
| 本机 RTX 5090 | 统一 AF2-IG：模板为掩模后的 `3DI3_B_WT_I66.pdb`，model 1 与 2，3 次 recycle；复合物 ipTM / ipAE / binder pLDDT；单体 pTM / pLDDT / Rg；单体对复合物 Cα RMSD；AF2 对 ESMFold 的靶点对齐 binder RMSD | `p1_af2ig/af2ig_summary.csv` |
| 远端 RTX 5090 | `c036__mpnn_surf_8` 的 seed 0 Protenix / Boltz-2 / Chai-1；全池 seed 1 与 seed 2 的 Protenix+Boltz-2，以及 seed 1 与 seed 2 的 Chai-1。51 代表的 seed 0 沿用 v4 已有正交分与 Chai | `p1_c036_s0/`、`p1_orth_s{1,2}/orthogonal_summary.csv`、`p1_chai_s{1,2}/chai1_summary.csv` |
| 云端 | 已有 VenusG 会话收获，并为新解锁簇补 VenusG Tm 与 NetSolP | `venus_harvest/*.tsv`（有新文件就覆盖缺口） |
| 独立审查 | Astra 读 `astra_payload/FACTS_zh.md` 写评估；Grok 4.7 负责席位数学与本演练脚本。Astra 的 `EVAL_zh.md` 截至本文编制时尚未落盘 | `astra_payload/` |

P1 汇总指标（脚本已按此读取，文件缺失则退回 v4 并记来源）：

- ESM：`esm_n_seeds`、`esm_min`、`esm_mean`、`esm_std`（n≥2 用样本标准差）、`esm_lcb = esm_mean - 1.5 * esm_std`
- Protenix / Boltz-2：每个 seed 先取 min(binder→target, target→binder)，再跨 seed 得 `ptx_min_mean` / `ptx_min_worst`、`btz_min_mean` / `btz_min_worst`
- Chai-1：`chai_mean` / `chai_min` / `chai_std`
- AF2 灾难解体：`af2_mono_vs_cplx_rmsd > 3.0 Å`，或复合物 ipTM < 0.20，或 AF2 表位接触均值 < 4。**不使用 ipAE < 7。** AF2 表还不存在时该门为 pending，不淘汰。

结构表位审计 `p1_structural_audit.tsv` 与 `epitope_jaccard_matrix.csv` 也尚未生成。对冲层在它们到达之前用「生成器是否不同 + 长度带是否不同 + 1 − 全局一致性」作临时距离，并在表里标 `epitope_metric=surrogate`。两份表一到，同一条命令会改用 Jaccard 距离。

---

## 5. P2 公开报名队 20+8 席位规则

脚本：`runs/portfolio_nov30/scripts/p2_build_portfolio_and_drill.py`。解释器：`envs/bindcraft/bin/python`。只走 CPU（`CUDA_VISIBLE_DEVICES=""`，`JAX_PLATFORMS=cpu`，进程 nice +10）。

硬门（全部为 pass 才进入可选拔池；pending 不等于 pass，唯 AF2 在文件缺失时允许 pending）：

1. 0 Cys，0 化学热点，0 糖基化冲突，表位接触 ≥ 8
2. 40–100 aa，序列只用 20 种标准氨基酸
3. 扩展库：有审计行则要求 `pass_official_70` 且 `pass_cross_team_100`；无审计行则 pending
4. `ptx_min_worst ≥ 0.75`，`btz_min_worst ≥ 0.75`，`chai_mean ≥ 0.60`（多 seed 未齐时用已有 seed，含 v4 的 seed 0）
5. 若已有 AF2-IG 行：单体–复合物 RMSD ≤ 3.0 Å 且复合物没有散掉；禁止用 ipAE 硬杀

席位结构：**6 冲线 / 8 高共识 / 6 对冲**，另 **8 备选**。

| 层 | 人数 | 排序目标 |
| --- | --- | --- |
| 冲线 | 6 | 官方 ipSAE 的 `esm_lcb`（单 seed 时 LCB 退化为该次 ipSAE）。这一层对着「单次 ESMFold2 入围」 |
| 高共识 | 8 | `min(保守 ESM, ptx_min_worst, btz_min_worst, chai_mean)`，平手再看 physics_score。这一层对着湿实验 KD；Claude 上 min4 ≥ 0.80 的结合率是 73.5%，但这里不把 0.80 写成新硬门 |
| 对冲 | 6 | 在仍满足硬门与配额可行性的前提下，最大化与前 14 席的表位 Jaccard 距离；已选对冲席之间再加 0.35 倍互距，避免 6 条挤在同一表位邻域 |
| 备选 | 8 | 硬门通过、与 20 席以及彼此的一致性 < 0.50、簇不冲突。按共识分排序，不受生成器上限约束，便于临场替换 |

配额（对 20 席，不对备选）：

- 生成器：PXDesign 4–8，Mosaic-Boltz2 2–4，BindCraft 2–4，Mosaic-Protenix ≥ 1（前提是至少一条过硬门），RFdiffusion 旁支不设最低
- 长度：≤70 至少 2，71–80 至少 5，81–90 至少 3，≥91 至少 3
- 每簇 ≤ 1，队内两两一致性严格 < 0.50，簇 6 与簇 178 不得同选

供给约束（必须写明，否则 20 席在数学上排不满）：Protenix 过硬门的代表目前只有簇 105 一条，rfd3 旁支只有簇 10 一条。名义上限 8+4+4 再加这 2 条是 18。脚本的固定让步是：先把 PXDesign 上限从 8 每次加 1，直到名义上限下的可容纳人数 ≥ 20 或该家族库存用尽；仍不够再按 Mosaic-Boltz2、BindCraft、Mosaic-Protenix、Other 的顺序同样加。溢出席在表里标 `quota_overflow`，合规报告单列，不假装仍落在 4–8 的闭区间里。某个家族库存低于最低配额时，最低配额降到库存，并记 `quota_min_unmet`，不编造候选。

重跑（P1 齐了以后原命令再跑一次即可，不必改代码）：

```bash
CUDA_VISIBLE_DEVICES="" /root/autodl-tmp/changjiang/envs/bindcraft/bin/python \
  /root/autodl-tmp/changjiang/runs/portfolio_nov30/scripts/p2_build_portfolio_and_drill.py
```

烟雾演练加 `--dry_run_mode`。两种模式都只写 `runs/portfolio_nov30/` 与 `pack_drill/`，都不写 `submission/`。输入缺文件时 `portfolio_status=partial`；五份 ESM seed、AF2-IG、三 seed 正交、三 seed Chai 都覆盖全池后变为 `complete`。

---

## 6. P3 提交前合规核查清单

正式拷贝到 `submission/` 之前，逐项核对。演练结果写在 `pack_drill/COMPLIANCE_DRILL_zh.md`，不代替人工终签。

1. 名单恰好 20 条，与 `pack_drill/candidates_20_drill.fasta` 的头一一对应；FASTA 只存在于 `pack_drill/`。
2. 每条 40–100 aa，20 种标准氨基酸，单链，无 tag / Fc / 信号肽。
3. 0 Cys，0 化学热点，0 糖基化冲突，IL-7 表位接触 ≥ 8。洁净列来自 v4 或 P1 ESM 摘要；库外条在 P1 摘要到达前不得仅凭记忆放行。
4. `novelty_expanded_audit.tsv` 中该 `design_id` 为 `pass_official_70` 且 `pass_cross_team_100`。最高身份不超过 0.70。缺行 = 未通过。
5. 队内两两全局一致性的最大值严格 < 0.50；`cluster_id` 无重复；簇 6 与簇 178 不同时在榜。
6. `ptx_min_worst ≥ 0.75`，`btz_min_worst ≥ 0.75`，`chai_mean ≥ 0.60`。`portfolio_status=partial` 时这些数仍是 v4 单次或未齐 seed，**不能当最终提交依据**。
7. 已有 AF2-IG 的条目：`af2_mono_vs_cplx_rmsd ≤ 3.0` 且复合物未解体。任意条目的否决理由里不得出现 ipAE。
8. 生成器人数落在第 5 节的区间内，或溢出已被 `quota_overflow` 点名且有供给计算。Protenix 若有人过硬门则至少 1 席。
9. 长度带最低配额满足。
10. 层级人数为 6 / 8 / 6，备选 8。对冲层距离来源是 Jaccard 还是 surrogate，报告里要写明。
11. VenusG / NetSolP 只作备注，不作为临时删人依据。
12. 漏斗表、席位表、备选表、合规 Markdown、标准输出都不含长度 ≥ 40 的纯氨基酸串。序列只留在演练 FASTA。
13. 确认没有改主榜 v3、`scripts/16`、`scripts/19`，也没有创建 `submission/` 下的新文件。
14. 截止 2026-11-30 23:59:59（UTC+8）前由人签一次：P1 已是 `complete`，Astra 评估已读，溢出配额已被接受或已改规则后重跑。

---

## 7. 当前判断（截至编制时）

计算生成阶段已经收口。剩下的不确定性是单次 ESMFold2 的约 0.035 波动、四模型不一致（簇 88 是样本）、以及同表位骨架一起失败。P1 用来量化前两件事；P2 用 6/8/6 和表位距离处理第三件；P3 用来防止把 partial 演练误提交。

在 P1 文件到齐之前，`p2_build_portfolio_and_drill.py --dry_run_mode` 的产出是演练，不是最终 20 人名单。
