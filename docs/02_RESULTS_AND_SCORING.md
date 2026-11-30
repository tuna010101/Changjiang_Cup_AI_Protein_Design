# Scores, gates, and the 53-design pool | 全库打分与 53 条验证池

数字来自 2026-11-27 的只读重数，以及 2026-11-28 已经落盘的席位、True AF2-IG、10 ns 摘要和 9XEA 膜高。主榜原件 `runs/master_leaderboard_v3/master_ranked_v3.csv` 未改。序列列不出现在本页。主图是 `docs/figures/main_fig1_evolution_ingenuity.png`、`main_fig2_hero_atomic_binding.png`、`main_fig3_peak_valley_map.png`；四模型全景、受体塑性和文献漏斗在 `docs/figures/supplementary/supp_fig2_four_model_landscape.png`、`supp_fig3_multipdb_receptor_plasticity.png`、`supp_fig4_literature_gates_and_repro.png`。

---

## 1. 生成库有多大

`runs/esmfold2_*/esmfold2_summary.csv` 共 43 个文件、3,713 行。去掉三个基准源（文献重放、盲测集、带标签实验）之后，唯一 `design_id` 为 **3,513**。主榜 528 个编号全部包含在这 3,513 里，故库外唯一编号是 **2,985**。三个基准源另有 144 个唯一编号，不计入生成库。

早期事实稿写过「全库 3,648」和「库外 3,120」。本次按 `design_id` 去重后对不上这两个数，发布口径用 3,513 与 2,985。3,713 行高于 3,513，差额是跨文件重复，不是另一批设计。

主榜 528 条的路线计数：

| 路线 | 条数 |
| --- | ---: |
| PXDesign B2 | 91 |
| Directed Evolution | 86 |
| PXDesign B3 | 71 |
| BindCraft Core | 65 |
| PXDesign B1 rest360 | 63 |
| PXDesign B1 | 40 |
| RFdiffusion3 | 22 |
| Mosaic-Boltz2 | 20 |
| Mosaic-Boltz2 Wide | 18 |
| evo rfd3 l70 | 14 |
| BoltzGen | 10 |
| BindCraft Wide | 10 |
| BindCraft Wide Batch 3 | 8 |
| mosaic boltz2 champ | 6 |
| bindcraft wide batch2 | 3 |
| Mosaic-Protenix | 1 |

ESMFold2 ipSAE 在 528 条上的中位数 0.802，最小 0.287，最大 0.901。长度中位数 80。Chai-1 ipTM 中位数 0.621。

---

## 2. 主榜 528/528 四模型齐全

只读合并表 `runs/leaderboard_v4_readonly/master_joined_v4.csv` 有 528 行、528 个唯一编号。下列四列全部非空：`v4_esm_max`、`v4_ptx_min`、`v4_btz_min`、`v4_chai1_iptm_final`。`v4_ptx_min` 与 `v4_btz_min` 是 binder→target 与 target→binder 的较小值。

2026-11-27 凌晨的缺分盘点（`runs/master_coverage_nov27/COVERAGE_zh.md`）记录的是合并之前的状态：主榜列上 Protenix/Boltz-2 空 397 行、Chai-1 空的更多，但这些编号当时已经排进补缺表，没有「既无分、又不在补缺表」的设计。v4 是补缺写完之后的只读合并，不是对冻结主榜的改写。

严门加四模型硬门（0 Cys、0 化学热点、0 个 8 Å 糖基冲突、表位接触 ≥ 8、长度 40–100、当时已知同源在覆盖 ≥ 80% 时 ≤ 0.70、Protenix min ≥ 0.75、Boltz-2 min ≥ 0.75、Chai-1 ipTM ≥ 0.60）命中 **84 条、51 个簇**。51 名代表里 `newly_unlocked` 为真的是 **34**。若改成「簇内只要有一条是新解锁就算」，会得到 39，那个数把未当选的同伴也算了进去。代表清单以 `runs/portfolio_nov30/manifest_51.tsv` 的 34 为准。

---

## 3. 五十一个簇，加两条库外

`manifest_51.tsv` 51 行、51 个簇。每簇的代表按官方 ipSAE、Chai-1、三模型最小值排序后取第一条，不是按物理分取第一条。物理分最高的几条集中在同一 Boltz-2 骨架的子代上（过拟合核查里的前 8 名），它们不能代表 51 个簇。

路线：PXDesign B3 11、B2 9、B1 rest360 7、B1 6，合计 33；Directed Evolution 7；BindCraft 三批合计 5；Mosaic-Boltz2 与 Wide 合计 4；Mosaic-Protenix 1；evo rfd3 1。

长度：≤70 为 9，71–80 为 20，81–90 为 10，≥91 为 12。范围 62–96，均值 81.5。官方 ipSAE 从 0.7136 到 0.9013。Chai-1 ipTM 从 0.6024 到 0.8089，全部不低于建池线 0.60。

51 名代表里只有一对全局一致性 ≥ 0.50：簇 6 `il7ra_wide_L80_rank_1__mpnn_surf_4`（ipSAE 0.8929）与簇 178 `run_0_il7ra_b3_wide_L96_chunk3_sample_103_seq0_seq0_sample_0`（ipSAE 0.8375），一致性 **0.5104**。簇号不同，所以「每簇至多一条」挡不住。席位选择必须把这一对写成互斥。

库外分诊表 `outsider_triage.tsv` 有 122 行，都是主榜之外、ESMFold2 ipSAE ≥ 0.85 且通过洁净门的设计。决定计数：与 51 簇相同 74，因名额或互相重复未晋升 45，标记为晋升 3。三名晋升里 `r11c088__mpnn_surf_8` 的 Chai-1 ipTM 为 0.4275，低于 0.60，不进入验证池。留下的两条是 `t3c016__r2step_2`（ipSAE 0.8587，Protenix min 0.7495，Boltz-2 min 0.7951，Chai-1 0.6785）和 `c036__mpnn_surf_8`（ipSAE 0.8515）。池子是 51 + 2 = **53**。`t3c016` 的 Protenix min 0.7495 低于 0.75，高共识席在多种子复核之前不够格。

---

## 4. 扩展已知库 15,243 与原创性

构建脚本把扩展库记为 15,243 条唯一序列：最初公开库 122，Claude 标签 90，Overath 去重贡献 76，ProteinBase 去重贡献 33，Cao 2022 去重贡献 14,922。本次直接数到的 FASTA 头是 RFdiffusion 95、public extra 25、literature 2（和为 122）以及 Claude 90。Overath 标签表是 171 行（38 正 / 133 负），与进入并集的 76 条不是同一个分母。Cao 与 ProteinBase 的 14,922 和 33 是去重后的贡献，不是这两个文件的行数。本次没有重跑 15,243 的并集；审计表本身是重跑之后可以核对的对象。

`novelty_expanded_audit.tsv`：51/51 `pass_official_70`，51/51 `pass_cross_team_100`。覆盖 ≥ 80% 时的 identity 最高 **0.6349**，最低 0.4167。最近来源：RFdiffusion 95 条库 24，Claude 标签 17，literature 库 7，ProteinBase 2，public extra 1。两条库外设计在事实稿里的最高 identity 是 0.5735 与 0.5781；它们还没有写进这份 51 行审计表。没有审计行就不算原创性通过。

---

## 5. 定向进化全程

表面大改的协议在 `runs/evo_queue/PROTOCOL_zh.md`，第 4–10 轮的收口记录在 `runs/directed_evo_r4_to_r10/STATUS_zh.md`。协议规定：至少一条子代的 ESMFold2 ipSAE max 严格高于自己的亲本才算「有更好」；到第 10 轮为止，即使仍有更好也不再生成第 11 轮。Chai-1 不参与选亲本。下面「相对亲本」沿用状态记录的定义：该轮最高 ESM 那一条相对它自己亲本的差。

| 轮次 | 磁盘上的 ESM 行数 | 亲本数 | 子代数 | 严格超过亲本 | 最高 ESM | 相对其亲本 | Chai-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 未编号的首批表面批次 | 201 | — | — | — | — | — | 状态记录未覆盖 |
| 2 | 128 | — | — | — | — | — | 同上 |
| 3 | 88 | — | — | — | — | — | 同上 |
| 4 | 56 | 7 | 56 | 9 | 0.8942 | +0.0000 | 56/56 |
| 5 | 40 | 5 | 40 | 10 | 0.8941 | −0.0001 | 40/40 |
| 6 | 32 | 4 | 32 | 5 | 0.8539 | +0.0005 | 写状态时未齐 |
| 7 | 24 | 3 | 24 | 4 | 0.8536 | −0.0003 | 写状态时未齐 |
| 8 | 8 | 1 | 8 | 2 | 0.8523 | +0.0028 | 写状态时未齐 |
| 9 | 8 | 1 | 8 | 4 | 0.8533 | +0.0013 | 写状态时未齐 |
| 10 | 8 | 1 | 8 | 2 | 0.8548 | +0.0015 | 写状态时未齐 |
| 11 | 8 | — | 8 | — | 0.8549 | 见下节 | 8/8 已有，且整组低于 0.50 |
| 12 | 8 | — | 8 | — | — | — | 不另立结论 |
| 表面目录第 13 轮 | 1 | — | — | — | — | — | 不能当成一轮完成 |

第 4–10 轮的 ESM 行数与状态记录的子代数一致。第 4 轮最高分与亲本持平，同时另有 9 条严格更高。第 6–10 轮没有再出现 ESM ≥ 0.89 且化学热点为 0 的新序列。状态记录写明第 10 轮之后按协议不再生成第 11 轮；磁盘上仍然有第 11、12 轮各 8 行。解释以磁盘为准：第 11 轮被用来检验「只抬 ESMFold2」会不会伤及其他模型，结论见下一节，而不是把协议改写成允许无限轮。

小步表面轨道是另一套脚本（`scripts/20`、`scripts/21`）：`esmfold2_step3` 66 行，`esmfold2_step3b` 8 行，`esmfold2_step3r2` 22 行。晋升规则是 ESM 不低于亲本，且 Protenix/Boltz-2 跌幅不超过 0.02；缺 Chai-1 不单独否决。这套行数不并进上表的「第 13 轮」。

另有 GPT 提示轨道的 ESM 行数：16、14、2、2（四轮）。它们不进入 51 个严门簇的供给统计。

---

## 6. 簇 88：四模型不再同向

这里的「簇 88」是表面进化编号 `c088`，不是主榜 `cluster_id = 88`。主榜上 `cluster_id = 88` 的那一行是另一条 PXDesign B3 设计，Chai-1 ipTM 0.5713，与下表无关。

亲本 `c088__mpnn_surf_3` 与子代 `r11c088__mpnn_surf_8` 长度都是 68。逐位差异 **7 / 68**。只比较差异个数，不写出残基。

| 读数 | 亲本 | 子代 | 变化 |
| --- | ---: | ---: | --- |
| ESMFold2 ipSAE max | 0.8284 | 0.8549 | +0.0265 |
| ESMFold2 ipSAE，binder→target | 0.8284 | 0.8549 | +0.0265 |
| ESMFold2 ipSAE，target→binder | 0.8091 | 0.8510 | +0.0419 |
| ESMFold2 ipTM | 0.9404 | 0.9538 | +0.0134 |
| Protenix ipSAE min | 未在正交摘要中以该亲本编号检索到 | 0.7953 | 子代本身仍在 0.75 之上 |
| Boltz-2 ipSAE min | 同上，未检索到 | 0.7614 | 子代仍在 0.75 之上 |
| Chai-1 ipTM | 0.6793 | 0.4275 | −0.2518 |

子代 Protenix 的两个方向是 0.7953 与 0.8339，Boltz-2 是 0.7660 与 0.7614。第 11 轮这一编号下的八条子代，Chai-1 ipTM 落在 0.4168–0.4826，不是单条偶然。因此 `r11c088__mpnn_surf_8` 退出 53 人池。

主图 1 把这条表面家族画成 C88 Parent–R13，并和 C6 的 R1–R5 放在策略 2。作图时核对过的两个 Chai-1 锚点是：C6 的 R2 为 0.441，C88 的 R11 为 0.428，都低于 0.60。作图统计 `docs/figures/figure_build_stats.json` 里更早的当选子代轨迹把 Chai-1 的下跌记在 r4：亲本 0.6793，r2 当选 0.6321，r3 当选 0.5913，r4 当选 0.4172，之后保持在 0.42–0.49。该文件里 r4 当选节点的 Boltz-2 min 是 0.8044，r11 是 0.7614。亲本节点的 Protenix 与 Boltz-2 为空，与上面的直接检索一致。事实稿里的「从 0.804 降到 0.761」对得上 r4 当选节点到 r11，对不上亲本行本身。中间节点没有在本页逐条重抽摘要，以该统计文件为准。

簇 6 在第 4 轮停在 0.8942，第 5 轮最高 0.8941。后续轮次没有稳定超过该亲本。生成阶段据此收口：不再为了单模型 ipSAE 新开一轮表面大改。

---

## 7. 多种子、两套 AF2-IG、九构象

`funnel_report.tsv` 有 53 行。每一行的 ESMFold2 seed 数是 5，Protenix、Boltz-2、Chai-1 的 seed 数都是 3。`decision` 以 `selected` 开头的是 20 行，与 `slate_proposal_20.tsv` 的 20 个席位一致。席位 #1 是 C2，#2 是 C1，#7 是 `t3c016__r2step_2`。

早期 AF2-IG 摘要 `p1_af2ig/af2ig_summary.csv` 仍是 53 行。在那一套读数上，ipAE 均值 < 7 的有 9 行，ipAE 最小值 < 7 的有 11 行，复合物 pLDDT 均值 > 0.9 的有 21 行，单体相对复合物 Cα RMSD ≤ 3 Å 的有 52 行、> 3 Å 的有 1 行，复合物 ipTM 均值 < 0.20 的有 20 行，表位 Cα 接触均值 < 4 的有 17 行。这套比例说明：若把早期 ipAE < 7 或 ipTM < 0.20 单独做成硬淘汰，会切掉大量候选。它不是下面的 True AF2-IG 列。

True AF2-IG 摘要 `p1_af2ig_true_ig/af2ig_true_summary.csv` 也是 53 行。列 `pass_pxd_af2ig_5gates` 为真的是 **50/53**。写入该列的条件是四条同时成立：ipAE 均值 < 7 Å，binder pLDDT > 0.90，binder 自身 Cα RMSD < 1.5 Å，受体 Cα 对齐后的 binder Cα RMSD < 2.5 Å。未通过的三条是：

| 设计 | 簇 | 席位 | ipAE (Å) | binder pLDDT | binder RMSD (Å) | 对齐后 binder RMSD (Å) | 未过的条件 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `boltz2_core_L80_b002_r0__ng_14` | 2 | #1 | 5.408 | 0.8834 | 0.658 | 0.746 | pLDDT |
| `boltz2_core_L96_b007_r0__mpnn_surf_2` | 44 | #8 | 6.244 | 0.8699 | 1.642 | 1.799 | pLDDT 与 binder RMSD |
| `il7ra_wide_L70_rank_5` | 187 | 未入选 | 6.913 | 0.9089 | 0.568 | 4.395 | 对齐后 binder RMSD |

C1 在这套摘要里通过：ipAE 4.839 Å，binder pLDDT 0.9504，binder RMSD 0.242 Å，对齐后 0.700 Å，ipTM 0.8866。C42（`il7ra_wide_L92_rank_1`）通过：ipAE 5.641 Å，pLDDT 0.9286，binder RMSD 0.300 Å，对齐后 0.843 Å。`t3c016__r2step_2` 通过：ipAE 5.147 Å，pLDDT 0.9325。20 个席位里通过五门标记的是 18 条。补图 2 的绿色参照带写成 ipAE < 10 Å，那是散点的读图带，不是这一列的 ipAE 切线。

簇 1 代表在 v4 的单次 ipSAE 是 0.9013。seed 0–4 的重放是 0.9014、0.8948、0.8984、0.9000、0.8976。这一条上的极差约 0.0066。38 条文献结合蛋白上记录过的 seed 0 最大绝对波动约 0.035，来自项目事实稿，不是本页重新两两相减得到的；0.035 不能当成标准差或统一扣分。

九构象配对：`multipdb_pairing_53x9.tsv` 有 477 行，即 53 × 9。摘要表 53 行。3DI3 构象过拟合标记 OK 48、HIGH_CONFORMER_RISK 5。按「严重碰撞不超过阈值且热点仍在」的通过列计数：6P50 的 D1 拷贝 40/53，3DI2 的两条链 7/53 与 9/53，3UP1 链 A 7/53，设计用的 I66 参照 6/53，7OPB 2/53，3UP1 链 B 1/53，5J11 与 6P67 都是 0/53。6P50 通过多，是因为该拷贝只有 11 个表位残基、缺少 Tyr139，不能解读成全表位更相容。B46 直接接触在 53 条上为 0。最近 N-乙酰葡糖胺重原子距离中位数 14.0 Å，最小 5.48 Å。细节在生物学文档。

早期 AF2-IG 上，单体相对复合物 RMSD > 3.0 Å 的有 1 行，复合物 ipTM < 0.20 的有 20 行，表位接触均值 < 4 的有 17 行。这些计数描述那一套模型，不另加一道硬门，也不用来改写 True AF2-IG 的 50/53。

---

## 8. 显式溶剂 10 ns：只引用已完成的摘要行

生产协议写在 `runs/portfolio_nov30/scripts/run_openmm_complex_md.py`，默认生产长度 10 ns。力场是 amber14/tip3p，十二面体盒，padding 1.0 nm，离子强度 0.15 M，PME，氢键约束，氢质量 4 u。升温阶段蛋白主链有位置约束；进入 NPT 之前约束常数设为 0。生产步长 4 fs。

`runs/portfolio_nov30/p1_md_openmm/md_summary.csv` 现有 7 行，`status` 都是 ok。`md_manifest.tsv` 列出 40 个体系。另外 33 个没有摘要行，本页不给它们写偏差、接触或氢键。

折叠 Cα RMSD 取 `md_binder_internal_rmsd_A`。计算是把每一帧的结合蛋白 Cα 叠回第 0 帧的结合蛋白 Cα，再量结合蛋白 Cα。这是内部折叠，不是把整个复合物当刚体拿去比平移。同一行的 `md_binder_rmsd_mean_A`、`md_binder_rmsd_max_A` 和 `md_binder_rmsd_last2ns_A` 是先把受体 Cα 叠回第 0 帧，再量结合蛋白 Cα，描述的是相对受体的位姿。这 7 行里，位姿 RMSD 的均值和折叠 RMSD 在三位小数上相同；max 与末 2 ns 并不相同。因此本表只列折叠 RMSD，不把 max 或末 2 ns 叫成折叠，也不把任何一列叫成复合物整体平移。

表位接触保持率是 16 个 IL-7 表位残基里，重原子与结合蛋白重原子距离 ≤ 4.5 Å 的帧比例，再对这 16 个位点取平均。氢键是 Wernet–Nilsson 几何里跨链的帧均值。盐桥是跨链正负侧链的帧均值。摘要里的稳定标记 7 行都是 1：末 2 ns 的受体对齐结合蛋白 Cα RMSD ≤ 5 Å，表位保持率 ≥ 0.50，且 Val58、Leu80、Tyr139 的平均最近距离都 ≤ 6 Å。这个标记用的是位姿和接触，不是平移 RMSD。

| 簇 | 设计 | 折叠 Cα RMSD (Å) | 表位接触保持率 | 氢键 | 盐桥 |
| --- | --- | ---: | ---: | ---: | ---: |
| C1 | `boltz2_core_L96_b011_r0__mpnn_surf_6` | 0.985 | 0.9093 | 9.096 | 3.634 |
| C2 | `boltz2_core_L80_b002_r0__ng_14` | 1.219 | 0.8960 | 6.204 | 1.350 |
| C6 | `il7ra_wide_L80_rank_1__mpnn_surf_4` | 1.209 | 0.7791 | 7.200 | 2.240 |
| C42 | `il7ra_wide_L92_rank_1` | 0.757 | 0.8705 | 9.186 | 3.858 |
| C47 | `il7ra_core_L90_rank_5__mpnn_surf_8` | 0.906 | 0.6905 | 8.326 | 3.852 |
| C24 | `il7ra_core_l92_s505898_mpnn7__hot_3` | 1.078 | 0.7977 | 7.224 | 2.200 |
| C26 | `il7ra_core_l75_s417577_mpnn1` | 1.393 | 0.8003 | 7.792 | 2.460 |

补图 5 把 C1 收成表位保持 90.9%、氢键 9.1、盐桥 3.6，把 C42 收成折叠 0.76 Å、表位保持 87.1%、氢键 9.2、盐桥 3.9。这是上表的四舍五入。C1 与 C42 的静态原子距离写在生物学文档，不从这张动力学表里反推。

---

## 9. 只读刷新

重建 v4、51 人清单、扩展库审计和库外分诊（不改冻结主榜，不写 `submission/`）：

```bash
CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu \
  envs/bindcraft/bin/python \
  runs/portfolio_nov30/scripts/p0_build_v4_and_triage.py
```

多种子官方 ESMFold2 的可复现入口是 `scripts/04b_score_esmfold2_official.py`（`--seed` 取 0–4，靶点 FASTA 与 a3m 用 `data/target/` 下的公开文件名）。统一 AF2-IG 的入口是 `runs/portfolio_nov30/scripts/p1_score_af2ig.py`（掩模后的 `3DI3_B_WT_I66.pdb`，两个模型，3 次 recycle）。`runs/portfolio_nov30/scripts/` 里还有带机器代号的外壳脚本；发布文档不复述该代号，避免把一次排队写成可移植命令。

这些命令里，只有第一段是纯 CPU 刷新。后两段会调用结构模型，应在没有其他结构模型占用同一加速器时由人启动。53 条池的多种子计数和 20 个席位以 `funnel_report.tsv` 与 `slate_proposal_20.tsv` 为准；True AF2-IG 以 `p1_af2ig_true_ig/af2ig_true_summary.csv` 为准。10 ns 只报告 `md_summary.csv` 里 status 为 ok 的行。
