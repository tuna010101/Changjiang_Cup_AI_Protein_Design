# 补充说明 6 | 仓库目录架构、计算管线模块与复现指南

## 1. 顶层目录结构

```text
changjiang/
├── README.md                      中文主文档（研究概述、主图 1–4、补充图 S1–S5 与数学模型）
├── README_en.md                   英文版主文档
├── docs/                          方法学、结构生物学与统计校准补充说明（01–07）及图像文件
├── scripts/                       IL-7Rα 靶点准备、多模型结构评估、表面重设计与聚类筛选脚本
├── runs/
│   ├── literature_ipsae_repro/    38 个已发表实验验证结合蛋白的统一流程重评估记录
│   └── portfolio_nov30/           非冗余簇清单、序列新颖性审计、9XEA 膜面组装、10 ns MD 汇总与制图脚本
├── other_tracks/                  其余六个靶点（EGFR、TNF-α、GLP-1R、TfR1、TL1A、TNFR1）完整代码与审计
│   ├── receptor_prep/             通用受体晶体接触筛查、MSA 构建与全长结构评估模块
│   ├── shared_vhh/                无半胱氨酸概率单纯形梯度优化器、熵引导化学去风险与整数规划求解器
│   └── track01_egfr .. track06/   各靶点结构位点定义、生成与筛选流水线及无序列合规审计报告
└── tests/                         序列聚类与多样性筛选单元测试
```

为遵循蛋白质设计数据脱敏与轻量化归档规范，模型权重、多序列比对缓存（`*.a3m`）、三维坐标与动力学轨迹大文件（`*.cif`、`*.pdb`、`*.dcd`）以及包含候选分子原始氨基酸序列的中间表格均已通过 `.gitignore` 排除；公开仓库完整保留可复现 Python 源码、无序列统计摘要表（`.tsv` / `.csv` / `.json`）以及全部矢量/高分辨率成图。

---

## 2. IL-7Rα 核心计算管线模块（`scripts/` 与 `runs/portfolio_nov30/scripts/`）

| 脚本路径 | 功能说明 |
| :--- | :--- |
| `scripts/01_analyze_target.py` | 解析人源 IL-7Rα（UniProt `P16871` `Glu21–Asp239`）与 `PDB: 3DI3`，构建野生型回补受体坐标 |
| `scripts/02_prepare_benchmark_and_novelty.py` | 整理外部基准测试集与初始公开已知结合蛋白参考序列库 |
| `scripts/03_fetch_target_msa.py` | 生成并缓存受体靶链多序列比对（ColabFold MMseqs2） |
| `scripts/04_score_candidates.py` | 执行 `ESMFold2`、`Protenix` 与 `Boltz-2` 复合物结构预测、表位接触与糖盾净空计算 |
| `scripts/04b_score_esmfold2_official.py` | 标准单序列结合蛋白 + 受体 MSA 无模板 `ESMFold2` 评估入口 |
| `scripts/06_design_mosaic.py` | 在 `Boltz-2` 或 `Protenix` 折叠主干上执行无半胱氨酸梯度序列幻觉设计 |
| `scripts/07_pyrosetta_interface_score.py` | 计算 Rosetta `ref2015` 全原子界面结合能、形状互补度与埋藏溶剂可及表面积 |
| `scripts/10_rfd3_solublempnn_0cys.py` | 在扩散生成主链上执行排除半胱氨酸的 `SolubleMPNN` 逆折叠序列设计 |
| `scripts/14_local_developability_audit.py` | 计算结合蛋白单体空间聚集倾向（SAP）、核心堆积密度、埋藏未成键氢键、等电点与亲疏水性 |
| `scripts/15_score_chai1_local.py` | 执行独立模型 `Chai-1` 复合物结构预测与界面置信度提取 |
| `scripts/18_surface_evolve_front.py` / `20_step3_mpnn_batch.py` | 固定 `< 8.0 Å` 界面核心的远端溶剂暴露壳层保守重设计 |
| `scripts/21_step3_promote.py` | 基于跨模型置信度下界保持准则的表面精修变体筛选 |
| `runs/portfolio_nov30/scripts/p0_build_v4_and_triage.py` | 汇总四模型评估矩阵、执行非冗余序列聚类及对 15,243 条公开序列的新颖性比对 |
| `runs/portfolio_nov30/scripts/p1_score_af2ig.py` | 执行靶点模板引导的 `AlphaFold2`（`AF2-initial-guess`）单体与复合物自洽性评估 |
| `runs/portfolio_nov30/scripts/p1_multipdb_pairing.py` | 跨 7 个 PDB 条目（9 条实验受体构象）的受体构象塑性与配对几何分析 |
| `runs/portfolio_nov30/scripts/run_openmm_complex_md.py` | 构建 `Amber14/TIP3P`（310 K, 0.15 M NaCl）显式溶剂体系并运行 10 ns 无约束 NPT 分子动力学模拟 |
| `runs/portfolio_nov30/scripts/build_main_fig0_pipeline.py` 等 | 从原始统计表与动力学轨迹直接生成全部主图与补充图（PNG 与矢量 PDF） |

---

## 3. 多靶点通用模块（`other_tracks/`）

| 模块路径 | 功能说明 |
| :--- | :--- |
| `other_tracks/receptor_prep/screen.py` | 自动解析 RCSB PDB 生物组装体 `< 5.0 Å` 界面接触足迹、二硫键配对与糖基化序列子 |
| `other_tracks/receptor_prep/score.py` | 支持全长跨膜受体及同源三聚体靶点的多序列比对构建与复合物折叠评分 |
| `other_tracks/shared_vhh/vhh_esmfold2_lib.py` | 19 维无半胱氨酸概率单纯形近端梯度优化器与基于位置香农熵的化学易损基序自动消除器 |
| `other_tracks/shared_vhh/design_esmfold2_vhh.py` | 单域抗体（VHH）互补决定区（CDR1–3）从头梯度序列设计主程序 |
| `other_tracks/shared_vhh/redesign_crystal_docked_vhh.py` | 面向停靠骨架的软分布初始化与保守位点可开发性精修模块 |
| `other_tracks/shared_vhh/select_vhh_portfolio.py` | 基于 `scipy.optimize.milp` 的多样性约束候选面板全局求解器 |

---

## 4. 环境验证与单元测试命令

1. **运行聚类与成对序列一致性互斥单元测试：**
   ```bash
   pytest tests/test_08_cluster_and_select_top20.py
   ```

2. **运行仓库公开文档脱敏与无序列合规自检：**
   ```bash
   python3 runs/portfolio_nov30/scripts/audit_github_cleanliness.py
   ```

3. **重新生成主图与补充图：**
   ```bash
   python3 runs/portfolio_nov30/scripts/build_main_fig0_pipeline.py
   FIG2_REUSE_CACHE=1 python3 runs/portfolio_nov30/scripts/build_fig2_evolution_strategies.py
   python3 runs/portfolio_nov30/scripts/build_fig5_topographic_map.py
   ```
