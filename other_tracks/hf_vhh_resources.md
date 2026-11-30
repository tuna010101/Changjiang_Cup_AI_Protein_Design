# VHH、抗体结构与 minibinder 公开资源

检索日期：2026-11-28。下列条目来自 Hugging Face Datasets/Models API 与 GitHub Search API 的返回，以及已保存的数据集卡片。下载次数是接口当时给出的数字。权重和百万级 CSV 没有下载。

这些资源服务于后续纳米抗体赛道。它们都不含已核实的 TL1A（O95150）结合序列。TL1A 本身的结论见 `track05_tl1a/literature/LITERATURE_AND_HF_SYNTHESIS.md`。

## 值得优先用的 Hugging Face 数据集

| 数据集 | 内容（来自卡片） | 许可 / 规模标签 | 当时下载次数 |
| --- | --- | --- | --- |
| [COGNANO/VHHCorpus-2M](https://huggingface.co/datasets/COGNANO/VHHCorpus-2M) | 超过 200 万条全长 VHH 氨基酸序列。配套模型为 VHHBERT。论文题为 “A SARS-CoV-2 Interaction Dataset and VHH Sequence Corpus for Antibody Language Models”，卡片给出 arXiv:2405.18749。文件名为 `VHHCorpus-2M.csv`、`train.csv`、`valid.csv`。接口未返回文件大小，CSV 未下载 | CC-BY-NC-4.0；`1M<n<10M` | 235 |
| [ThorKl/VHHCorpus-2M-CDR-Annotated](https://huggingface.co/datasets/ThorKl/VHHCorpus-2M-CDR-Annotated) | 同一语料的 CDR 注释拆分。同作者还有 `VHHCorpus-2M-CDR-Deduplicated` 与 `VHHCorpus-2M-CDR-InterNative-Splits` | 卡片已保存 | 11 / 29 / 26 |
| [RosettaCommons/SAbDab](https://huggingface.co/datasets/RosettaCommons/SAbDab) | 截至 2026-03-04 的 SAbDab 整理表，含实验信息、命名、亲和力和序列注释；另有 90% 序列一致度的非冗余集，以及分辨率 < 4.0 Å 的结合复合物质量集，并做了 80/10/10 划分。引用 Dunbar 等，*Nucleic Acids Res* 2014，[DOI 10.1093/nar/gkt1043](https://doi.org/10.1093/nar/gkt1043) | CC-BY-4.0；`10K<n<100K` | 461 |
| [RosettaCommons/SAbDab_raw](https://huggingface.co/datasets/RosettaCommons/SAbDab_raw) | 同一数据库的原始整理。体积大，未下载数据文件 | 卡片已保存 | 23870 |
| [AntibodyGeneration/sabdab_joint_sequences_uniprot](https://huggingface.co/datasets/AntibodyGeneration/sabdab_joint_sequences_uniprot) | 名称表明是 SAbDab 序列与 UniProt 的联合表。卡片已保存 | — | 158 |
| [SII-Epitope/SAbDab2-Epi](https://huggingface.co/datasets/SII-Epitope/SAbDab2-Epi) | 名称指向 SAbDab 的表位注释 | 卡片已保存 | 172 |
| [hugging-science/harvey-nanobody-polyreactivity](https://huggingface.co/datasets/hugging-science/harvey-nanobody-polyreactivity) | 名称指向纳米抗体多反应性 | 卡片已保存 | 166 |
| [adaptyvbio/proteinbase](https://huggingface.co/datasets/adaptyvbio/proteinbase) | Adaptyv Bio / ProteinBase 的实验结合与计算指标，4280 条蛋白，parquet 已下载到 TL1A 文献目录。靶标是代号或蛋白名；其中有 `human-tnfa`，没有 TL1A | 见数据集页 | 742 |

本地副本（卡片、README，以及 ProteinBase 的 parquet 和 TNF-α 阴性表）在 `track05_tl1a/literature/hf_datasets/`。

## 模型

只记录卡片，不下载权重。

| 模型 | 用途（接口标签） | 当时下载次数 |
| --- | --- | --- |
| [COGNANO/VHHBERT](https://huggingface.co/COGNANO/VHHBERT) | VHH 掩码语言模型，`fill-mask` | 307 |
| [alchemab/antiberta2](https://huggingface.co/alchemab/antiberta2) | 抗体语言模型，`fill-mask` | 3912 |
| [alchemab/antiberta2-cssp](https://huggingface.co/alchemab/antiberta2-cssp) | 同系列，`feature-extraction` | 1424 |
| [Yale-CompBio/ablang2-hf](https://huggingface.co/Yale-CompBio/ablang2-hf) | AbLang2，`fill-mask` | 347 |
| [qilowoq/AbLang_heavy](https://huggingface.co/qilowoq/AbLang_heavy) 与 [qilowoq/AbLang_light](https://huggingface.co/qilowoq/AbLang_light) | 重链、轻链 AbLang | 513 / 251 |
| [multimolecule/ablang2](https://huggingface.co/multimolecule/ablang2) | AbLang2 的另一镜像 | 200 |
| [boltzgen/boltzgen-1](https://huggingface.co/boltzgen/boltzgen-1) | BoltzGen 权重。体积大，未下载 | 239809 |
| [LLMasterLL/nanobodybert](https://huggingface.co/LLMasterLL/nanobodybert) | 纳米抗体掩码模型。下载量低，使用前需自行核对训练数据 | 19 |

接口还返回了一批名称里带 `vhh`、下载量为 0、且任务标签是图像或文本生成的仓库。它们与纳米抗体序列无关，没有列入上表。

## GitHub

| 仓库 | 说明 | 星标（检索时） |
| --- | --- | --- |
| [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft) | BindCraft 设计流程。论文靶标列表里没有 TL1A | 1276 |
| [PacesaLab/BindCraft2](https://github.com/PacesaLab/BindCraft2) | 后续的多模态 binder 设计套件 | 487 |
| [HannesStark/boltzgen](https://github.com/HannesStark/boltzgen) | BoltzGen 代码。预印本摘要没有点名 TL1A | 1111 |
| [bytedance/PXDesignBench](https://github.com/bytedance/PXDesignBench) | PXDesign 的统一评测套件 | 143 |
| [google-deepmind/ap_trusted_testers](https://github.com/google-deepmind/ap_trusted_testers) | AlphaProteo 受邀测试笔记本。本次文献检索没有找到把 TL1A 列为靶标的 AlphaProteo 论文 | 4 |

SAbDab 网站（`opig.stats.ox.ac.uk` 上的 SAbDab2）对 `antigen=TNFSF15` 只返回了页面外壳，正文没有 TL1A 结构表。PDBe 的 TL1A 条目同样没有抗体或 VHH。

## 使用时直接排除的条目

- `bralynn/tl1a`：仓库名含 TL1A，抽查文件内容是与细胞因子无关的对话文本。
- `Lindaa283/adaptyv-tnfa-challenge2`：作者在 README 中写明 20 条 TNF-α 三螺旋序列没有做过折叠或实验验证。不能当作已知结合物。
- ProteinBase 中 target 为 `human-tnfa` 的 35 条 BoltzGen 序列：实验 binding 全部为 false。表在 `track05_tl1a/literature/hf_datasets/proteinbase_human_tnfa_experimental.tsv`。
