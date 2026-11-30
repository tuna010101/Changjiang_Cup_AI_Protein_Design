# TL1A（TNFSF15）结构、临床结合物与从头设计文献汇编

检索日期：2026-11-28。序列与坐标只来自当次取回的 UniProt、PDBe/mmCIF、Europe PMC、PubMed、arXiv、bioRxiv/medRxiv、Hugging Face 与 GitHub 记录。没有补写未取回的抗体序列，也没有把会议摘要当成已入库结构。

索引在 `papers_index.tsv`（1305 条，含 arXiv）。其中开放全文 118 篇 XML、31 篇 PDF。Europe PMC 去重后 1274 条：题名含 TL1A/TNFSF15 的命中 326 条（库内 326），结构相关检索取回 300/939，受体相关 250/951，临床抗体名 145 条，VHH/纳米抗体与 TL1A 104 条，TL1A 预印本 51 条，2023–2026 年设计方法 300/771，TNF 家族 minibinder 46 条。arXiv 上 TL1A/TNFSF15 检索为 0，设计方法检索 31 篇、保存 29 篇 PDF。

## 1. 三聚体生物学，以及已公开抗体为什么不是同一种中和

人 TL1A 是 UniProt [O95150](https://www.uniprot.org/uniprotkb/O95150/entry)，251 个残基。UniProt 拓扑为胞内 1–35、II 型跨膜 36–56、胞外 57–251；分泌型链为 72–251；TNF 同源结构域（THD）为 95–251。N-糖基化位点为 Asn133 与 Asn229。功能注释写明它通过 TNFRSF25（DR3）共刺激 T 细胞，并与诱饵受体 TNFRSF6B（DcR3）以 3:3 结合，从而阻断这条信号（UniProt，引用 PubMed 21300286）。亚基注释为同源三聚体（PubMed 17935696）。

晶体与此一致。Jin 等（*Biochem Biophys Res Commun*，2007，[DOI 10.1016/j.bbrc.2007.09.097](https://doi.org/10.1016/j.bbrc.2007.09.097)；PDB [2RE9](https://www.ebi.ac.uk/pdbe/entry/pdb/2re9)，2.1 Å）报告 TL1A 为同源三聚体，每个单体是 jelly-roll β 三明治；CD 环是当时已知 TNF 配体中最长的，AA′ 环长度仅次于 TRAIL 且有一段无序，这两段环在 TNFβ/LTα 中参与受体结合。同一时期的结晶通讯（[DOI 10.1016/j.cyto.2007.07.193](https://doi.org/10.1016/j.cyto.2007.07.193)）用 aa72–aa251，不对称单位三条链绕非晶体学三重轴排列。PDBe 中的人 TL1A 实验结构只有七个：2RE9、2QE3、2O0O、2RJK（C95S）、2RJL（C95S/C135S）、3K51（DcR3 复合物，TL1A 为 C95S/C135S）、3MI8（DcR3 复合物，TL1A 为 C135S）。没有 TL1A–抗体或 TL1A–纳米抗体复合物，也没有 TL1A–DR3 复合物。

Zhan 等（*Structure*，2011，[DOI 10.1016/j.str.2010.12.004](https://doi.org/10.1016/j.str.2010.12.004)，PMC3065972；PDB 3K51、3MI8）给出目前唯一的受体复合物。DcR3 没有跨膜段，是含信号肽的 300 残基分泌蛋白。TNF 受体的长型 CRD 串结合在相邻配体单体形成的沟槽里，组装为 3:3。DcR3 单独存在时以单体为主（沉降平衡，Kd > 2.4 mM）。结合面落在 TL1A 靠膜的一半，并被分成三块：DE 环、AA′/GH 环、CD/EF 环。膜近端由 DcR3 的 CRD2 同时接触两个相邻亚基：一侧是 DE 环，另一侧是 AA′/GH 环。DE 环上几乎不变的是 Tyr（文中 Y121）；DcR3 识别的是这个侧链加上 DE 环主链，而不是像 DR5 识别 TRAIL 那样依赖一整圈可变侧链。同一段落写明，S120 与 E123 的侧链对 DR3 结合是关键的，它们与 DcR3 的极性接触则来自主链。文中还指出，DcR3 上接触 AA′ 环和 DE 环的 CRD2 残基在 DR3 中大多不保守，并由疏水为主换成亲水为主。因此 DR3 与 DcR3 的足迹重叠，但不是同一套化学基团。

这套编号是 3K51 作者编号。SIFTS 把作者号加上 67 得到 O95150：S120 = Ser187，Y121 = Tyr188，E123 = Glu190。UniProt 已把 Ser187 和 Glu190 标为 TNFRSF6B 结合重要位点。在 3K51 非对称单位（A 链 TL1A，B 链 DcR3）里，这两点和 Tyr188 到 DcR3 的最近重原子距离是 3.1 Å、3.0 Å 和 3.2 Å。

已公开、并且做到残基的抗 TL1A 抗体是 Clarke 等的 C03V（*mAbs*，2018，[DOI 10.1080/19420862.2018.1440164](https://doi.org/10.1080/19420862.2018.1440164)，PMC5973687）。TL1A 在文中被写成与其他 TNF 配体一样的同源三聚体；膜型和可溶型都有活性。C03V 对可溶和膜结合 TL1A 的亲和力用 KinExA 测得 41 pM，作者特别说明三聚体配体加二价抗体会带来亲合力。丙氨酸扫描中，PDB 2RE9 的 Arg32 置换后 C03V 不再结合，Arg85 置换后结合下降；两个变体都减弱 DR3 ELISA 信号，并保持对 DcR3 的结合。竞争 ELISA 中，C03V 抑制 TL1A–DR3 的程度高于抑制 TL1A–DcR3，文中给出的倍数是 78。2RE9 的 SIFTS 把作者 Arg32、Arg85 映到 O95150 的 Arg103、Arg156。同一条 A 链上这两个 Cα 相距 14.1 Å。在 3K51 非对称单位里，Arg103 距 B 链 DcR3 最近重原子 24.5 Å，Arg156 为 16.1 Å，所以它们不是这条 DE 环所在拷贝上的直接 DcR3 接触；PDBe 仍把 Arg103（3K51 与 3MI8）和 Arg156（仅 3MI8）标成 DcR3 界面残基，与 Zhan 等“沟槽由两个相邻亚基贡献”的描述相符。功能数据把这个斑块放在 DR3 一侧：R32A/R85A 伤 DR3、留 DcR3。

因此，已经能落到残基上的差别是两种表位，而不是一套临床抗体说明书：

- 沟槽阻断，化学上更接近 DcR3：占据相邻亚基之间的膜近端沟，DE 环主链加 Tyr188，同时用 Ser187/Glu190 的侧链影响 DR3。
- 亚基斑块、DR3 优先：C03V 的 Arg103/Arg156。它仍承认三聚体是功能形式，并用二价 IgG 去结合这个三聚体；论文没有把它写成把三聚体拆成单体的抗体。

临床抗体 tulisokibart（PRA023 / MK-7240）、duvakitug（TEV-48574）和 afimkibart（PF-06480605 / RVT-3101）在开放摘要里都是抗 TL1A 单抗，分别对应溃疡性结肠炎 II 期（[DOI 10.1056/nejmoa2314076](https://doi.org/10.1056/nejmoa2314076)）、APOLLO-CD（[DOI 10.1016/s2468-1253(25)00071-8](https://doi.org/10.1016/s2468-1253(25)00071-8)）、RELIEVE UCCD（[DOI 10.1016/s2468-1253(26)00119-6](https://doi.org/10.1016/s2468-1253(26)00119-6)）和 TUSCANY-2（[DOI 10.1016/s2468-1253(25)00129-3](https://doi.org/10.1016/s2468-1253(25)00129-3)）。这些记录没有给出表位、三聚体界面或单体捕获机制，也没有可变区序列。Huang 等（*mAbs*，2018，[DOI 10.1080/19420862.2017.1393595](https://doi.org/10.1080/19420862.2017.1393595)）用氢氘交换描述了一个阻断 TL1A/DR3 的 mAb1，表位不连续、位于预测的 DR3 界面内；出版社未放出全文 XML，摘要里没有残基号。Noland 等在 2025 年晶体学会议摘要（PMC12585553，[DOI 10.1063/4.0000819](https://doi.org/10.1063/4.0000819)）称 2.8 Å 冷冻电镜显示 DR3 以类似 DcR3 的方式结合、并有若干差别；PDBe 的 TL1A 条目中没有这条复合物。

检索到的 TL1A 文献把配体写成稳定同源三聚体。单体描述出现在未结合的 DcR3，而不是 TL1A。没有取回“临床抗体捕获 TL1A 单体”或“TL1A 单体–三聚体平衡常数”的实验段落。Clarke 等提到的酸性条件是 SPR 再生用的 100 mM 柠檬酸 pH 2.0，不是 TL1A 的稳定性测量。UniProt O95150 的功能与亚基注释里没有 pH 或热变性数据。

## 2. 建议的热点与需要让开的区域

编号一律用 O95150。3K51 作者编号 = UniProt − 67；2RE9 作者编号 = UniProt − 71。距离是 3K51 非对称单位中 A 链该残基到 B 链 DcR3 的最近重原子距离。

### 主热点：DR3 有功能读数的残基

| UniProt | 3K51 / 2RE9 | 依据 | 3K51 非对称单位到 DcR3 |
| --- | --- | --- | --- |
| Ser187 | S120 / — | Zhan 等：侧链为 DR3 结合所必需；主链与 DcR3 形成极性接触。UniProt 标为 TNFRSF6B 结合位点 | 3.1 Å |
| Glu190 | E123 / — | 同上 | 3.2 Å |
| Tyr188 | Y121 / — | Zhan 等：TNF 配体中近乎不变的 DE 环侧链，DcR3 直接识别 | 3.0 Å |
| Arg103 | — / Arg32 | Clarke 等：R32A 取消 C03V 结合，并降低 DR3、保留 DcR3 | 24.5 Å |
| Arg156 | — / Arg85 | Clarke 等：R85A 降低 C03V 结合，同样偏向 DR3 | 16.1 Å |

主方案是这个五残基集合。Ser187、Tyr188、Glu190 适合做成沟槽里的极性/芳香热点；Arg103 与 Arg156 适合做成 DR3 优先、并且与 DcR3 足迹错开的第二表位。二者在 2RE9 上相距 14.1 Å，应放在同一亚基表面，不要和 DE 环绑成一段连续肽段来设计。

### 备用热点：3K51 非对称单位里的直接 DcR3 接触（< 4.5 Å）

Asp175（3.0 Å）、Ser176（3.0 Å）、Asp186（3.3 Å）、Ser187、Tyr188、Pro189（3.8 Å）、Glu190、Pro191（2.8 Å）、Thr192（3.3 Å）。

Zhan 等把其中 Ser187–Glu190 这一段明确放进 DE 环。Asp175 和 Ser176 是同一非对称单位里的直接接触，论文正文没有把它们命名为 DE 环，设计时单独保留，不要并进 DE 环肽段。

PDBe 界面表还列出 Glu122、Leu123、Gly124、Arg103、Arg156、Gly157、Met158、Asn207、Trp208、Phe209、Tyr238、Thr239、Lys240、Glu241。这些残基在同一非对称单位里距 B 链 12–32 Å。它们对应 Zhan 等写的相邻亚基 AA′/GH 贡献。若目标是占满整条沟，需要同时接触两个亚基；若目标是 C03V 式的 DR3 优先表位，只用 Arg103/Arg156 这一侧，不要把 24 Å 外的 DE 环残基拉进同一个接触面。

### 糖基与二硫键：让开

Asn133 和 Asn229 是 UniProt 的 N-糖基化位点。在 3K51 中它们到 DcR3 的最近重原子分别是 13.6 Å 和 11.9 Å，都不在上述 < 4.5 Å 接触集里。糖链从这两个酰胺伸出后仍可能扫到沟槽边缘。针对哺乳动物表达的 TL1A 时，结合面应避开这两个天冬酰胺，不要按去糖基化的细菌晶体表面去埋它们。

UniProt 记录的二硫键是 Cys162–Cys202。2RJK、2RJL、3K51、3MI8 把 Cys95 和/或 Cys135 突变成丝氨酸；2RE9 没有这个突变注释。Cys135 与 Asn133 只隔一个残基。设计不要依赖这些被突变掉的半胱氨酸，也不要打断 Cys162–Cys202。

DR3 的胞外域本身在 Asn67 和 Asn106 有 N-糖（UniProt Q93038）。DcR3 的 Asn173 落在 3K51 已解析的 30–195 段内。这些是受体上的糖，不是 TL1A 结合面的热点。

## 3. 从头 minibinder：这次检索里 TL1A 还是空的

Pacesa 等，BindCraft（*Nature*，2025，[DOI 10.1038/s41586-025-09429-6](https://doi.org/10.1038/s41586-025-09429-6)，PMC12507698；预印本 PDF 已保存，[DOI 10.1101/2024.09.30.615802](https://doi.org/10.1101/2024.09.30.615802)）。全文检索没有 TL1A、TNFSF15 或 O95150。文中点名的靶包括 PD-L1、PD-1、IFNAR2、IFNA2、Claudin-1、SAS-6，以及用于生成靶结构的 PDB 2LAG（IFNAR2）、5FMV（CD45）、9HAG（BBF-14）、3UV1（Der f 7）、5YNY（Der f 21）、6QZK（CbAgo）、1N8Z（HER2）、4ZT0（SpCas9）。IFNAR2 的 binder5 为 260 nM、α 螺旋、溶液中单体，并与天然配体 IFNA2 竞争。流程是 AF2-Multimer 生成骨架和序列，再用 MPNNsol 重设计核心和表面、保留界面，然后用只训练过单体的 AF2 重预测。文中写明计算机成功率依赖靶和 binder 长度；RFdiffusion 界面里大侧链氨基酸偏少；疏水位点更容易设计，过敏原这类极性表面更难。

Stark 等，BoltzGen（bioRxiv，2025，[DOI 10.1101/2025.11.20.689494](https://doi.org/10.1101/2025.11.20.689494)）。摘要写了八个实验验证战役，摘要没有 TL1A。bioRxiv PDF 返回 HTTP 429，靶标表没有读到。Ren 等 / PXDesign 团队（bioRxiv，2025，[DOI 10.1101/2025.08.15.670450](https://doi.org/10.1101/2025.08.15.670450)）摘要给出七个靶中六个的纳摩尔命中率 17–82%，并写明超过 AlphaProteo；摘要没有 TL1A，PDF 同样是 429。Europe PMC 题名里没有独立的 AlphaProteo 论文；GitHub 上有 [google-deepmind/ap_trusted_testers](https://github.com/google-deepmind/ap_trusted_testers)。没有题名包含 RFdiffusion3 或把 Mosaic 当作 TL1A 设计论文的命中。取回的 RFdiffusion 论文（抗体设计，PMC12727541；β 配对，PMC12852815）点名的靶是 KIT、PDGFRα、ALK-2、ALK-3、FCRL5、NRP1 等，不是 TL1A。

Cotet 等总结的 Adaptyv 2024 竞赛（bioRxiv，[DOI 10.1101/2025.04.17.648362](https://doi.org/10.1101/2025.04.17.648362)）靶是 EGFR：约 1800 个设计、601 个被测，优化已知 binder 到 KD 1.21 nM，从头 binder 到 82 nM。PDF 为 429。

Hugging Face [adaptyvbio/proteinbase](https://huggingface.co/datasets/adaptyvbio/proteinbase) 的 parquet（4.1 MB，4280 条蛋白）已下载。实验靶标名共 40 个，其中有 `human-tnfa`（35 条独特序列），没有 `tl1a` 或 `tnfsf15`。这 35 条全部来自 author `mit`、方法 `boltzgen`，实验 binding 取值全部为 false，已另存为 `hf_datasets/proteinbase_human_tnfa_experimental.tsv`，不进入已知结合物 FASTA。全库长度中位数 105（10–352）。设计方法标签里有 boltzgen 519、bindcraft 174、rfdiffusion 162、mosaic 63；这些计数是全库的，不是 TL1A。名为 `bralynn/tl1a` 的数据集抽查内容是与 TL1A 无关的对话文本，未纳入。

GitHub [Lindaa283/adaptyv-tnfa-challenge2](https://github.com/Lindaa283/adaptyv-tnfa-challenge2) 的 README 写明：20 条 TNF-α 三螺旋序列是未经验证的设计，没有做过折叠、对接或实验，pH 开关只是假设。这些序列没有写入已知结合物库。

可以迁到 TL1A 上的设计约束，全部来自上面这些已读材料，而不是来自一条 TL1A minibinder 实验：

- 长度先放在 ProteinBase 语料的中心，大约 80–130 残基；BindCraft 写明长度会改变成功率。IFNAR2 的成功例子是可溶、单体、螺旋支架。
- 界面保留极性互补。Zhan 等的 DE 环是主链氢键加一个不变的酪氨酸，DR3 对应的 CRD2 比 DcR3 更亲水。用一整块疏水补丁去填这条沟，既对不上 DR3 的化学，也落在 BindCraft 指出的“疏水界面更好做、但表达和特异性更差”的一侧。BindCraft 的做法是界面不动，核心和表面交给 MPNNsol。
- 糖基化的 Asn133/Asn229 留在溶剂侧。不要把设计建立在 2RJL/3K51 的 C95S/C135S 突变体表面上。
- 这次没有 TL1A 阳性 minibinder，不能从失败的 35 条 TNF-α BoltzGen 序列反推一个“TNF 沟槽专用净电荷”。

## 4. 新颖性参考库

规则：相对本库，在覆盖度 ≥ 80% 的比对里序列一致度 ≤ 70% 才算新。库本身只收录取回的序列。

`known_binders_novelty_db.fasta` 有三条，都是天然受体，不是抗体，也不是从头蛋白：

| 条目 | 范围 | 长度 | 来源 |
| --- | --- | --- | --- |
| DR3_TNFRSF25_ECD | Q93038 的 25–199 | 175 | UniProt 胞外拓扑域。信号肽、跨膜和死亡结构域已去掉。PDBe 里 DR3 只有死亡结构域 5YEV、5YGS、5YGP，未收入 |
| DcR3_TNFRSF6B_mature | O95407 的 30–300 | 271 | 信号肽 1–29 之后的整条成熟链 |
| DcR3_TNFRSF6B_3K51_span | O95407 的 30–195 | 166 | 3K51 链 B 与 3MI8 链 D 的 SIFTS 范围，是上一条的子串 |

第三条是第二条的连续子串。与短片段完全相同的设计，对短片段的覆盖度可以达到 80% 以上，从而对不上“新”。PDB 多出来的 N 端 RS 和 C 端 His-tag 没有写进序列。靶抗原 O95150 不是结合物，不在这个 FASTA 里。

`novelty_db_manifest.tsv` 同时记录了查过、但没有序列的名字：tulisokibart / PRA023 / MK-7240，duvakitug / TEV-48574，afimkibart / PF-06480605 / RVT-3101，C03V，Clarke 等引用的 1D11.31（WO 2015/073580 A1，VH SEQ ID NO:226，VL SEQ ID NO:22，NCT01989143）、人源化 1B4（US 8,263,743）、VH5/VL1（US 2014/0308271）和 1681N（US 8,642,741）。NCBI Protein 对这些 INN 和专利号没有返回可变区序列。RG6631 与 1D10 在本次 Europe PMC / NCBI Protein 检索中没有与 TL1A 相连的记录；1D10 没有当成 1D11.31。SAbDab 抗原检索页只返回了站点外壳 HTML，PDBe 也没有 TL1A 抗体结构。

从头 TL1A 结合物：本次 PDB、ProteinBase、BindCraft 全文和上述预印本摘要中都没有。TNF 家族里唯一成批取回的是 35 条实验判定为不结合的人 TNF-α BoltzGen 序列，它们留在 `hf_datasets/`，不作为已知结合物。

## 主要出处

- UniProt O95150、Q93038、O95407
- PDB / PDBe：2RE9、2QE3、2O0O、2RJK、2RJL、3K51、3MI8
- Jin T 等，2007，[10.1016/j.bbrc.2007.09.097](https://doi.org/10.1016/j.bbrc.2007.09.097)
- Zhan C 等，2011，[10.1016/j.str.2010.12.004](https://doi.org/10.1016/j.str.2010.12.004)
- Clarke AW 等，2018，[10.1080/19420862.2018.1440164](https://doi.org/10.1080/19420862.2018.1440164)
- Huang RY 等，2018，[10.1080/19420862.2017.1393595](https://doi.org/10.1080/19420862.2017.1393595)（仅摘要）
- Pacesa M 等，2025，[10.1038/s41586-025-09429-6](https://doi.org/10.1038/s41586-025-09429-6)
- Stark H 等，2025，[10.1101/2025.11.20.689494](https://doi.org/10.1101/2025.11.20.689494)（摘要）
- PXDesign，2025，[10.1101/2025.08.15.670450](https://doi.org/10.1101/2025.08.15.670450)（摘要）
- Cotet T 等，2025，[10.1101/2025.04.17.648362](https://doi.org/10.1101/2025.04.17.648362)（摘要）
- ProteinBase：[huggingface.co/datasets/adaptyvbio/proteinbase](https://huggingface.co/datasets/adaptyvbio/proteinbase)
