# stats/ — 组间统计

配准之后的组间比较，**不依赖 ClearMap**。前身是
`../ClearMap/stats_vis/stats_group_compare.py`，那份脚本绑死在
`ClearMap.Alignment.Annotation`、`ClearMap.IO` 和 elastix 的 `volume/result.mhd`
上；这里全部换成本项目自己的产物。

```
ontology.py        CCF 本体树（替代 ClearMap 的 ano）
cell_tables.py     读 cell_registration.csv、marker 重编码
region_volumes.py  每样本分区体积 + 组织覆盖率（密度的分母）
group_stats.py     主入口：指标、Welch + BH、效应量、输出
qc_samples.py      上机前体检：有没有非生物学变量把两组分开了
qc_depth.py        逐层解析深度：细胞在哪一层"消失"，哪些是真丢失
region_maps.py     把逐区统计量画到图谱体积上（level 折叠在这里）
plot_heatmaps.py   静态热图：冠状面 + 矢状面各若干张
test_stats.py      合成数据自测，不碰真实数据
tsc_ctx/           TSC FF vs FW 的 cortical plate 主分析（2026-12-11 起用这个）
configs/           样本/分组/区域集配置
```

## 跑法

```bash
conda activate antsreg
cp stats/configs/group_analysis.example.yaml stats/configs/group_analysis.yaml
python -m stats.qc_samples  --config stats/configs/group_analysis.yaml   # 先跑这两个
python -m stats.qc_depth    --config stats/configs/group_analysis.yaml
python -m stats.group_stats --config stats/configs/group_analysis.yaml
python -m stats.plot_heatmaps --config stats/configs/group_analysis.yaml --batch
python stats/test_stats.py                                              # 自测
```

`configs/group_analysis.yaml` 是日常用的配置，开头三节就是需要改的全部内容：

| 节 | 改什么 |
|---|---|
| `samples:` | 每个样本指向它的配准 run 目录 |
| `groups:` | 两组分别有哪些样本 |
| `stats:` | 检验方法、alpha、每层的校正方式、门控开关 |

下面还有一份 `tsc_marker.yaml`，字段相同但注释更详尽，当参考手册用。
两者都被 gitignore（规则 `stats/configs/*.yaml` + `!*.example.yaml`）：跟踪的是
`*.example.yaml` 模板，工作副本留在本地，改配置不会产生 git diff。

依赖只有 numpy / pandas / scipy / nibabel / pyyaml / openpyxl（+ tifffile 仅在
配了 `reference_annotation` 时）。**不 import ants**，所以任何装了这几个包的环境
都能跑，不必是 `antsreg`。

## 和 ClearMap 版的四处实质差异

| | ClearMap 版 | 这里 |
|---|---|---|
| 本体 | `ano`（ClearMap 内部 `order`/`graph_order`） | `ontology.py`，直接读 `atlas/DeMBA/CCF_v3_ontology.json` |
| 细胞的区域列 | 第 9 列当 `graph_order` | 第 9 列是**原始 CCF id**（见 `cell_points.py`）。拿旧脚本读 ANTs 的输出会静默归错区 |
| 分区体积 | `volume/result.mhd` | `<run>/*_labels_in_sample.nii.gz`，配 `*_brain_mask.nii.gz` 算覆盖率 |
| 细胞分类 | neuron/glia × marker 共 12 类 | `classify_by: marker`，丢掉 YOLO 的 neuron/glia，只留 6 个 marker 签名 |

`order` 是本模块自己 DFS 出来的稠密下标，**和 ClearMap 的 `order` 不是一回事**。
跨工具对照请 join `id`，不要 join `order`。

## marker 重编码

检测端（`brain_detector`）给每个物理细胞写**一个**复合类名
`{soma_type}_{soma channels}_{TF}`，所以 6 个 marker 签名互斥，
neuron_X 和 glia_X 直接相加即可，不会重复计数。实测验证过：同一样本 12 个类文件
两两之间，5 µm 内有对应细胞的比例都低于 0.3%。

```
GFP | RFP | GFP_RFP | GFP_Sox9 | RFP_Sox9 | GFP_RFP_Sox9
```

病毒是**全身给药**（不是单侧立体定位注射），所以左右半球等价——六个样本里 s10 是
左半球、其余是右半球，这对 reporter 阳性细胞的密度比较没有影响。config 里靠
`orientation` 取负把图谱镜像到左半球，结果同样表达在右半球坐标里。

两条必须写进 methods 的语义限制：

* 细胞只在两个 soma 通道（RFP/GFP）上被检出，Sox9 只作为共定位属性存在，
  **不存在 Sox9 单阳细胞**。所以 `Sox9_any` 的含义是"reporter 阳性细胞中的
  Sox9+"，不能外推成组织里的星形胶质总数。
* `Sox9−` 不等于"确认阴性"，只等于"没匹配上 Sox9 核"，受 730nm 通道成像质量和
  `max_center_dist_ratio` 影响。

`classify_by: full` 可以退回 12 类原样比较。

#### `class_map`：规则表达不了的分组就写死

`classify_by` 是**规则**（`marker` = 按 marker 签名合并、丢掉 soma 判定；`full` =
一个文件夹一类）。有些分组是**决定**，从文件夹名推不出来，这时用 `class_map`
显式写清楚哪些文件夹合成哪一类，它优先于 `classify_by`：

```yaml
class_map:
  glia_MADM:          [glia_GFP, glia_RFP, glia_GFP_RFP]
  glia_MADM_Sox9:     [glia_GFP_Sox9, glia_RFP_Sox9, glia_GFP_RFP_Sox9]
  non_glia_MADM:      [neuron_GFP, neuron_RFP, neuron_GFP_RFP]
  non_glia_MADM_Sox9: [neuron_GFP_Sox9, neuron_RFP_Sox9, neuron_GFP_RFP_Sox9]
```

这就是 `configs/tsc_group_analysis.yaml` 用的口径：MADM 的两个 reporter 在那套样本里
等价（12 个文件夹全是 GFP+ 和/或 RFP+，没有双阴的），所以真正携带信息的是
`{glia, non_glia} × {Sox9−, Sox9+}` 这个 2×2 —— `marker` 会把 soma 判定整个丢掉，
`full` 又保留 GFP/RFP 的无谓区分，两条规则都表达不出来。类名刻意叫 `non_glia`
而不是 `neuron`：发育期 glia 形态像 neuron，YOLO 的 neuron 判定不可信。

文件夹名按 `normalize_class_key` 匹配，所以 `glia_3_GFP` 那种拼法照样命中。
启动时 `check_class_resolution` 检查三件都会静默出错的事，任何一条都会打 WARN：
一个文件夹被两个类认领（重复计数、类之间不再互斥）、**一个文件夹没被任何类认领**
（那批细胞从所有计数和所有分母里消失，打字错误就是这个后果）、某个样本没有 map
里点名的文件夹。map 定义会原样写进 `methods.md` 和 ReadMe sheet —— 合了什么就是
类的定义本身，光看类名恢复不出来。

### 关于类名里的 `3`（已在磁盘上改名，此节留作背景）

曾经 s11/s12q/s12t 的类名是 `neuron_3_GFP`，s8/s10/s18 是 `neuron_GFP`。原因是那三个
样本的 GFP tile 目录名叫 `GFP_3`，而 `brain_detector` 的 `stitcher._merge_class`
按 `_` 切分再 `sorted(markers_a | markers_b)` 拼类名，于是 `3` 被当成一个独立 marker
并排到了 GFP 前面——**是文件夹命名失误，不是两批检测**。

它只挂在 GFP 阳性的类上（`RFP` / `RFP_Sox9` 完全没有 `3`），检测端 Single Marker
Positivity 表里 `3` 的计数和 `GFP` 一模一样（s11 都是 233,174，s12t 都是 129,180）
——同一列重复了一行，不是多出一群细胞。计数本身正确，不需要重跑。

**2026-09-04 已把 `raw_data/` 和 `TSC_ants/` 下所有 `*_3_GFP*` 改名为 `*_GFP*`**
（200 项：24 个 centroid CSV + 176 个 `cell_registration/` 子目录）。改名前验证过
两种拼法从未在同一样本共存、无目标冲突、每个 `cell_registration` 改完仍是 12 个类；
改名后重跑 `group_stats.py`，5271 行结果**逐行完全一致**。
回滚记录在 `<Registration>/rename_3_GFP_to_GFP.json`。
旧的 `clearmap/TSC_clearmap/` 下还有 32 个未改（已弃用的管线，没动）。

**丢弃纯数字 token 的规则保留**，因为改名只清理了当前这批数据：旧 ClearMap 目录、
以及以后任何再次踩到 `_merge_class` 这个坑的数据仍然靠它兜底。
`test_stats.py` 里有对着当年那两套 12 个类名逐一比对的用例。

`check_class_resolution()` 是这条规则的防呆：如果某个样本里同时存在 `neuron_GFP` 和
`neuron_3_GFP` 两个**真的不同**的类，丢数字 token 就会把它们加起来重复计数——那种
情况会在 `group_stats.py` 启动时打 `[WARN]`；同一个类在不同样本解析到的文件夹数量
不一致也会报。

## 指标

| 指标 | 定义 |
|---|---|
| `Count` | 该区 + 其所有子区的细胞数 |
| `Percentage` | 占该类全脑细胞的 % |
| `Density` | 每 mm³ 细胞数，分母是**该样本自己的**分区体积 |
| `RegionProportion` | 占同一区内全部 base 类细胞的 %，免疫于样本间检出效率差异 |
| `Volume` | 分区体积本身，mm³ | 形态学表型 |
| `RelativeVolume` | 该区体积 / 分析范围内总体积 × 100 | 消掉整体脑大小和视野差异 |

`Volume` / `RelativeVolume` 与细胞类无关，每个区只检验一次，`class_name` 记为 `region`
（count 门槛用该区全部 base 类细胞之和）。

`RegionProportion` 的分母只取 6 个互斥 base 类，**不含** combined 类——后者互相
重叠，加进去会重复计数、比例不收敛到 100%。

### 密度的分母为什么要过 brain mask

样本是半脑，切割面不是每只都正好落在解剖中线上（PROGRESS_LOG 2026-08-29）。
切短了的样本，中线附近的区在图谱里体积照旧、组织却没了，用全体积当分母会把密度
系统性压低。所以：

* `coverage` = 该区 warp 后落在 brain mask 内的体素比例
* `density_denominator: covered`（默认）→ 分母只算真正成像到的那部分
* `region_filter.min_coverage` → 覆盖率不够的区，**只在该样本上**置 NaN，其余样本
  照常参与检验，`n_a`/`n_b` 记录实际贡献了几只

另外 `labels_in_sample` 本身已经在 `crop_for_registration` 之外清零，所以裁进组织
也会让分区体积缩水。`volume_ratio_to_median`（某样本该区体积 / 各样本中位数）是
不依赖 brain mask 的第二重信号，在 `per_sample_region_volumes.csv` 里。

## n=3 vs 3 怎么读

这一条决定了上面所有数字的读法：

* **精确置换检验在这个设计下不可用**。6 只分成 3+3 只有 C(6,3)/2 = 10 种划分，
  双侧置换 p 的下限是 0.1，**永远到不了 0.05**。所以只能用 Welch t（代价是要接受
  正态假设），并把效应量摆在旁边。
* Welch 在 n=3v3 时 df 在 2.4~4 之间（取决于两组方差比）。等方差时 raw p<0.05 需要
  |Hedges' g| ≈ 1.8；但 BH 之后阈值随 family 大小陡升——m=17 需要 |g| ≈ 4.2，
  m=98 需要 |g| ≈ 6.7。**决定成败的是 family 大小，不是检验本身。**
* 因此 `region_filter` 里那两项才是真正决定有没有结果的开关：
  * `levels` — 每一层是独立的 FDR family，level 7 单层就有 324 个区。先粗后细。
  * `include_ids` — 预先指定要检验哪些区。**这是这里能拿到的最大一笔 power**，
    见下面一节。
  * `min_total_count` — 细胞数太少的区连噪声都算不上，只会撑大 family。
* 输出里 `hedges_g` / `g_ci_lo` / `g_ci_hi` 用的是小样本校正（n=3 时 Cohen's d 会
  高估 25%，J = 1-3/(4N-9) = 0.8）。**按效应量排序，把 p_fdr 当筛子，不要当结论。**
* **要看 CI**：n=3v3 时 g 的标准误是 sqrt(6/9 + g²/8)，即使 g=4，95% CI 也有
  [0.8, 7.2]。所有"显著"结果的效应量本身都只有数量级精度。

### 排除区域：必须在 rollup 之前

`region_filter.exclude_ids` 和 `include_ids` 作用完全不同：

| | 作用点 | 效果 |
|---|---|---|
| `include_ids` | 只挑"检验哪些区" | 不影响任何分母 |
| `exclude_ids` | **rollup 之前**打在逐区原始计数/体素上 | 该子树从所有祖先的 Count/Volume 里消失，也从 `Percentage` 和 `RelativeVolume` 的分母里消失 |

制备时有缺损的结构（小脑、嗅球）必须走 `exclude_ids`。否则每个别的区的"占比"都会
取决于那一只样本的小脑碰巧留下了多少——那不是生物学差异。

实现上就是在 `direct`（未 rollup 的逐区值）上把被排除子树清零再 rollup，于是
root 处的数自然变成"分析范围内的总量"（`cell_tables.class_counts` /
`region_volumes.rollup_volumes`，各有一个测试盯着祖先节点是否也被扣掉）。

当前配置排除 `[512 Cerebellum, 507 MOB, 151 AOB, 1016 onl]`，共 98 个区。依据是实测
覆盖率（六样本 min/mean）：CB 0.33/0.75、MOB 0.57/0.93、onl 0.01/0.66，
对比健康的 CTX 0.98/1.00、HPF 0.99/1.00。config 注释里还列了两个候选
（`354 Medulla` 0.39/0.76、`73 ventricular systems` 0.63/0.85）没有默认排除。

**注意小脑相关的纤维束不在 512 子树下**（`arb` 小脑白质、`cbc` 小脑连合挂在
fiber tracts 底下），如果也要去掉需要单独列。

### 分层校正与门控

`stats.correction_by_level` 给每层单独指定校正方法，`stats.gatekeeping` 打开
固定序检验：**只有当某区在上一个被检验的层级上通过了，才继续检验它的子树。**

当前配置：

`stats.test` 可选 `welch`（默认，不等方差）、`student`（合并方差，恒定 df=4）、
`moderated_t`（经验贝叶斯方差收缩，见下节）。没有非参数选项不是遗漏——3v3 下置换
检验和 Mann-Whitney 的双侧 p 下限都是 0.1。

### `moderated_t`：深层的可选方案，但要连着它的标定问题一起读

深层的瓶颈不是多重检验，是**每个检验只有 4 个自由度**。`moderated_t` 把同一 family
内各区的方差往一个跨区拟合的先验收缩来换自由度（实测 df 4 → 7.5~20.5）。
这是 Smyth (2004) 的方法，也就是 R 包 limma 实现的那个——**这里是按论文重写的
numpy/scipy 版，不是 limma 的封装**（Python 没有 limma 移植；要用真 limma 得走
rpy2 或直接跑 R）。写 methods 时应引 Smyth (2004)，不要写成"用了 limma"。

层内借方差是合法的（同层的区互斥，有恒等式 `sum(rollup@L) = root − sum(direct 更浅层)`
验证过），跨层则不合法。

**但它在本项目的 family 尺寸下是偏松的。** 模拟 n=3v3 全空假设、1500 次重复：

| | 边际 p<0.05 | BH 的 FWER（应 ≤5%） |
|---|---|---|
| moderated_t, m=15 | ~5% | **9.9%**（trend 10.6%） |
| moderated_t, m=30 | ~5% | **7.7%**（trend **14.9%**） |
| moderated_t, m=50 | 5.2% | **6.5%**（trend 11.3%） |
| moderated_t, m=200 | 5.0% | 5.3%（随 m 收敛） |
| welch | **3.2~3.6%** | 2.0% |

边际标定是对的（m=5000 时 5.00%，说明实现无误），**问题在 BH 那一层**：所有区共用
同一个估计出来的先验，这是 BH 吸收不了的共模依赖；`variance_trend` 多估一层结构，
所以反而更糟。

**所以两者是把真值夹在中间，不是谁对谁错**：welch 偏保守（边际 3.5% vs 名义 5%），
moderated_t 偏松（FWER 高 1.3~3 倍）。本数据两者都配 bh 时的重叠：

| | welch+bh | moderated+bh | 两者都有 |
|---|---|---|---|
| L6 | 1 | 5 | **HIP** |
| L7 | 2 | 9 | **CA, DG** |
| L8 | 0 | 2 | 0 |

**读法：两者都出现的区（HIP / CA / DG）可以当确证；只有 moderated_t 出现的
（RHP, RSP, VIS, ILA, SUB, ProS, PRE, PAR, VISl/li/p …）当线索。**

家族太小时会自动回落：`< 12` 个区退回 Welch，`< 25` 个区不启用 trend
（不加这道保护时 L2 的先验 df 在 0.6~49.1 之间由噪声决定）。实际用了哪条路径记录在
输出的 `test` / `test_note` / `prior_df` / `test_df` 列里。

| 层级 | 区数 | 校正 | 角色 |
|---|---|---|---|
| L2–L4 | 8–36 | `holm`（FWER） | 确证性主假设 |
| L5 | 46 | `bh`（FDR） | 确证性 |
| L6–L8 | 82–153 | `none` | **描述性**，只在已通过的分支内 |

**先说清楚门控不能做什么。** 门控把搜索范围缩小（L7 的 family 从 98 降到 33），
但它**不控制任何错误率**：33 个同时检验里，即使全是空的，也期望有 33×0.05 = 1.65 个
达到 p<0.05。所以**不校正的层做不出逐区的推断性声明**，任何单个区都可能是偶然。

换成 FDR 也救不回来——对门控之后的 family 做 BH，实测 L6 剩 1、L7 剩 0、L8 剩 0。
不是"FDR 太严"，是数据在那个深度确实够不着（L7 最小 p=0.00536，BH 首关需 ≤0.0015）。

**那 L6-8 的可解释性在哪里？在集合层面。** 输出里每个 family 都带四列：

| 列 | 含义 |
|---|---|
| `n_raw_sig_in_family` | 该 family 里 p<alpha 的区数 |
| `expected_false_in_family` | 纯偶然的期望个数 = m × alpha |
| `family_enrichment_p` | 单侧二项检验：全空时看到这么多的概率 |
| `est_false_frac_in_family` | 期望假阳 / 实际命中，即这份名单里大约多少是噪声 |

本数据实测：

| 层 | m | p<0.05 | 偶然期望 | 二项 p | 估计假阳 |
|---|---|---|---|---|---|
| L6 | 19 | 7 | 0.95 | 2.3e-05 | 14% |
| L7 | 33 | 12 | 1.65 | **3.2e-08** | 14% |
| L8 | 41 | 11 | 2.05 | 3.8e-06 | 19% |

**所以 L6-8 的正确读法是两句话，不是一句：**

1. 「没有任何单个亚区达到校正后显著」——诚实，不能绕过
2. 「但这批亚区整体富集远超偶然（P=3e-8），约 14% 预期为假阳，按效应量排序靠前的
   最可能是真的」——这是能成立的推断，也是后续验证该往哪儿做的依据

换句话说，深层回答的不是"哪个区显著"，而是"**差异是弥散在整片还是集中在少数亚区**"。

粗层级那边则相反：区数少，FWER 负担得起，拿到的是逐区的强结论。Holm 一致优于
Bonferroni，没有理由用后者。没开门控却配了 `none` 层时 `group_stats.py` 会打 `[WARN]`。

输出里 `correction` / `m_family` / `p_adj` / `exploratory` / `gated` 记录了每行走的
哪条路，加上面那四列 family 统计。**`exploratory=TRUE` 的行不要写"显著"**——要报
就报 family 层面的富集和效应量排序。`methods.md` 会自动附上那张富集表。

门控在真实数据上的收敛效果（每层实际检验的行数）：
L2 558 → L3 9 → L4 10 → L5 12 → L6 19 → L7 33 → L8 41。
注意 L7 的 family 从无门控时的 98 降到 33——门控本身也在提高功效。

### `region_filter.include_ids` 是什么，为什么它是最重要的那个开关

一串 CCF structure id 的白名单，**子树自动包含**（`ontology.descendants_of`），
写 `[1089]` 就等于"海马结构及其下面所有子区"。留 `null` 表示不限制。

它之所以关键，是因为 BH 校正的严格程度只取决于**同一个 family 里检验了多少个区**：
family 有 m 个区时，最显著的那个必须 `p < 0.05/m` 才能过。这里一个 family =
一个 (class, metric, level) 组合。所以白名单不是"少看几个区"，是直接改校正阈值。

用本数据实测（GFP / Density / level 7，同一批 p 值，只改白名单）：

| `include_ids` | m | BH 阈值 | 最小实测 p | 过 FDR |
|---|---|---|---|---|
| `null`（全部） | 98 | 0.00051 | 0.00115 | **0** |
| `[688,623,549,1097,512]` 灰质五支 | 97 | 0.00052 | 0.00115 | **0** |
| `[315,1089,477]` Isocortex+海马+纹状体 | 81 | 0.00062 | 0.00115 | **0** |
| `[1089,477]` 海马+纹状体 | 17 | 0.00294 | 0.00115 | **4** |

同样的数据、同样的 p 值，白名单窄下来结论就从"什么都没有"变成"4 个区显著"。

两条实践要点：

* **粗白名单在深层级没用**。灰质五支在 level 4~5 能把 family 从 36→8、54→26
  （砍掉的几乎全是纤维束和脑室：`aco cing cpd fa fp int or st alv ec fi ml sm` …
  以及覆盖率本来就不够的中脑/脑桥），但到 level 7~8 几乎不起作用——那个深度上本来
  就全是灰质。要在皮层区/海马亚区这一层拿到 power，白名单必须窄到**十几个具体结构**。
* **必须先定后跑。** 上面那张表也是"怎么把没有的结论做出来"的示范：先看 p 值再挑
  白名单就是 p-hacking。白名单要按课题假设写死在 config 里，跑之前定。

顺带一个和白名单相关的观察：目前唯一过 FDR 的几条里，最强的是
`lateral forebrain bundle system`（纤维束）。纤维束里的"细胞密度"在生物学上不好解释，
更像归区误差；灰质白名单会把这类结果一并挡掉，这本身也是它的价值。

层级深度参考（DeMBA/CCFv3 各支深浅不一，所以按 id 圈比按 level 圈自然）：
`Cerebral cortex` L3 · `Cerebellum` L2 · `Thalamus` L4 · `Isocortex` / `海马结构` L5 ·
`Caudoputamen` L6 · `Primary motor area` L7 · `Field CA1` / 皮层分层 L8。
**注意 `levels: [2,3,4,5]` 根本够不到皮层分区**，要看皮层区得开到 6~8。

## 先跑 qc_samples.py

n=3 vs 3 时，任何把六只样本排成和分组一样顺序的干扰变量，都和真效应无法区分。
`qc_samples.py` 对每个逐样本量报告"两组是否完全不重叠"，以及同一个量是否把
config 里声明的 `batch` 分开。当前数据上它会报出两件事：

1. **未归区（background）率和分组完全分离**：对照 7.6/10.7/14.4%，实验 3.0/4.9/5.7%，
   没有重叠。**已查清，是预期行为不是混杂**：部分样本切割时越过中线，检测到了对侧
   半球的细胞，画 mask 时被刻意排除了那部分组织（`damage_labels`，见 PROGRESS_LOG
   2026-08-29）。这些细胞本来就没有图谱对应物，归到 background 是正确的，越线越多的
   样本 background 率自然越高。

   为什么不影响结论：`Percentage` / `Density` / `RegionProportion` 的分子分母都只用
   **已归区**细胞（`total_valid`，见 `cell_tables.valid_region_ids`），被排除的对侧
   细胞压根不进任何分母。唯一要留意的是 `n_cells_total` 这类原始检出数在样本间不可比，
   不要拿它当分母。
2. **`GFP_RFP` 双阳占比按（当年的）`GFP` / `3_GFP` 命名分界完全分开**（21~23% vs
   28~30%）。这个分界**不是检测批次**——见上面"关于类名里的 3"，那批命名已改掉。
   两边检测参数一致、计数准确，所以这条分离没有已知的技术解释；它也不沿着实验
   分组走（s11 是对照，s12q/s12t 是实验），所以也不是组间效应。n=3 vs 3 时一次
   完美的 3/3 分割本身就有 1/10 的概率偶然出现，目前按巧合处理，记在这里免得
   下次看到又重新惊讶一遍。

## 组会用图：一条命令出全套

```bash
conda activate antsreg
./scripts/make_figures.sh stats/configs/tsc_marker_ungated.yaml      # marker 6 类
./scripts/make_figures.sh stats/configs/tsc_group_analysis.yaml      # MADM 4 类
./scripts/make_figures.sh stats/configs/tsc_full_ungated.yaml        # 胞体 x marker 12 类
```

图落在 `<output.dir>/figures/` 下面按类型分的子目录里，每张同时出 PNG（贴幻灯片）
和 PDF（矢量，进 Illustrator 还能改字）：

```
figures/
  00_index/       summary_<指标>.png —— 从这里开始看
  bars/           体积 / 计数 / 密度 / 覆盖率 / 类别组成
  density/        逐样本密度图，一个类一张（最多的就是这些）
  significance/   组间显著性图，只有真有东西的 family 才出现在这里
  volcano/        火山图，一个类一张
  forest/         效应量图，要手动跑才有
```

平铺一个目录到三十来个文件就没法找了，而全展开那一版有一百五十张。`density/` 单独
分出来是因为它是一个类一层一张，数量上压过其他所有类型。

**默认画遍 config 里的每一个细胞类**：marker 口径 11 个，MADM 口径 8 个。脚本不认死
任何一套类名——base 类从 `class_map` 的 key（有的话）或 `classes` 列表读，"全部细胞"
那个 combined 类靠比较成员集合找出来，不靠猜名字（`group_stats.class_vocabulary`）。
所以同一条命令在两个口径上都能跑。设 `CLASS=<类名>` 可以只画一个类，调试时方便，
但**全画才是该用的默认**：看完 p 值再挑要画的类，和看完 p 值再挑 `include_ids` 是
同一种 p-hacking。

### 先看 `summary_Density.png`

一次全画会出五十来张图，没有索引根本没法用。那张图就是索引：一行一个细胞类，一列
一个层级，格子里写"过校正的区数 / 被检验的区数"，有东西的格子才染蓝。打开任何一张
图谱图之前先看它，就知道哪几个格子值得看。

**它本身不是结果。** 一个格子就是一个校正 family，校正发生在格子内部；整张表里有
七八十个 family，这件事没有被任何东西校正过。它是"去哪儿看"的地图，不是"发现了
什么"的清单。

三个脚本，共用 `stats/plot_style.py` 里的配色，所以对照组在哪张图上都是蓝的。

| 脚本 | 出什么 |
|---|---|
| `plot_bars.py` | 体积 / 计数 / 密度柱状图，逐样本点叠在柱上；覆盖率图；类别组成堆叠图 |
| `plot_atlas_panels.py` | 冠状面：逐样本密度图，和"显著区上红下蓝"的组间图 |
| `plot_effects.py` | 索引图、火山图（默认出）和 forest 图（要手动跑，见下） |

```bash
# 柱状图：volume / cortex-count / cortex-density / composition
python -m stats.plot_bars --config ... --preset all --region "Cerebral cortex"
# 换任意区、任意指标
python -m stats.plot_bars --config ... --regions "Hippocampal formation,Isocortex" \
       --metric Density --classes GFP_any

# 图谱切面：--n-coronal 1 是中央那一刀（幻灯片用），调大出一排 survey。
# --all-classes 一次画完所有类，图谱只加载一次，比在 shell 里套循环快得多
python -m stats.plot_atlas_panels --config ... --mode both \
       --all-classes --metric Density --levels 3,5
python -m stats.plot_atlas_panels --config ... --mode both \
       --class-name GFP_any --metric Density --level 5      # 只要一个类

# 索引图和火山图
python -m stats.plot_effects --config ... --kind summary --metric Density
python -m stats.plot_effects --config ... --kind volcano --all-classes \
       --metric Density --levels 2,3,5
# forest 图：横轴就是 Hedges' g，所以不在 make_figures.sh 的默认清单里，
# 需要一张效应量图时再手动跑
python -m stats.plot_effects --config ... --kind forest --metric Density --level 5 --top 20
```

### 这几张图里被刻意设计过的地方

* **柱状图一定画出每一只。** n=3v3，柱+误差棒只是两个数字装成分布的样子，看不出
  差异是不是一只动物扛起来的。点的形状按样本固定，同一只在每张图上都是同一个形状。
  误差棒是 SD 不是 SEM——SEM 在 n=3 时只有三分之一长，看着像根本没有的精度。
* **小多图，不是一根共享坐标轴。** GFP 的细胞数是 GFP_RFP_Sox9 的十倍，摆一起画
  小的那些就只剩一条缝。每个 panel 自己一根从 0 起的轴。
* **体积图后面永远跟一张覆盖率图。** 半脑是手切的，"体积小"可能是脑小，也可能是
  切得多。覆盖率是把这两件事分开的唯一依据，不放上去等于请人把解剖误差读成生物学。
* **图谱上只有一种灰。** 灰 = 测了但没到 raw p < alpha，这是一个结果。根本没测的区
  留白，因为它没有可报告的东西——给它上色只会让人把"没有结果"读成"没有差异"。
* **显著性图分两档，靠描边不是靠第二套颜色。** 填色 + 黑描边 = 过了 family 校正；
  只填色不描边 = 只到 raw p < alpha，没扛住校正。两档共用同一条发散色标，所以效应
  大小可以直接跨档比。没描边的区是**线索不是结论**——它是这个 family 测的几十个区
  里的一个，校正的意义恰恰就是这类区里有一部分是碰运气碰出来的。
* **两档都空的 family 根本不出图。** 一整张均匀的灰不比索引图多说任何事，还会把
  `significance/` 淹掉。这个目录里出现的每一张，都是真有东西可看的。
* **火山图上那条虚线不是 p=0.05。** 是该 family 的校正实际要求的原始 p（BH 下就是
  过关行里最大的那个 raw p）。画 0.05 等于展示一条从没用过的门槛。
* **柱状图上不打星号，也不写 g。** 只打 `p_adj`，不显著就明写 n.s.；原始 p 过 0.05
  但校正后没过的，写成 `n.s. (raw p = ...)`。要看效应量就去看 forest 图。
* **没被检验的区一律不画。** 柱状图里 `root`（比最浅的检验层还浅）和被
  `region_filter` 丢掉的区直接不出 panel，图谱上留白。一根没有 p 值的柱子摆在有
  p 值的柱子旁边，等于请人把两种不同性质的陈述当成一回事比。真要看，
  `plot_bars.py --include-untested` 会把它们加回来并标明为什么没有检验。
* **L6 及更深的显著图标题里会加一句"按 family 读"。** 深层是一次全脑自由搜索，
  染色的区是线索不是逐区结论。

## 热图

下面这两个是**探索**工具，和上一节的组会用图分工不同：`plot_heatmaps.py` 一次铺开
冠状+矢状十张切面用来找线索，napari 那个用来现场翻；要往幻灯片上放的是上一节的
`plot_atlas_panels.py`。三者共用 `region_maps.py`，颜色含义一致。

**静态图**（`stats/plot_heatmaps.py`）：把某个 (level, 类别, 指标) 的统计量画到图谱
切面上，冠状面和矢状面各一行。

```bash
# 单张
python -m stats.plot_heatmaps --config ... --class-name GFP_any --metric Density \
       --level 5 --value hedges_g
# 所有有显著结果的组合，一次出全
python -m stats.plot_heatmaps --config ... --batch --value hedges_g
```

`--value` 可选 `log2fc` / `hedges_g` / `neglog10p` / `mean_a` / `mean_b`；
signed 的量用发散色标并以 0 为中心。默认只画 `p_adj < alpha` 的区，`--all-regions`
画出全部被检验的区。

**交互式 3D**（`../Registration_toolkit/tools/stats_view.py`，napari）：滑动查看，
右侧面板随时切 level / 类别 / 指标 / 统计量。右半球满分辨率加载 0.6 秒、重绘 0.15 秒。

```bash
cp configs/stats_view.example.yaml configs/stats_view.yaml   # 在 toolkit 里
python tools/stats_view.py
```

两边共用 `stats/region_maps.py`，所以颜色含义不会各说各话。

### 读图必须知道的三件事

1. **颜色是逐脑区的，不是逐体素的。** 一个区是一整片同色，图说明差异落在哪个解剖
   结构上，不是结构内部的分布。**这不是体素级统计图。**
2. **切 level 靠"每个体素读它在该层的祖先"**：标着 CA1（L8）的体素在 L5 图上显示
   HPF 的值。否则 L5 图只会点亮那些自身标签恰好在 L5 的零星体素。
3. **灰色 = 没有结果，不是没有差异。** 可能是没被检验、被覆盖率/最小计数过滤、
   或门控下祖先不显著所以根本没往下测。未校正层的图会在标题里标 `EXPLORATORY`。

## TSC FF vs FW：cortical plate 主分析（`tsc_ctx/`）

2026-12-11 定的方案，TSC 16 个样本（FF 8 / FW 8）的正式组间比较用这个。和上面的
`group_stats.py` / `block_stats.py` 相互独立，只复用 `ontology.py`、`region_volumes.py`、`plot_style.py`。

### 方案

| 分析 | 样本 | 类别（颜色合并 / 分颜色） | 模型 |
|---|---|---|---|
| `4ch` | 新批次 5 vs 5 | 5 / 15：astro、oligo、progenitor、glia_neg、non_glia × GFP/RFP/GFP_RFP | Welch |
| `3ch` | 全部 8 vs 8 | 3 / 9：Sox9+、Sox9− glia、Sox9− non-glia × 三色 | OLS：组 + 批次（新/旧） |
| `tf` | 新批次 5 vs 5 | 全部 Sox9/Olig2 核：仅 Sox9、仅 Olig2、共表达 | Welch |

- **分组**：FF = FF6/8/9/11/19 + TSC8/12q/12t；FW = FW2/6/7/8/11 + TSC10/11/18。效应都是 FF 相对 FW。
- **分类**：有 marker 时不看 YOLO 的 neuron/glia（any MADM + Sox9 = astro）；双阴时才按 neuron/glia 分。
  `3ch` 完全忽略 Olig2，新样本的 `neuron_Olig2` 归 non-glia，和旧样本口径一致。
- **颜色**：红绿细胞的 Tsc 等位基因相同，颜色没有基因型含义；两版都出，合并版是主结果。
- **脑区**：Cortical plate（695）和 Isocortex / OLF / HPF，都去掉嗅球（507、151、1016）。不做更细的脑区。
- **主指标（两个并列）**：每类细胞的绝对数量（半脑，log2），和该类占本区全部 MADM 细胞的比例（在 logit 上检验，倍数报两组平均占比直接相除）；
  `tf` 是三类核的数量和共表达占 Sox9+ / 占 Olig2+ 的比例。数量回答"有没有变多"，比例回答"增加是否偏向某一类"。
  密度是次要指标；体积只描述。体积和细胞归区都来自配准标签（labels_in_sample），配准边界误差会同时进入两者。
- **多重比较**：BH，按 分析 × 颜色方案 × 指标 × （cortical plate | 三个亚区）分 family。
  主要 = cortical plate 颜色合并；次要 = 亚区颜色合并、cortical plate 分颜色；亚区分颜色只作探索。
- `4ch` 的 10 个样本也在 `3ch` 里，两者不能互相验证。
- **稳健性**：精确置换、留一法、新旧批次各自的效应，以及三个敏感性版本：
  `glia_strict`（marker 只在 YOLO glia 上才算）、`chance_corrected`（扣除随机共定位）、
  `aligned_only`（去掉 Sox9–Olig2 错位的样本）。

### 跑法

```bash
cp stats/configs/tsc_ctx.example.yaml stats/configs/tsc_ctx.yaml
sbatch stats/tsc_ctx/extract.slurm        # 每个样本一个任务：提取 + 通道错位检查，约 5 分钟/样本
python -m stats.tsc_ctx.run_stats --config stats/configs/tsc_ctx.yaml     # 约 1 分钟
python -m stats.tsc_ctx.test_tsc_ctx      # 自测
```

提取结果缓存在 `<output_dir>/cache/`；重跑配准或检测后缓存会自动失效（看文件大小和修改时间），
重新 `sbatch` 即可。统计设置改了只需重跑 `run_stats`。

| 文件 | 内容 |
|---|---|
| `report.md` | 结果汇总、异常、每样本 QC |
| `tsc_ctx_stats.xlsx` | 全部结果，ReadMe sheet 有每一列的定义 |
| `figures/*_pooled.png` / `figures/by_color/` | 颜色合并 / 分颜色 |
| `figures/*_effects.png` | 效应量，主分析和三个敏感性版本并排 |
| `tests.csv`、`per_sample_values.csv`、`qc_per_sample.csv`、`anomalies.csv` | 原始表 |

### 往下一层、分颜色

```bash
cp stats/configs/tsc_isocortex.example.yaml stats/configs/tsc_isocortex.yaml
python -m stats.tsc_ctx.drilldown --config stats/configs/tsc_isocortex.yaml      # Isocortex 的 17 个区
python -m stats.tsc_ctx.by_color --run <run_stats 的 output_dir> --out <新目录>   # 分颜色的表和图
```

- `drilldown`：只检验数量在上一层（Isocortex 整体）过了校正的类，再在 17 个区内按类做 BH。密度和占比只作参考。
- `by_color`：只整理 `run_stats` 已有的分颜色结果，不重算；family 不变（cortical plate m = 15 / 9，三个亚区合在一起 m = 45 / 27）。

### 局部密度图：不以脑区为锚点（`density_map.py`）

```bash
cp stats/configs/density_map.example.yaml stats/configs/density_map.yaml
python -m stats.tsc_ctx.density_map --config stats/configs/density_map.yaml --sample TSC_FF9   # 约 6 分钟/样本
python -m stats.tsc_ctx.test_density_map
```

单位体积（3D 高斯）在**样本的真实图像**上取，图谱不参与密度计算；算完后才用 `labels_in_sample` 给热点命名，
所以配准误差只会叫错名字，不会造出热点。每个样本一个目录：

| 文件 | 内容 |
|---|---|
| `hotspots.csv` | 每个热点的体积、细胞数、密度、脑区 / 层的体积占比、最高点的原图像素坐标。`kind=density` 是绝对密度，`kind=ratio` 是除以所在脑区平均密度 |
| `areas.csv` | 每个脑区的平均密度、局部密度的分布、有多少体积是热点 |
| `maps/*.nii.gz` | 密度、比值、热点编号，和 `<样本>_fine_20um.nii.gz` 同一网格 |

热点是每个样本最密的 5%，所以**总会有**；`above_chance` 只排除计数噪声，单个 MADM 克隆也能通过。

`tile_edges: strip` 去掉每个 tile 右侧和下侧最后 128 px（细胞和组织一起去掉）：soma 检测在那里多切了一个窄 patch，检出数是别处的 2–8 倍
（见 PROGRESS_LOG 2026-12-12）。检测端修好并重跑之前都要开；`overlap` 更严格，去掉全部 tile 重叠带，用来核对。

10 个样本都跑完后做组间汇总：

```bash
python -m stats.tsc_ctx.density_groups --config stats/configs/density_map.yaml   # groups/：哪些脑区反复是热点，FF vs FW
python -m stats.tsc_ctx.density_depth --config stats/configs/density_map.yaml    # groups/layer_check/：层的差异换成到组织表面的深度再看
python -m stats.tsc_ctx.test_density_groups
```

每个脑在自己的图像里浓缩成每个脑区 / 层几个数，再做 5 vs 5，n = 脑。`p90` = 局部密度的 90 分位，`p90_relative` = 再除以该脑 plate 的平均密度；
`hotspot_share` 只作描述。sigma 有 50 / 100 / 200 和 `scaled`（按脑体积缩放），只在某一个 sigma 下成立的结果不算。

### 两个检查怎么读

- **随机共定位**：把 Sox9/Olig2 核平移 40 px（26 µm）再匹配一次，剩下的阳性率就是随机水平。真实的核互不重叠，
  所以这是上限，`chance_corrected` 是过度校正。
- **通道错位**（`channel_offset.py`）：cortical plate 按约 1.1 mm 分块，量两个通道之间的位移峰。超过 20% 的块
  偏移 > 5 px 就算错位。检测端每个 tile 只有一个平移，tile 在通道间有倾斜时，部分深度会留下几个 px 的偏移。

## 固定图谱小块：`block_stats.py`

逐区密度的分母是**样本空间**的体积，所以清透带来的整体缩放全在里面。这套数据里
它是量出来的，不是假想的：全脑体积 49.1–82.4 mm3，level 2/3 的 28 个结构里有 26 个
在一组里小 13–23%，而 RelativeVolume 是平的。固定在**图谱空间**的小块在每个样本里
体积都一样，除以它不改变任何统计量，指标变成"一块固定解剖领地里有多少细胞"。

块由 `Registration_toolkit/tools/pick_blocks.py` 产生，这里只读那份 `blocks.json`。
块的位置必须在看到分组结果之前定死。

```bash
python -m stats.block_stats --config stats/configs/tsc_blocks.yaml
python -m stats.block_stats --config ... --no-figures     # 只要表
python -m stats.plot_blocks --config ... --metrics Count,Share   # 只重画图
```

### 三个 family，按这个顺序读

| family | 是什么 | 能说什么 |
|---|---|---|
| `Primary` | 每个样本先对所有块取平均，再做 3v3 | 唯一有像样 p 值的一层，这才是分析 |
| `Per_Block` / `Redistribution` | 逐块检验，class 内 BH | 探索性。说"在哪儿"，而且只对 Primary 已经支持的结果说 |
| `Heterogeneity` + 梯度 | 效应到底有没有位置结构 | 见下 |

块不增加 n。逐块检验永远是 3v3，块在进检验之前已经被平均进它的样本里，任何地方都
没有把块当重复。

### 位置不一样，所以可以问"细胞是不是换地方了"

块的平均值看不见迁移：细胞从一块搬到另一块，平均值一点不动。所以有 `Share` ——
一块的计数除以**同一个样本**在所有块里的总数。注射量、清透、导板覆盖多少，这些
逐样本的"量级"项全在分母里，除掉之后剩下的只有位置。

三样工具，从粗到细：

1. **`I2` / Cochran's Q** —— 效应有没有位置结构。I2 接近 0 就是 28 个块只是同一个
   数的噪声副本，这种情况下"效应在第 17 号块"说的是哪个块抽到了好签，不是解剖。
2. **沿轴的梯度（Spearman ρ vs A-P / D-V / 距中线）** —— 迁移是梯度：细胞从一头
   离开，到另一头去。一个轴一个检验，而不是一个块一个检验，这是这个 n 下唯一还有
   一点把握度的空间问题。
3. **`Redistribution_Global`** —— 两组平均 share 向量之间的 total variation 距离，
   直接读作"要让两组对上，得有多大比例的细胞换块"，对着**精确置换**零分布。

### 两个 p 值是错的，所以都被置换替掉了

Q 的 chi2 p 假设逐块的 SE 是**已知的**；这里每个 SE 只有 2 个自由度，某个块碰巧抽到
小 SD 就会拿到巨大的权重，Q 随之膨胀。Spearman 自己的 p 是反过来的毛病：相邻块只隔
600 µm，明显相关，它的自由度是编的。

把**分组标签**打乱能一次修好两个：块的位置和块的噪声原地不动，只有对比被重新分配，
这正是问题真正要问的零假设。代价是 3v3 到处都有的那个下限——六个样本只有 10 种不同
的分法，**p 最小只能到 0.1**，所以输出的是排名不是显著性。表里 `p_Q_perm`、
`p_<轴>_perm`、`p_permutation` 就是它们，左边那列 chi2 / Spearman 的 p 留着只是为了
让人看见差多少。

这条能救回来的判断不止一个：`glia_MADM_Sox9` 沿距中线方向的 Spearman p 是 0.001，
置换之后是 0.2 —— 那个看起来很强的梯度大部分是空间自相关。

### 逐块成像质量：`Block_QC`

图谱分母不会因为组织没了就变小，所以块里真缺一块组织，读出来就是真的减少。**brain
mask 的覆盖率查不出这件事**：它是个包络，在每个样本的每个块上都读 1.00，包括 s18 那
两个空了五分之一的块。

能查出来的是 warped 的**强度图**。撕裂、气泡、采到样本边缘之外，都表现为一片近零的
体素。逐块报两个数：

| 列 | 含义 |
|---|---|
| `dark_frac` | 块内低于 `dark_rel` × **该样本自己**块内组织中位强度的体积比例 |
| `dark_cc_frac` | 其中**最大连通**暗区的比例。和 `dark_frac` 接近 = 一个洞；小得多 = 散点噪声，更可能是暗组织不是破损 |

阈值是相对的，因为 warped 图逐样本归一化（这六只的中位强度 0.088–0.152）。**别用
Otsu**，它在 light-sheet 上只圈亮细胞、把其余组织当背景。

这个量在本数据上是双峰的：干净的块**恰好 0.0%**，有问题的块几个百分点起，中间没有
东西，所以切在哪儿几乎不影响判定。当前配置（`dark_rel: 0.25`, `dark_max: 0.10`）标出
两个块，都在 s18：

| 样本 | 块 | dark_frac | dark_cc_frac |
|---|---|---|---|
| s18 | 2 | 20.6% | 20.0% |
| s18 | 13 | 17.0% | 16.9% |

紧随其后没被标的是 s12q 块 9（9.9%）和 s10 块 24（6.7%）。被标出的块里细胞数也偏低，
方向和"洞吃掉细胞"一致。

结果写到 `qc_blocks.csv`，以及 xlsx 里的 `Block_QC`（长表）和 `Block_QC_Dark`
（块 × 样本的矩阵）两个 sheet。

`qc.action: report` 只报告，`drop_block` 把它从**所有**样本里剔除。没有逐样本剔除这个
选项：那样每个样本的块平均会算在不同的块集合上，两组均值不再可比。剔除依据是图像，
与分组标签无关，所以在看结果之前跑它不构成挑选。

### 这套东西修不了的

* **块里真的缺了组织**，只是现在**查得出来**（见上）。指标本身仍然不会自动修正，
  `CoveredDensity` 用的还是 brain mask 的覆盖率。
* **层。** 要求整个立方体落在 Isocortex 里面，就够不着上层——它们是薄薄一层外壳。
  这些块采的是**深层皮层**，主要是 5 和 6a。只发生在 1–4 层的效应在这里看不见，
  径向（软膜到白质）的迁移表型也不在这套块能测的范围内，只有切向梯度可测。
* **n。**

### 图

`<output.dir>/figures/` 下三种，和 `plot_bars.py` 共用 `plot_style.py` 的配色和
逐样本 marker，所以同一只动物在所有图上是同一个形状。

| 图 | 画什么 |
|---|---|
| `bars/primary_<指标>.png` | 一类一格，两根柱六个点：块平均的组间比较 |
| `bars/blocks_<类>_<指标>.png` | 28 个块并排（按前后排序），下面一条是该块的 log2fc |
| `forest/gradient_<类>_<指标>.png` | 逐块效应对三条解剖轴，看有没有梯度 |

图上不打星号。`ps.p_label` 印的是校正后的 p 和它来自哪个 family；六只动物的时候，
一颗星就是在请人把一根柱子当成结论。柱子上永远有逐样本的点：n=3 的柱加 SD 须就是
两个数字扮成一个分布。

## 按皮层层合并：`laminar.py`

放射状迁移决定的是细胞停在**哪一层**，不是哪个区。逐区的结果（0913_01）已经说明
Sox9+ 的变化是整个 isocortex 一起动，所以这里把 isocortex 所有区的同一层合并，再做
3v3。

```bash
python -m stats.laminar --config stats/configs/tsc_laminar.yaml
```

### 分箱，以及为什么不是 5 层

分箱在 2026-09-14 定下，那时还没跑过任何按层的组间比较。

| 方案 | 箱 |
|---|---|
| `three_bin`（主分析） | upper = 1 + 2/3 + 4 ｜ L5 ｜ L6 = 6a + 6b |
| `two_bin` | superficial = 1 + 2/3 + 4 ｜ deep = 5 + 6a + 6b |

* **6b 并进 L6。** 图谱里只有约 57 µm 厚，83% 的体素离边界不到一个体素，比配准残差还薄。
* **L1 不单独成箱。** L1 和 L2/3 之间的边界是这批配准里最不可靠的线，两个方向都有问题：
  s10 部分皮层被压扁，L2/3 的细胞落进 L1 标签（占该样本 isocortex 细胞的 25.6%，
  沿原图 z 从 0.18 升到 0.52）；s12t 的 L1 标签落在软膜亮边上，几乎没有检出（4.6%）。
  其余四只在 11.5–15.7%。这个差距来自组织和检测，不是生物学。
* **L4 不单独成箱。** 43 个 isocortex 区里只有 25 个有 L4 标签。无颗粒区（MO、ACA、
  PL、ILA、ORB、AI、RSP、FRP、ECT、PERI）没有，所以合并后的"L4"只代表感觉皮层，
  而无颗粒区本该在 L4 位置的细胞已经算进了它们的 L2/3 和 L5。
* **L5/L6 这条线按可靠处理。** 两层都厚（约 270 / 500 µm），下面的胼胝体配得准。

每个方案必须把图谱在 root 下用到的**每一个**层标签都放进某个箱，否则直接报错。
漏掉一层会悄悄缩小所有分母。ACAv 的标签名里没有 "layer"（"Anterior cingulate area,
ventral part, 6a"），正则专门认这种写法。

### 指标

| 指标 | 算法 | 读法 |
|---|---|---|
| `LaminarShare` | 某类细胞在某箱的数 / 该类在所有箱的数（同一只动物） | **主指标。** 标记效率、剂量、脑大小都约掉，只剩深度。同一类的几个箱加起来是 1，一个箱升另一个就降，要一起读 |
| `BinComposition` | 某类在某箱的数 / 该箱所有标记细胞 | 比如 L5 里的 Sox9+ 占比。互补类（Sox9_pos / Sox9_neg）是同一个检验 |
| `Count` | 每箱原始计数 | 只作参考，带着标记效率（L1 细胞 7k–49k） |

比例给两种合并口径：

* `pooled`：各区计数先加总再相除，SS、MO 这种大区权重大。主口径。
* `area_mean`：每个区内先算比例，再对区取平均，每个区等权。任一只动物里细胞少于
  `area_min_cells` 的区整体剔除，保证六只平均的是同一组区；某区没有某箱的标签时，
  那个比例是**未定义**，不按 0 算。

不提供 Density：样本空间里合并的层带着约 20% 的脑大小差异，那已经被证明占了 Density
效应的一半。

校正 family 是 (scheme, pooling, metric, readout)，也就是同一个 readout 的几个箱，所以
m 只有 2–3。`role` 列标出 `primary`（three_bin × pooled × LaminarShare）、`secondary`、
`reference`（Count）。每行带逐样本值、置换排名，以及 `log2fc_without_<样本>`，专门用来
看 s10 这种单只动物撑不撑得住结果。

### 输出

| 文件 | 内容 |
|---|---|
| `laminar_tests.csv` | 全部检验 |
| `laminar_per_sample.csv` | 每样本数值，画图直接取 |
| `laminar_token_qc.csv` | **原始层标签**上的细胞占比 + `unassigned`。薄层的配准问题在这里看，分箱之后就看不见了 |
| `laminar_layer_map.csv` | 每个层标签 → 区、层、各方案的箱，外加每只动物的细胞数 |
| `laminar_counts_long.csv` | 长表计数 |

### 画图：`plot_laminar.py`

```bash
python -m stats.plot_laminar --run /data/hdd12tb-1/fengyi/COMBINe/stats/0914_03_laminar_iso
```

写到 `<run>/figures/`：`00_layer_label_qc.png`（原始层标签占比，每只动物一根柱），以及
`<scheme>/<role>_<metric>_<pooling>.png`。每张图一行一个 readout、一列一个箱，同一行的
箱要一起读。每格和 `plot_bars.py` 一样：组均值 ± SD，六只动物各一个点，标 raw p 和
p_adj，下方写置换排名（x/10）；去掉任一只后方向会反的，也在下方注明。

## 一份 Excel：`summary_workbook.py`

`block_stats.py` 写九张彼此独立的表，`composition.py` 的比例还写在另一个文件里，
哪张表回答哪个问题没人说。这个脚本把一次跑的结果重排成**一个 Excel、三个问题**。

```bash
conda activate antsreg
python -m stats.summary_workbook \
    --run     /data/hdd12tb-1/fengyi/COMBINe/stats/0911_03_stats_roi_mid50 \
    --config  stats/configs/tsc_roi_mid50.yaml \
    --out-dir /data/hdd12tb-1/fengyi/COMBINe/stats/0912_01_summary_roi_mid50
```

结果目录按 `<日期>_<当日第几次>_<分析特征>` 命名，和 `block_stats` 的输出目录同一套
规律。里面是 `summary.xlsx` 加一份 `source.json`，记下它读的是哪次 block_stats、
用的哪个 config、多少个 box、怎么分的组——没有这个，一个按日期和特征命名的目录
三周之后没法复现。不给 `--out-dir` 就写回 `--run` 目录。

**输出文件里不出现中文。** 注释和终端不是交付物，xlsx 是，它要发给别人、进别的工具，
那些地方不一定渲染得出中文。这条是靠断言执行的，不是靠记性：写进 sheet 的每一个
字符串在落盘前过一遍 `_assert_ascii_text()`，有中文就报错退出，不会静默发出去。

它只读那次跑留下的 csv 和 `blocks_used.json`，不碰原图，所以对任何一次历史结果都能
补跑。`--config` 必须是**那次**用的 config：class_map 对不上会直接报错退出，不会
静默给出一个分母不对的比例。

| sheet | 回答 |
|---|---|
| `ReadMe` | 每个 sheet 和每个指标的含义、本次的 box 数 / 分组 / 方向约定 |
| `Q1_Group` | **每个样本先对所有 box 取平均，再组间比较。**n 仍是 3 vs 3 |
| `Q1_PerSample` | Q1 的每样本数值，一行一个 (readout, metric)，画图直接取 |
| `Q2_PerBox` | **同一位置的 box 组间比较**，一个 (box, readout, metric) 一个检验 |
| `Q2_PerBox_Values` | Q2 的原始数值 |
| `Q2_Spatial` | Share 的异质性 I² + 全局置换：细胞是不是换了地方 |
| `Q3_BoxVolume` | **同一位置的 box 在两组里组织体积是否相同** |
| `Q3_BoxVolume_PerSample` | 每 box 每样本的组织体积 / 组织占比 / 暗区占比 |
| `Blocks` | box 的图谱体积、中心坐标、主要脑区 |

**读的顺序是 Q3 → Q1 → Q2。** box 定义在图谱空间，体素集合逐样本完全一致，所以
图谱体积按构造相同；能不同的只有里面有多少是组织。Q3 不过关的 box，它在 Q1/Q2 里的
计数差异混着组织缺失，不是生物学差异。两种失败方式分开记：

* `fail_group_diff`：BH 之后的组间系统差异。
* `fail_spread`：六个样本里组织占比的 min/max 低于 `qc.volume_min_ratio`。抓的是
  单只撕裂的脑——那种情况会同时撑大它自己那组的方差，检验反而看不见，而这里一只脑
  就是一组的三分之一。阈值用的就是 `block_stats` 当时决定剔除哪些 box 的那个数，
  所以这张表和实际剔除的清单一致，不会互相打架；`in_stats` 列标明该 box 有没有
  进入 Q1/Q2。

稀柱那次的实测：32 根柱子里 4 根被标出（`25` s18 组织只剩 53%、`16` s18 76%、
`30` s8 84%、`3` s18 90%），全部是 `fail_spread`，没有一根是组间系统差异，
和 `block_stats` 剔除的 `[3, 16, 25, 30]` 完全一致。

比例给两种口径，它们回答的问题略有不同，在 box 之间细胞数悬殊时会分歧：

| | 算法 | 取舍 |
|---|---|---|
| `Fraction_pooled` | 所有 box 的计数先求和再相除 | 方差小，大 box 权重大。`composition.py` 用的就是这个 |
| `Fraction_boxmean` | 每个 box 内算比例再对 box 取平均 | 字面意义的"所有 box 取平均"，每个 box 等权，更吵，box 内无细胞时无定义 |

两者的分母都是**同一只动物的全部标记细胞**（class_map 的四个基础类之和），所以
标记效率、注射剂量、透明化质量都被约掉——这个设计里没有内参，成分比例是唯一能
组内归一的量。

只有一个 box 的跑法（例如 ROI 中段）里 `Q2` 是空的，写一行说明而不是留一张空表：
一个 box 没有"在哪儿"，同位置的组间比较就是 Q1，Share 恒等于 1.0。

## 输出

```
<output.dir>/
├── heatmaps/                     静态热图 PNG，按 <类别>_<指标>_L<层>_<统计量> 命名
├── methods.md                    自动生成的统计方法说明，按本次实际生效的设置
│                                 逐条写出（检验、每层校正、门控、排除、样本量
│                                 下限），也作为 Methods sheet 进 xlsx。跑完会
│                                 打印在终端上
├── qc_depth_report.md            逐层解析深度的解读文档（自动生成）
├── qc_depth_by_level.csv         每样本 × 每层：reach% / 图谱粒度停留 / 真丢失
├── qc_depth_sinks.csv            真丢失沉淀在哪些区
├── qc_per_sample.csv / qc_marker_composition.csv / qc_separation.csv
├── region_stats.csv              长表，全部结果
├── region_stats_by_level.xlsx    ReadMe + 每层一个 sheet + 分区体积。每个 sheet 都带上级
│                                 层的 `L<k>_name` 列（**全名**，只到本层之上）和 `path`
│                                 全名链，所以 L07 sheet 里能直接把 L05_name 筛成
│                                 "Isocortex"，看这个大区下面的所有子区，不用回头对照粗
│                                 层 sheet。要紧凑的缩写版就把 Ontology.metadata_frame
│                                 的 ancestor_field 改成 "acronym"
├── region_volumes.csv / .xlsx    逐区体积报告：每样本绝对 mm³ + 相对 % + 覆盖率，
│                                 加两组均值/SD。被排除的区不在其中
├── per_sample_region_direct_volumes.csv
│                                 逐区**未 rollup** 的体素数缓存。存直接值而不是
│                                 汇总值，所以改 exclude_ids 不会让缓存失效
└── per_sample/
    ├── <sample>_region_summary.xlsx   每类 × 每区的 count/density/coverage
    └── <sample>_region_tree.xlsx      树形，含 "Lost cells" 行
```

### 逐层"丢失"：ClearMap 里见过的那个现象

`python -m stats.qc_depth --config ...` 专门量这件事，并生成 `qc_depth_report.md`。

"level 3 有 1000 个细胞、level 4 只剩 800" 是**预期行为**：每个细胞只拿一个图谱标签，
不同标签处在本体树的不同深度，落在标着 `SUB` 的体素上的细胞就停在 level 7。关键是
把两种情况分开：

| | 含义 | 算丢失吗 |
|---|---|---|
| `stop_atlas_leaf` | 图谱在这里根本没有更细的标签 | **否**，已是最细 |
| `stop_unresolved` | 图谱在别处用了它的子标签，这块体素只带父标签 | **是** |

**判定依据必须是标注本身，不是本体树。** CCFv3 的树比 DeMBA P5 标注实际用到的深度更深
——PRE / POST / SUB / PAR / ProS / AON / TTv / TTd / PIR 在本体里都有子节点，标注里
子区体素数**为 0**。按树判会把这些区的细胞全算成丢失（本数据上是 12–16%），
按标注判才是真数（**3.1–4.6%**）。`qc_depth.atlas_subdivides()` 用每个样本自己的
`*_labels_in_sample.nii.gz` 来判。

当前数据的结论：真丢失 3.1–4.6%，**level 6 之后不再增加**，没有把两组分开；
数据能支撑到 level 8（各样本仍有 71–74% 细胞在场），level 9 只剩 23–28%。
最大的沉淀是 `root`（0.94%，即 CCFv3 在海马-丘脑之间没有叶子标签的那条带子，
见 PROGRESS_LOG 2026-08-28）、`OLF`、`VL`、`fa`。

`_region_tree.xlsx` 的 `Lost cells` 是"归到某个区、但没能落到它任何子区"的细胞。
它解释了为什么一个类在 level 2 看着齐全、到 level 6 就少了一截——那部分细胞在更细的
层级上根本不出现。`Summary` sheet 按层给出累计流失比例，用它来决定能往下测到第几层。
