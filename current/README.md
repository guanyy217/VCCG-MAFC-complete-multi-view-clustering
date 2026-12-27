# VCCG-MAFC · Image Segmentation · Five evaluation starts

本示例对应现稿表 1 的设置、表 2 与表 3 的 IS 列，以及第 4.4 节的连接约束对照。只使用一份数据。仓库根目录的 `reproduce.py` 属于更早的十起点实验。复现实验时，请从仓库根目录运行下列命令。

## 安装和运行

Windows 64 位、Python 3.13.9、CPU 双精度、四个计算线程通过本机核验。建议在新的 Python 3.13 环境运行。保留整个仓库的目录结构。数据文件无需另行下载。

~~~shell
python -m pip install -r current/requirements.txt
python current/experiment.py fit --out demo
python current/experiment.py score --out demo
~~~

拟合阶段不打开类别文件。正式起点的预测均写完后再运行评分。重新实验请为两条命令指定相同的新输出目录。保留源码换行和文件名，程序会核对摘要。不同系统的数学库可能改变聚类结果。若有差异，先查引擎版本、再查候选排序和每次的分组，保留失败记录。

## 怎么从输入得到表里的结果

1. 读取 `data/features.npz`。图像分割数据共 2,310 个样本，两个视图的维数分别是 9 与 10。用固定置换打乱样本。每个视图按特征标准化，再按样本做二范数归一化，最后调整该视图的平均列范数。类别数已知为 7。申请 14 个锚点，按最小视图维数实际使用 9 个。
2. 用起点 0 单独校准 V 和 T。V 允许各视图学不同的公共连接，T 约束这些连接相同。两者各试 `study.json` 中的 18 组设置。先比较非空簇数，再比较相同输入下的 Calinski–Harabasz 指数，仍相同则选序号小的配置。序号从 0 开始。校准不使用真实类别。
3. 固定两套入选参数。用起点 1 至 5，在每个设置上各跑 V、T。B 只保留公共支，C 固定两级权重，D 只运行第一轮，这三者均使用 V 的配置。每个起点共七个结果。随后单独运行 14 个连接与权重对照，使用同样的五个正式起点。
4. `score` 读取 `data/labels.npy`，按相同置换对齐。ACC 先做最优簇名匹配，NMI 用两个熵的较大值归一化，ARI 为调整兰德指数。三者均乘以 100，按五次计算均值和样本标准差。程序比较全部 105 组结果的 315 个指标，绝对误差容限为 0.00000001 个百分点。起点 0 的结果不计入表格。

## 示例参数

| 版本 | 选中序号 | α | β₁ | β₂ | γₐ 与 γᵣ |
|---|---:|---:|---:|---:|---:|
| V | 7 | 0.01 | 1 | 0.01 | 1000 |
| T | 11 | 0.01 | 0.01 | 1 | 1000 |

λ 为 0.001，δ 为 0.00001，隶属度指数为 1。两轮外层更新。每轮两阶段分别以 20 与 50 步为上限。使用单纯形投影，第二阶段通过分块拼接的特征初始化。其他数据请重新从可观测特征校准，不要用类别分数挑超参数或起点。

## 核对表格

在 `demo/Image segmentation` 查看 `chosen.json`、`calibration.csv`、`summary.csv` 和 `scores.csv`。summary 里的 V 与 T 各自选参。scores 还包含互换参数的结果。记录下同一组参数下结论有没有改变。

| 版本 | ACC | NMI | ARI |
|---|---:|---:|---:|
| V | 63.51 ± 2.37 | 60.89 ± 5.15 | 49.68 ± 3.95 |
| T | 63.31 ± 5.91 | 56.06 ± 4.57 | 46.95 ± 6.51 |
| B | 62.06 ± 6.10 | 57.56 ± 8.53 | 46.47 ± 7.59 |
| C | 66.94 ± 2.92 | 61.21 ± 2.36 | 50.99 ± 2.53 |
| D | 67.85 ± 5.32 | 62.11 ± 6.56 | 53.31 ± 6.51 |

V 的 ACC 比 T 高约 0.20 个百分点。C 和 D 在本库都高于 V。仅凭这一列无法说明更新权重或第二轮反馈总有益处。

## 分开看初态、约束和有限步求解

在 `demo/Image segmentation/links` 查 `summary.csv`。第一个字母给出连接方式。V 用每个视图自己的初态。J、L、T 均从同一公共初态出发。J 允许后续连接分开。L 将连接 G 约束为相同，并保留每个视图各自的辅助变量 H 和乘子。T 同时共享 G、H 与乘子。中间的 A 表示更新权重，F 表示固定等权。末位是读取结果的轮次。原脚本对 L 只运行 A。后加的固定权重版本由下方的独立脚本复算。

在同一套 V 参数下，JA2、LA2 与 TA2 的平均 ACC 依次为 65.43、56.23 与 60.37。J 和 L 的初态、复制变量数和预算相同，只改变公共连接约束。L 和 T 的差值提示在有限步内，辅助变量的处理也会影响结果。这里的 T 沿用 V 的参数，与上表独自选参的 T 分开报告。

## 两级权重固定后再比较 J 和 L

最初的连接对照有 560 份预测。补充实验给 L 加入固定权重的两次读出，八库各五个起点共增加 80 份。两次读出来自同一次训练。起点 0 只作检查。新脚本单独运行，不影响原脚本和表 3 里的自适应结果。

在仓库根目录运行以下命令。固定每个视图的权重为 1/K，公共和私有分支各占一半。示例使用与 V 相同的序号 7 配置，无需重新选参。

~~~shell
python current/check_fixed.py fit --out fixed-demo
python current/check_fixed.py score --out fixed-demo
python current/check_fixed.py summary
~~~

前两步仅在 Image Segmentation 上运行。先保存起点 0 到 5 的全部预测，计分时只用 1 到 5。两种连接方式、两个轮次、五个起点、三项指标，共复核 60 个数值。第二轮 J 和 L 的平均 ACC 分别为 67.97% 和 56.55%，先逐次相减再取平均，得到 11.41 个百分点。

第三步用[各起点的分数](reference/fixed_weights.csv)汇总八库。表中 key 依次表示连接方式、权重方式和轮次。JF2 和 LF2 的八库平均 ACC 为 65.16% 和 61.67%，差值用未舍入的分数计算。J 在七个库领先，但在 ORL 上 J 为 77.85%，低于 L 的 79.70%。两种权重下的结论需要分开解释。

|第二轮的对照|ACC 平均差|NMI 平均差|ARI 平均差|J 的 ACC 领先库数|
|---|---:|---:|---:|---:|
|学习权重，JA2 减 LA2|4.20|5.29|5.59|8/8|
|固定两级权重，JF2 减 LF2|3.48|4.65|4.69|7/8|

每一项先平均同一库的五个配对起点，再对八库等权。固定权重时，去掉 MNIST-10k 后平均 ACC 差仍为 3.27 个百分点。改用学习权重后，J 和 L 的平均 ACC 都降低，分别低 0.78 和 1.49 个百分点。两者差距变大，不能据此说学习权重提高了 J 的准确率。两种权重下的对照共用样本和起点，属于事后分析。

## Data and scope

The script uses the single UCI Image Segmentation example in [the data directory](../data/). See [data attribution and transformations](../DATA.md). The five-start study retains the same features and labels as the earlier release. The older manifest lists historical settings. The settings and reference rows for this version are [here](study.json) and in [reference](reference/). The checks cover internal controls on one reused benchmark. External comparisons and a fresh independent dataset are outside this example.
