# RTX 3090 集群实验（52 × RTX 3090）

> 该目录独立存放 3090 集群实验，避免覆盖仓库根目录中的 A100/固定 20k 研究代码。**目前为整理入口；各实验的原始源代码、配置和结果仍需从 3090 集群同步。**

## 已核对的实验范围

- 原版 RAMER Batch20：卡内负样本、原始序列–结构/反应训练。
- MechPair Batch20：残基级结构与反应引导局部对齐。
- E1 Batch20：在 MechPair 基础上加入序列可部署的残基路由、route loss。
- 全局候选池＋屏蔽：在原版 RAMER 上跨 52 张卡共享候选，并屏蔽指定的同 RHEA / 同 accession 假负例。
- 发布版 RAMER：外部参照，不属于本机重训实验。

以上四组完整重训均使用全量约 267,386 条记录、52 张 RTX 3090、每卡 batch20、BF16、50 epoch。作者发布权重采用其配套背景，重训 checkpoint 的 EC 检索使用各自编码的 CLEAN100 背景。

## 关键结果速览（EC4）

各模型按**三个测试集的平均 ARI**从第 11–50 轮选 checkpoint，聚类为三个固定 K-means 种子的均值。该规则使用了三个数据集自身参与选择，因此只作**回顾性比较**。

| 模型 | Epoch | PRICE-149 ARI | NEW-392 ARI | RAM255 ARI | 三集平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 作者发布版 | 19 | 0.8052 | 0.6366 | 0.5450 | 0.6623 |
| 原版 RAMER | 47 | 0.8207 | 0.6839 | 0.5294 | **0.6780** |
| MechPair | 12 | 0.7862 | 0.6673 | 0.5216 | 0.6583 |
| E1 | 17 | 0.7785 | 0.6122 | 0.5193 | 0.6367 |
| 跨卡共享＋屏蔽 | 49 | 0.8192 | 0.6200 | **0.5775** | 0.6722 |

EC 检索若按 **PRICE-149 的 Top-1 / Max-sep 平均 hit rate** 选轮，六项 EC4 加权 F1 等权均值依次为：作者版 0.6416、原版 0.6341、MechPair **0.6494**、E1 0.6399、跨卡＋屏蔽 0.6365。该均值不等于将三数据集合并计算的 F1。

## 文件上传规则（已按用户要求固定）

**唯一保留的实验结果汇总文档：** `RAMER/EXPERIMENTS.md`。其中含实验说明、汇总表及原集群上的结果路径引用；这些路径指向集群内部，不保证在 GitHub 上可直接打开。

**上传：** 源码 `*.py`，运行与提交脚本 `*.sh`、`*.sbatch`，必要的说明文档（如 README）、少量不含私密信息的运行配置（如 `config.json`、`run.json`）。

**不上传：** 任何独立实验结果 CSV / JSONL、训练历史、评估表、日志、checkpoint、embedding、模型权重、原始训练集或 PDB。

## 建议保留的目录布局

```text
experiments_3090/
├── README.md                       # 本索引
├── .gitignore                      # 不上传数据、结果与日志
├── RAMER/
│   ├── EXPERIMENTS.md              # 从 /gf3/home/tlj/RAMER 复制的原始实验总记录
│   ├── train_model_multinode/      # 仅原版和跨卡训练源码、sbatch、配置
│   ├── train_model_mechpair/       # MechPair 训练源码与配置
│   ├── mask_ablation/              # 候选池/屏蔽消融脚本
│   └── evaluation/                 # 仅评估脚本；不上传独立结果表
└── RAMER_E1/
    ├── train_E1_3090.py            # E1 训练入口及依赖模块
    ├── runs/                       # 仅必要配置，不上传训练历史
    └── evaluation/                 # 仅评估源码
```

**为什么保持 RAMER 与 RAMER_E1 并列？** 原始 `RAMER/EXPERIMENTS.md` 中已有 `../RAMER_E1/` 等相对路径引用。保留这种层级，复制对应文件后文档链接才有机会正常工作；缺少的模型权重与数据文件可改为文字说明，不必上传。

## 上传约定

只上传：`*.py`、`*.sh`、`*.sbatch`、必要配置，以及总实验记录 `RAMER/EXPERIMENTS.md`。

**不上传**：独立 `*.csv`、`*.jsonl` 结果、其他实验日志/历史、模型 checkpoint、原始序列/PDB、GearNet 特征、CLEAN100 HDF5、缓存及 Slurm 输出。公开仓库在上传前须检查代码和配置是否包含访问令牌、内部服务器地址和其他不宜公开的信息。

## 同步流程

在有 GitHub 访问权限的 3090 集群登录节点（或有网络的本地电脑）：
1. 单独 clone `wslucy/ramer`，**不要在已有的 /gf3/home/tlj/RAMER 上直接 git init**。
2. 只将源代码、运行脚本、必要配置以及 `EXPERIMENTS.md` 按上述目录复制到 `experiments_3090`。
3. 用 `git status --short` 和 `du -sh` 检查改动大小。
4. 执行 `git add experiments_3090 && git commit -m 'Archive RTX3090 experiments' && git push origin main`。

不要把本目录的 A100 对照与 3090 运行记录混在一个表内而不注明 GPU、batch、数据量、精度和评估口径。
