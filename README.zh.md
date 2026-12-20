# Scientific Coding RL Environment

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

[English](README.md) · [任务清单](catalog.json) · [运行指南](harness/README.md) · [对照结果](results/validated/docker-controls.json) · [SFT 快速上手](docs/TRAINING.md#中文说明)

模型在七个真实开源项目的修复前源码中查找问题、修改实现、运行测试。独立容器通过项目本身的 API 或原生 C++ 求解器检查行为，返回 0 到 1 的功能奖励。环境可用于基于可验证奖励的强化学习（RLVR）。

**0.2.0 题包**使用完整 Git 源码快照。每个工作区保留原仓库的目录结构、生产代码、单元测试、文档与已有构建文件。快照按提交导出，不含 Git 历史和外部子模块内容。

## 监督微调（SFT）

用[控制器修复](sft/examples/robotics.json)和 [CAD 关节变换](sft/examples/cad.json)两道公开题演示如何训练模型读取源码、提交补丁。脚本按已知参考解回放 7 次源码读取和 2 次补丁提交，生成 9 条有重叠上下文的 ShareGPT 样本。每条只监督末次助手操作。

    python3 -m sft.prepare
    python3 -m unittest -v sft.test_pipeline

无需下载题包或模型即可导出并检查数据。[中文训练指南](docs/TRAINING.md#中文说明)介绍 LoRA 训练、损失掩码和适配器复核。[采集脚本](sft/collect.py)还可接入教师模型，审核后通过独立 Docker 判分器筛选成功样本。

我们在 Qwen2.5-Coder-0.5B-Instruct 上[实跑了 9 步 LoRA](sft/run.json)，96 个 LoRA 参数张量均有变化，并完成[适配器重新加载验证](sft/reload.json)。两份参考补丁分别通过 38/38 和 9/9 项检查。学生模型在未见任务上的解题能力仍待评测。

## 七个领域的环境对照

| 领域 | 原仓库与任务 | 文件数 | 检查数 | 初始 | 部分修复 | 参考解 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 数学 | cbmc | 26,908 | 81 | 0.494 | 0.691 | 1.000 |
| 化学 | pymatgen | 2,598 | 21 | 0.524 | 0.905 | 1.000 |
| 生物 | scanpy | 639 | 22 | 0.364 | 0.727 | 1.000 |
| 地球科学 | flopy | 4,023 | 6 | 0.000 | 0.500 | 1.000 |
| CAD | build123d | 708 | 9 | 0.111 | 0.333 | 1.000 |
| 机器人学 | python-control | 338 | 38 | 0.105 | 0.947 | 1.000 |
| 物理 | tidy3d | 695 | 27 | 0.000 | 0.926 | 1.000 |

每次判分使用独立容器，按通过项数除以检查总数计算。同题的三份源码使用同一套检查。不同题目的检查粒度不同。

## 历史模型结果

四道原题有 Opus 会话和工具返回的测试记录。下表用 0.2.0 的独立检查重新评估这些题号下保存的代码补丁。每题同时复测了原始代码和参考解，逐项结果均与 Linux Docker 对照一致。

| 领域 | 归档补丁通过项数 | 功能分 |
| --- | ---: | ---: |
| 化学 | 19/21 | 0.905 |
| 生物 | 22/22 | 1.000 |
| CAD | 9/9 | 1.000 |
| 物理 | 2/27 | 0.074 |

[历史结果和复测方法](results/historical/README.md)列出原题测试范围、补丁来源和运行条件。数学、地球科学、机器人学在这批记录中没有历史模型成绩。新版题面上重新作答的模型成绩，以及同条件 Qwen 对照，仍待测量。

## 检查发行包

解压后在项目根目录执行以下命令，即可离线核对文件摘要、21 次 Docker 评分记录与 14 次 Harbor 试跑的结果。该命令只读已有记录。重新执行判分请按下节操作。

    python3 harness/check_release.py

[验证记录](results/validated/README.md)包含两种运行方式的对照说明。七份源码合计约 1.38 GB，编译、镜像和构建缓存还需要额外空间。磁盘空间有限时建议一次准备一个领域。Harbor 配置允许联网，运行模型生成的代码时请使用专用隔离环境。

## RL 交互与奖励

![RLVR 流程，展示完整源码工作区内的动作与观察循环、提交代码、独立验证与终局奖励。虚线表示未来训练接入。](docs/assets/rl-environment.zh.svg)

外部 rollout runner 提供模型与工具接口。每轮从固定提交的仓库状态开始，智能体读取文件、编辑代码、执行命令或本地测试，再根据工具返回的观察继续作答。完成后，将本题指定的生产代码目录交给独立判分器，按通过检查数占总检查数的比例返回 `reward.json.functional` 终局奖励。

图中的虚线表示外部在线训练器的接入位置。GRPO 留待后续接入，离线 SFT 可独立运行。基础设施故障与候选代码未通过检查需要分别记录，详见[训练接入说明](docs/TRAINING.md)。

## 安装可执行题包

GitHub 代码包提供运行工具、任务清单和结果。配套 [HF 数据集](https://huggingface.co/datasets/canxiusi/Scientific-Coding-RL-Environment)按题打包，含固定提交的完整源码、题面、参考解和独立判分器。在代码根目录运行以下命令安装控制器修复题，去掉 --domain physics 可安装全部七题。

    python3 -m pip install huggingface_hub
    python3 harness/install_tasks.py --domain robotics

公开 HF 数据集通过 [dataset-requirement.json](dataset-requirement.json) 锁定仓库提交与清单摘要。使用本地题包时可追加 `--dataset-dir /path/to/task-index`。安装器校验归档、任务文件和源码指纹，遇到已修改的工作区会保留作答。详见[运行指南](harness/README.md)。

[各题范围](docs/SCOPE.md)列出实际判分的功能。原题中的长报告、全量上游测试、云端仿真和多平台实验未计入奖励。环境对照使用已知补丁，项目尚未配置 CI。

原创编排脚本、文档及第一方内容采用 **MIT + NO CLAUDE 协议（`MITNC-1.0`，见 [`LICENSE`](LICENSE)）**；变更前的历史提交仍适用原 MIT 协议（见 [`NOTICE`](NOTICE)）。上游源码、补丁和依赖各自适用其原有许可，见 [NOTICE](NOTICE) 与 [licenses](licenses)。

## 发布前复核

[任务清单](catalog.json)列出七道题的起始提交与任务目录。公开前请查看[人工复核清单](REVIEWING.md)、[评分规则](rubrics/README.md)、[运行注意事项](SECURITY.md)和[上游许可清单](LICENSES.md)。Tidy3D 所选版本的 LICENSE 和 COPYRIGHT 分别指向 LGPL 和 AGPL，发布相关内容前需要确认适用条款。
