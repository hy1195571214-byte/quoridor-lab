# Quoridor 三阶段训练流程

## 三阶段训练路线

2026-11-24 确定。第一阶段使用本地搜索型 AI 生成示范并作为 PPO 对手。外部历史棋谱从本路线的初始化输入中移除，既有语料及训练记录供复现实验使用。三个阶段共用独立的 Arena，主要棋力指标为 Elo。

| 阶段 | 交付模型 | 实验问题 |
| --- | --- | --- |
| 1. 搜索 AI 引导的基础训练 | MLP-PPO、CNN-PPO | 相同示范、对手、奖励和训练预算下，两种网络的棋力及学习效率有何差异？ |
| 2. MCTS 推理 | MLP-PPO-MCTS、CNN-PPO-MCTS | 冻结第一阶段对应权重后，搜索能增加多少棋力，单步需要多少时间？ |
| 3. AlphaZero-style 自我对弈 | MLP-AlphaZero、CNN-AlphaZero | 让搜索结果参与训练后，在统一 Arena 与算力预算下能达到什么棋力？ |

### Phase 1 · 搜索示范与在线 PPO

1. 使用本地 `SearchAgent` 生成搜索示范。当前已有贪心 `easy` 和 Minimax/Alpha-Beta `medium`、`hard`，通过 `choose(state)` 返回实际走法。先以固定种子和合法开局配对交换先后手，校准档位、记录版本及搜索配置。可复用 [搜索对战脚本](../training/examples/run_search_baseline.py) 做对手校准。已有基线输出可供核对棋谱和逐步记录，第一阶段的示范生成器使用同一规则引擎，按成对开局分配训练与验证集。在仓库根目录运行以下命令，可先完成搜索对手的基线对战。

   ```bash
   PYTHONPATH=training training/.venv/bin/python training/examples/run_search_baseline.py \
     --games 20 --seed 0 --opening-plies 4 --hard-time-limit-seconds 0 \
     --output data/search_baseline
   ```
2. 两种网络使用同一份示范、观察和合法动作编码。CNN 接收 `[8, 9, 9]`，MLP 展平相同输入。复用 `State.observation()` 的绝对视角、209 个动作编号和规则引擎的合法动作掩码。按完整棋局及镜像组划分示范训练和验证，保留教师档位、开局、种子及来源。用教师动作做掩码交叉熵暖启动策略头，保存预训练检查点作为对照。
3. 接入 `QuoridorEnv`，让当前模型亲自与搜索对手对战，以新采集的 rollout 执行 Maskable PPO。教师示范只进入模仿学习；PPO 的采样、旧概率、新概率与熵使用同一合法掩码。策略头输出 209 个 logits，价值头使用明确的学习方视角。自然胜负奖励为 +1 / −1，非终局为 0，双方合计最多 256 手。实现时要验证终局与截断的 GAE 处理，以及截断时取值状态和价值视角。
4. 对手课程从低强度搜索过渡到中、高强度，再加入混合搜索对手以及历史模型。先用开发 Arena 校准难度。连续 3 次独立开发评估胜率达到 70% 可作为试验晋级门槛。正式 Arena 使用独立的冻结开局和对手配置。
5. 两种架构先用相同 PPO 初始值试跑。学习率 0.0003，rollout 2,048，minibatch 256，每批更新 5 轮，gamma 0.99，GAE lambda 0.95，clip 0.2，entropy coefficient 0.01，最大梯度范数 0.5。先小预算筛参，再为两种架构分配同等调参预算。初步比较各跑 3 个独立种子。

### Phase 2 · 冻结权重，增加 MCTS 推理

对同一个 PPO 检查点比较直接选招和带搜索选招。用策略头提供合法动作先验、价值头评估叶节点，由现有规则引擎推进局面。树回传随行动方切换转换价值符号。正式对战关闭根噪声，按访问次数选招，记录 32、64、128、256 次模拟等预算下的 Elo 及单步延迟，并补做同决策时间比较。

在训练目录用 `python -m quoridor_lab.phase2_arena --course <课程目录>` 运行配对评估。程序核对两份 Level 5 合格权重的 SHA-256，沿用最终 Arena 的 100 个开局，红蓝各下 100 局。PUCT 探索系数为 1.5，合法动作先验温度为 2，叶节点的 PPO 价值限制在 [-1, 1]。同预算比较使用固定模拟次数，限时比较在单 CPU 线程上每手分配 10 毫秒，允许完成已开始的一次模拟。固定预算延迟用同一批局面单独计时，无跨决策的网络输出缓存。

固定预算结果、棋谱和耗时保存在课程的 `phase2-mcts/`。报告中单场对战的 ΔElo 来自自然胜负的比值，区间按开局成对重采样。用同一命令附加 `--full-64` 可以将两款 64 次模拟模型加入完整循环赛，沿用第一阶段的 105 个配对，补齐新增对阵后以 BFS 为 1500 重新拟合全部 17 个选手。完整榜内的差值衡量对整个对手池的增益。

### Phase 3 · AlphaZero-style 自我对弈

以规则引擎和当前网络进行 MCTS 自我对弈，保存局面、合法动作掩码、根节点访问分布和落子方视角的终局结果。使用访问分布训练策略头，使用终局结果训练价值头。初始试验可从每步 64 次模拟、每轮 200 局开始，再根据吞吐和 Arena 结果调整。截断单独登记，胜负标签只来自自然终局。每种架构可从 Phase 1 同架构权重开始，并设随机初始化对照。保留历史检查点并开展独立对战，记录相同训练样本和相同算力预算下的结果。

### 统一 Arena 与可复现记录

- **Elo 为主要指标。** 用连通的循环对战结果批量拟合，固定一个基准对手的内部 Elo。自然胜、和、负按 1、0.5、0 计分。步数截断和执行错误单独报告，与自然赛果分开。固定对手胜率、战术测试、训练效率和推理延迟各自报告。
- 正式评估按同一批多样化合法开局配对交换先后手。每个对手计划至少 200 局，其中先后手各半。冻结对手版本、模型、搜索预算和开局种子。报告胜负和局数、截断率、非法动作率及 95% 置信区间。确定性搜索优先使用固定深度或模拟次数，限时对照另外记录完成深度和耗时。
- 对手池从随机、最短路和本地搜索档位开始，可纳入独立的启发式和 MCTS 对手。战术测试覆盖进攻、防守、放墙、路径、跳棋、残局和墙体管理，允许多个合理动作。记录 Elo 随训练时间与样本数的变化、每手耗时以及各架构不同种子结果。
- 保存代码版本、规则与编码版本、设备、种子、训练配置、教师和对手配置、检查点、训练日志与对战棋谱。PPO 训练另记录策略/价值损失、回报、KL、熵、梯度范数和裁剪比例。

### 实现顺序与当前状态

第一阶段已接入搜索示范生成、MLP/CNN32 模仿暖启动、在线 Maskable PPO 和先后手配对的开发评估。第二阶段在相同的最终 Arena 开局上评估冻结网络与 MCTS。AlphaZero 自我对弈属于第三阶段。PPO 方法与掩码依据见 [PPO 笔记](../references/summaries/02_PPO.md) 和 [参考资料](../references/README.md)。

在 `training/` 按下文准备 `.venv` 后，可从该目录启动新一批试跑。两种架构共享同一份搜索示范，分别保存配置、日志、棋谱与权重。

```bash
RUN_DIR=data/training-runs/phase1-pilot

.venv/bin/python -m quoridor_lab.search_demonstrations --output "$RUN_DIR" --pairs 48 --workers 3

.venv/bin/python -m quoridor_lab.train_phase1 --architecture mlp --seed 0 \
  --demonstrations "$RUN_DIR/demonstrations.jsonl" --output "$RUN_DIR/mlp-seed0"

.venv/bin/python -m quoridor_lab.train_phase1 --architecture cnn32 --seed 0 \
  --demonstrations "$RUN_DIR/demonstrations.jsonl" --output "$RUN_DIR/cnn32-seed0"
```

默认先做 8 轮模仿学习，再做 8 次 PPO 更新，每次采集 2,048 个学习方行动。每次更新保存 `latest.pt`，模仿权重单独保存在 `warm_start.pt`。同一运行可用原参数、`--resume` 和更大的 `--updates` 继续。对局达到 256 手上限单独记作截断，训练将其作为有限时域的零奖励结尾。rollout 预算耗尽时仍活跃的对局使用下一学习状态的价值做 bootstrap。

本机 2026-11-24 的首批试跑位于 `training/data/training-runs/phase1-search-20261124/`。MLP 和 CNN32 共用 96 局示范，训练 76 局、验证 20 局。两者均在 CPU 上完成 8 轮模仿学习和 8 次 PPO 更新，每个模型采集 16,384 个学习方行动。末次开发评估中，两种模型对 `easy` 和最短路对手各为 0 胜 8 负。结果记录在各运行的 `metrics.jsonl`，供检查训练链路及后续复现实验。

### Level 1 正式训练

从各自有效的本地 PPO 试跑检查点继承 MLP 和 CNN32 的模型与 Adam 状态，正式轮次重新计数。训练样本全部来自当前模型在线采集。对手池按配对开局分配，每 20 局包含 14 局深度 1 搜索、4 局 BFS 最短路、2 局随机化深度 1 搜索，每个配对内交换先后手。双方合计最多 256 手，胜、负奖励为 +1、−1，其他奖励为 0。

每模型先训练 100 轮，每轮 2,048 个学习方有效动作。Batch Size 256，每批更新 5 轮，LR 0.0003，Gamma 0.99，GAE 0.95，Clip 0.2，Entropy 0.01，Value Coef 0.5，梯度裁剪 0.5。第 100 轮之后按最近的评估和 PPO 诊断逐项调整并记录，最多训练 500 轮。

每 25 轮保存里程碑检查点，并对 Random、BFS、Level 1 搜索各评估 200 局。评估开局与训练开局及本地示范开局独立。每对手胜率分别须达到 95%、80%、70%，非法率须为 0，截断率须低于 5%。连续 3 次达标才保存 `qualified.pt`。`best.pt` 记录相对晋级门槛表现最佳的检查点，`REPORT.md` 报告每次评估、Elo、Loss、KL、Entropy 和实际吞吐。Elo 使用冻结的本机 Arena 锚点，BFS 固定为 1500。训练达到晋级条件或用完 500 轮预算后在 Level 1 结束。

本机正式实验目录为 `training/data/training-runs/phase1-level1-20261125/`。已启动的模型由同一个训练看板显示。发生中断时，在 `training/` 目录用原参数从 `latest.pt` 继续，例如：

```bash
.venv/bin/python -m quoridor_lab.train_level1 \
  --root data/training-runs/phase1-level1-20261125 \
  --pilot data/training-runs/phase1-search-20261124 \
  --architecture mlp --device cpu --threads 2 --lanes 64 --resume
```

两路继续训练时已改用 `--until-first-pass`。该模式保存在检查点中，之后恢复仍沿用。每 500 次 PPO 更新为一个单元，每 25 次照常评估。任一模型在一次正式评估中满足全部门槛后，即保存该轮 `qualified.pt` 并结束该模型的 Level 1，另一模型按自己的成绩继续。

#### BFS 势函数奖励（PBRS）

Level 1 的训练入口支持 `--pbrs-scale`。以学习方在当前墙布局下到目标边的 BFS 距离 `d(s)` 为参考，取势函数 `Φ(s) = −scale × d(s)`。一次学习方决策包含该步及对手回应，PPO 使用 `r′ = r + γΦ(s′) − Φ(s)`，其中 `γ` 与 GAE 使用的折扣率相同。自然终局和 256 手有限时域截断的下一状态势为 0。完整对局的附加折扣回报等于负的初始势，重复走动无法单靠塑形奖励增加整局回报。

PBRS 参与计算价值目标和优势，PPO 更新网络参数。正式评估仍由模型选招，按实际胜负和截断计分。检查点和报告记录启用轮次与系数。旧检查点默认使用 `0`，已设置系数的检查点在续跑时会继承该值，显式传入 `--pbrs-scale 0` 可恢复基础奖励。

早期的单种子对照从同一检查点各更新 25 次，两组均使用约 35% 随机墙开局。CNN32 加入 PBRS `0.02` 后对 Random 的胜率由 3% 升至 15%，截断率由 74% 降至 63%。MLP 相应由 16% 降至 8.5%，截断率由 63.5% 升至 70.5%。两路对照仍未达到 Random 的晋级门槛。

从本机 CNN32 的 MPS 检查点续跑并启用 PBRS 的命令如下。

```bash
.venv/bin/python -m quoridor_lab.train_level1 \
  --root data/training-runs/phase1-level1-20261125 \
  --pilot data/training-runs/phase1-search-20261124 \
  --architecture cnn32 --device mps --threads 2 --lanes 64 \
  --resume --pbrs-scale 0.02
```

#### Random 专项训练与对照

针对随机布墙后反复折返的问题，两种模型各做一次对手池对照。MLP 的两组均从第 7,825 次更新的最佳检查点出发，起点对 Random 胜率 37%、截断率 57.5%。CNN32 的两组均从第 5,100 次更新的最佳检查点出发，起点胜率 18%、截断率 59%。

| 组别 | 低深度搜索 | BFS | 随机化浅层搜索 | Random |
|---|---:|---:|---:|---:|
| 对照组 | 70% | 20% | 10% | 0% |
| 专项组 | 56% | 16% | 8% | 20% |

同架构两组继承相同的网络权重、Adam 状态、PBRS `0.02` 和 PPO 参数。两组从新对局开始，使用相同训练开局流、训练种子和先后手配对，配比按新开局数计算。首轮每组增加 500 次 PPO 更新，每次采集 2,048 个模型动作，训练期间冻结自动调参。MLP 使用 CPU，CNN32 使用 MPS。

每 25 次更新按冻结的正式 Arena 评估，Random、BFS 和 Level 1 各 200 局，由网络自行选招。按同架构、同更新数比较 Random 的胜率和截断率，并检查 BFS 和 Level 1 的胜率、截断和非法动作。首个正式达标检查点单独保存，四组均跑完 500 次以便对照。流程在 Level 1 结束，每组生成自己的检查点和实验报告。这一轮每种架构只有一个种子。

本机两组的运行目录为 `phase1-level1-random-control-20261125` 和 `phase1-level1-random-special-20261125`。新建时复制原运行的 `arena.json` 与 `curriculum.json`，用 `--comparison-source` 指定已保存的最佳检查点，配合 `--comparison-arm control` 或 `--comparison-arm random`。续训用同一运行目录、架构和设备，传入 `--resume` 自动加载已保存的组别。

首轮对照完成后，两个专项组用 `--resume --extend-to 1000` 从各自第 500 次更新的检查点继续，保留已训练的权重、优化器、对局和评估记录。对照组保留在 500 次更新，作为首轮对照基线。

MLP 专项组从第 1,000 次更新后切换为按对局续训，首次使用 `--resume --until-first-pass-games 500`，后续用 `--resume` 可恢复计数。自切换起累计结算每 500 盘触发正式评估，胜、负和到步数上限的训练局均计一盘，评估局独立统计。每次 PPO 更新仍收集 2,048 个模型动作。达到对局数门槛后在下一次完整更新结束时评估，超出的训练局计入下一单元。原正式评估门槛沿用，首次达标时保存 `qualified.pt` 并停止在 Level 1。

### Phase 1 逐级课程与最终 Arena

本机课程从 Level 1 专项组续接，同一关卡的两种架构均完成验收后才启动下一关。后续各关沿用按 500 盘结算的单位、Masked PPO 和已保存的优化器，均使用本机在线对局。中深度和高深度直接沿用项目本地示范的固定搜索配置，分别为深度 2、3，每个搜索节点最多保留 8 个候选墙。

| 关卡 | 训练池按新开局数计算 | 默认验收对手 |
|---|---|---|
| Level 1 | 低深度 56%，BFS 16%，随机化浅层 8%，Random 20% | 既定 Random、BFS、低深度门槛 |
| Level 2 | 中深度 80%，Random 20% | 中深度搜索 |
| Level 3 | 高深度 80%，Random 20% | 高深度搜索 |
| Level 4 | 低深度 30%，中深度 30%，高深度 20%，Random 20% | 低、中、高深度分别通过 |
| Level 5 | 历史模型 50%，低、中、高深度各 10%，Random 20% | 历史模型池与高深度分别通过 |

Level 2–5 采用项目指南的试验门槛，连续三次在不同冻结开局组上对相应验收对手达到胜率 70%、截断率低于 5% 和非法动作数为 0。每个对手每次 200 局，先后手各半。同时对 Random、BFS 和低深度搜索计算与 Level 1 同口径的阶段 Elo。Level 5 的历史模型池冻结本机两种架构在前四关的最佳检查点。先后手配对使用同一历史对手。

如有批准的门槛调整，验收证据同时保留原门槛、调整后门槛、理由、实测指标及其检查点。Level 1 的 MLP 调整采用独立验收文件和模型副本，原正式评估记录继续保留。课程监控每 10 秒检查当前关卡和检查点结果，在训练面板显示两种架构的关卡进度。

五关都完成后，最终 Arena 使用独立保留开局，对每关的两种最佳模型和五个基准对手运行每对 200 局的循环赛。BFS 固定为 Elo 1500，按自然胜负拟合，截断和非法动作单列。课程目录保存最终 Arena 锦标表、棋谱和 `PHASE1_REVIEW.md`，记录各关最佳模型、调整记录和成长轨迹。

## 历史棋谱训练操作

下文记录现有棋谱监督训练入口、数据版本、看板、恢复方法和策略梯度示例，供复现历史基线及需要继续既有运行时参考。新的三阶段实验以本页上方配置为准。

历史棋谱基线采用行为克隆预训练和独立对战评估。方法参考 P8 AlphaGo（2016）。[实施指南](../references/EXPERIMENT_METHODS.md) · [P8 研读笔记](../references/summaries/08_ALPHAGO_2016.md)

GitHub 分发的历史棋谱父版 `round2-cpp208k-v1` 共 210,859 盘、8,199,006 手。它保留原 2,500 盘，并加入逐盘规则重放后的 208,359 盘 QuoridorCPP 棋谱。训练、验证、测试分区分别有 168,730、20,848 和 21,281 盘。发布及安装方式见[合并数据说明](COMBINED_TRAINING_DATA.md)。

2026-11-24 本机历史棋谱入口选择的语料为 `round3-shortest-quality-v1`：从父版本 210,859 盘逐盘重放，筛除任一方偏离最短路径至少 3 次、且占该方棋子移动至少 20% 的整盘，保留 137,135 盘、4,783,617 步。放墙不计为偏离，合法跳跃及并列最短路线计入路径计算。Master 对 Master 与 Master 对 Expert 两个已知批次继续排除。PGN 的玩家身份和档位未知。[筛选规则与统计](SHORTEST_PATH_DATA_FILTER.md) · [训练数据选择清单](../training/data/datasets/training-selection.json)

新子集分为 109,747 盘训练、13,622 盘验证和 13,766 盘测试。保留棋谱继承父版本分区，完整走法及其左右镜像没有跨分区；跨分区重复局面仍待专门统计。父版本及原始测试集仍完整保留；GitHub 安装包仍分发父版本，见[合并数据说明](COMBINED_TRAINING_DATA.md)。训练入口默认读取本机 `active-dataset.json`，大语料分批生成样本。本次筛选没有启动训练，也不切换现有运行的数据。原基线的网络、超参数、模型恢复和评估预算见 [第一轮训练方案](ROUND1_TRAINING_PLAN.md)。

程序化动作审计入口为 `python -m quoridor_lab.action_audit`，可多进程、断点继续，自动排除漏赢和可证明的残局胜转败目标，并保留原始棋谱历史。内存与流式训练读取均支持逐步排除掩码。审计只生成候选版本，不自动切换默认数据；使用新版本需要在新训练中显式指定相应 `--manifest`。规则、运行命令和适用范围见[程序化清洗说明](PROGRAMMATIC_DATA_CLEANING.md)。

专家行动用于监督学习，采集完的示范可在预训练中多轮使用。后续 PPO 微调根据当前策略新产生的经历更新。双方合计 256 次单方行动的截断上限沿用已确定设置。

## 实时训练看板与棋谱回放

当前入口 `python -m quoridor_lab.supervised` 默认读取已选中的冻结清单，支持 MLP/CNN32、合法动作掩码、AdamW、学习率调度、早停、完整检查点恢复和大语料流式读取。`examples/train_monitored.py` 为包装入口。下方各节的 `train_imitation.py` 为原有逐步数据示例，两种入口分别保留。新语料的本机启动命令见[合并数据说明](COMBINED_TRAINING_DATA.md)。

在 `training/` 目录启动本地 API。

```bash
.venv/bin/python -m quoridor_lab serve --training-dir data/training-runs
```

另一个终端在 `frontend/` 目录执行 `npm run dev -- --port 4173`，访问 <http://127.0.0.1:4173/training>。训练入口将进度自动写入同一目录。

```bash
# 仅验证联通。每个分区最多 64 个逐步样本，页面标记为试运行。
.venv/bin/python examples/train_monitored.py \
  --run-dir data/training-runs/cnn32-smoke \
  --architecture cnn32 --epochs 2 --sample-limit 64

# 复现历史棋谱基线，启动前完成该语料的数据审计。
.venv/bin/python examples/train_monitored.py \
  --run-dir data/training-runs/cnn32-seed0 \
  --architecture cnn32 --seed 0 --epochs 40 --batch-size 256
```

训练样本按批次抽样，看板跟随最近报告的样本及其落子前局面。关闭“跟随训练样本”即可手动选择训练或验证棋谱、拖动步数、播放原谱，并查看下一手 Top-3 概率。预测读取最近一次完成保存的 epoch 检查点，界面注明它的轮次；同一检查点交替预测双方共最多 8 手，用“播放模型预测”查看。它表示策略网络的贪心续走，不能解释为搜索主变化或胜率。

“在完整回放中打开预测分支”将整盘原谱保留为主线，将预测附为变化分支，并停在当前展示的步数。预测响应核对检查点版本和局面，跨版本结果不会显示在当前棋盘。看板只提供训练和验证棋谱，保留测试分区不通过这些接口展示。

每次运行产生 `status.json`、`latest.pt` 和 `best.pt`。同一运行目录只允许一个训练写入者；恢复时使用相同架构、种子及样本选择，附加 `--resume`。`--warm-start path/to/best.pt` 在新目录继承权重并建立新的优化器。当前已实现验证 NLL、Top-1/Top-3 和棋子/墙预测准确率，方案中的完整分项指标、跨分区观察审计与固定对手实战评估仍待补齐。小样本联通结果不作为正式棋力成绩。

2026-11-24 起，`latest.pt` 在首批结束、之后默认每 100 批、验证开始前及异常退出时的安全批次边界保存，包含批次位置和完整训练状态。看板只在已有模型的失败/停止运行中显示“继续训练”，点击后才恢复。`best.pt` 仍依据完成验证后的最低损失选择。没有旧检查点的运行不能从日志批次数重建模型权重。恢复实现和版本兼容说明见[合并数据说明](COMBINED_TRAINING_DATA.md)。

## 1. 安装并检查

在仓库根目录执行：

```bash
cd training
python3.11 -m venv .venv
.venv/bin/python -m pip install '.[test,learning]'
.venv/bin/python -m unittest discover -s tests -v
```

不运行神经网络时，只需安装 `.[test]`。Python 版本至少 3.11。

## 2. 用已有样本跑通

```bash
.venv/bin/python examples/train_imitation.py \
  --data data/live-smoke/transitions.jsonl \
  --epochs 2 --output data/pilot.pt
```

输出模型 `data/pilot.pt` 和记录 `data/pilot.metrics.json`。仓库示例只有 26 条官网专家标签，这一步验证数据读取、网络更新和模型保存，不验证棋力。

## 3. 从现有采集任务接收数据

最新 Dashboard 支持指定红蓝双方难度，并保存逐步示范和完整棋谱。启动、下载、回放及采集配置以最新专门文档为准。[采集 Dashboard](COLLECTION_DASHBOARD.md) · [提速与质量记录](COLLECTION_SPEED_TUNING.md)

通过已完成批次导出或一致性快照取得 `episodes.jsonl`、`transitions.jsonl`、运行配置和相关错误日志。每台电脑使用独立来源标识，保留原批次、原棋局 ID、时间、代码版本、缓存和文件校验值。合并时登记全局标识与原始文件对应关系。

先接收一小批检查数据格式与标签，数据采集可以继续进行。自然完局、步数截断、时间截断、待恢复和错误分别统计。采集配置和采样速度的实测仅按原记录解释，正式模型训练另记数据版本和预算。

## 4. 数据审计、教师选择与固定划分

一条监督示范包含当前局面、合法行动集合和该行动方实际选择的行动。联合逐步与整盘文件，按棋局 ID、步序和公共规则重放，检查观察、行动、掩码和结果。

现有脚本筛选 `is_teacher=true` 且 `source` 以 `barricade:` 开头的记录。这个通用条件也能匹配 Master 行动，因此构建正式输入时须按训练数据选择清单选取来源，核对逐步 `metadata.difficulty`、`player` 和整局 `config.remote_sides`。公开 PGN 的原始来源标签须随格式转换保留，教师导入适配仍待实现。

首版比较 Expert 对 Expert 与公开 PGN 的独立训练结果，再比较组合效果。训练输入使用按完整走法去重的棋谱，记录来源及双方胜负分布。训练选择清单记录当前决策，导入代码需显式执行该清单的来源筛选。

采集说明记录了异常 `e2` 应手，其中恰好合法的回复可能进入数据。将拒绝、重试和暂缓日志与批次一起保存，抽查采样窗口和代表棋谱，登记质量限制。

正式数据需保存训练、开发验证和最终测试划分。按完整棋局及重复棋谱分组，报告跨集合重复局面与未见局面子集表现。未完局的已验证动作可用于行为克隆，胜负标签仅关联具有自然结果的记录。

现有脚本会自行按整盘约 80% 训练、20% 验证，保存实际棋局 ID。正式数据适配应使实际划分与冻结清单一致，并将保留测试留在训练输入之外。数据筛选、固定三部分划分和独立测试按后续开发结果登记。[详细数据流程](../references/EXPERIMENT_METHODS.md)

## 5. 训练行为克隆基线

以下命令用于已经导出并完成教师筛选的 `data/expert-learning/transitions.jsonl`。数据导入适配与冻结划分按上一节检查，命令参数对应现有示例。

```bash
.venv/bin/python examples/train_imitation.py \
  --data data/expert-learning/transitions.jsonl \
  --epochs 20 --batch-size 64 --seed 0 \
  --output data/expert-policy-v1.pt
```

现有网络为 `Flatten → Linear(648,256) → ReLU → Linear(256,209)`，用交叉熵和 Adam。非法动作 logits 被屏蔽。它是容易检查的全连接基线；后续可以研究 CNN / 残差网络，但先固定数据划分与评估方法。

模型文件保存权重、观察维度、动作数和 seed；指标文件保存划分、每轮损失和验证动作准确率。当前脚本保存最后一轮，未实现自动最佳模型选择、早停或训练恢复。

## 6. 加载并离线决策

在 `training/` 目录执行：

```bash
.venv/bin/python - <<'PY'
import torch
from examples.train_imitation import network
from quoridor_lab.rules import State, Action

model = network()
checkpoint = torch.load('data/expert-policy-v1.pt', map_location='cpu', weights_only=True)
model.load_state_dict(checkpoint['state_dict'])
model.eval()
obs = State.from_moves(['e2', 'e8']).observation()
with torch.no_grad():
    scores = model(torch.from_numpy(obs['board']).unsqueeze(0))[0]
    legal = torch.from_numpy(obs['action_mask']).bool()
    action = Action.from_id(int(scores.masked_fill(~legal, float('-inf')).argmax()))
print(action.notation)
PY
```

这一段不访问官网。它可作为网页人机接口或评估脚本中的模型决策函数。

## 7. 固定行为克隆模型并评价

先观察训练损失和独立验证动作准确率，再检查完整对局。动作一致率不等于胜率：同一局面可能有多个合理走法，少量关键错误也可能决定整盘胜负。

建议保留固定对手和规则，交换先后手，分别报告：

- 自然胜 / 负局数与完成局胜率。
- 截断局数，不能混入自然和棋。
- 平均对局长度、模型决策时间、放墙次数。
- 反复走动、自堵、过早耗墙等失败类型。
- 模型版本、数据版本、随机种子和是否使用缓存。

**当前没有封装好的模型评估 CLI。** `collect --policy shortest/random` 不能冒充模型评估。需要将第 6 步的模型决策接到 `QuoridorEnv.step()`，保存完整对局与结果；后续开发优先级见 [验收清单](VALIDATION.md)。

## 8. 根据模型错误补充示范

原方案使用已采集的双远端棋谱建立基线，并考虑从失败棋谱提取代表局面，向专家请求相应标签来建立新的数据版本。按 DAgger 思路开展模型驱动补标时，记录采样策略与专家来源，保留原始测试集合。

完整模型驱动补标循环和数据版本管理按实际开发状态登记。

## 9. 继承预训练策略做强化学习微调

先保存行为克隆模型和固定评估结果。以下命令使用同结构网络，并通过现有 `--warm-start` 加载监督预训练权重。

```bash
.venv/bin/python examples/train_policy_gradient.py \
  --episodes 20 --max-plies 256 \
  --warm-start data/expert-policy-v1.pt --output data/reinforce.pt
```

这条命令用本地最短路对手，不调用官网。需要用官网专家作为环境对手时明确加入 `--remote`。

示例为带合法动作掩码的 REINFORCE，终局奖励 +1 / -1，截断为 0。它提供接口示范，没有实现 PPO、自我对弈对手池或经调参的高强度模型。普通 PPO 不会自动应用观察中的 action_mask，后续必须接入支持屏蔽的实现或自行处理 logits。

## 10. 监控、检查点和后续实验

模仿示例每轮输出训练与验证指标，REINFORCE 每盘输出奖励、胜方、截断和长度。两者在运行结束时保存模型及指标文件。采集 Dashboard 已支持采集进度与回放，训练侧持续日志、TensorBoard、定期模型评估及完整中断恢复属于后续接入工作。

行为克隆与强化学习分别保存配置、数据版本、起始权重、模型和日志。评估使用一致对手与先后手，冻结的行为克隆模型持续作为微调对照。奖励组合从共同预训练快照进行比较，五档示范顺序另设课程实验，均按约定预算执行。

## 实验报告应区分

1. **采集链路验证**：官网能返回合法应手，整盘能完成，记录可重放。
2. **训练链路验证**：参数会更新，模型能保存、加载并输出合法动作。
3. **策略学习效果**：独立局面预测与完整对战表现有所改善。
4. **专家水平**：需要充分对局、稳定评估和统计支持，不能由前两项推出。
