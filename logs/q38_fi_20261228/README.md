# D–T 分离的吞吐上界、驻留约束与 GH200 复测

**2026-12-28 · Qwen3.8-27B + DFlash2 · TP1 · decode only**

16K 下，单卡 serial SD 的峰值 batch 是 4，移出 drafter 后 verify 可以跑 7。用各自的峰值推算，7T1D 相对 8 个 serial SD 实例的吞吐上界是 **1.57×**。同一请求必须先 draft 再 verify，每个 T 只能驻留 7 条请求时，模型推得上界收紧至 **1.37×**，就绪即发的离散事件模拟为 **1.34×**。只有单卡曲线来自真机。所有集群结果都假设零传输开销且接受长度不变。

最值得在 GH200 上复测的是 **T 达到高吞吐所需的 batch 和 T 能驻留的请求数之间有多少余量**。当两者接近时，D 即便有富余算力，T 也可能没有足够的就绪请求。容量、调度和预测的收益需要分开测。

## 1. 在新机器上先跑分析

在仓库根目录执行。CPU 分析只需要 Python 3.11+ 和 NumPy，无需模型、CUDA 或 submodule。绘图另需 Matplotlib。建议单独建环境，保留现有训练和 SGLang 环境。

```bash
python3 -m venv .venv-report
source .venv-report/bin/activate
python -m pip install numpy matplotlib
export OPENBLAS_NUM_THREADS=1
python scripts/analysis/test_sync_pool_sim.py
python scripts/analysis/test_td_capacity.py
f=logs/q38_fi_20261228/plotted.csv
python scripts/analysis/td_capacity.py "$f" --gpus 8 72 --simulate
```

默认每个 context、卡数各输出一行，按**理想上界**选择配比。加 `--all-splits` 枚举所有整数配比，和 `--simulate` 一起用可找出当前策略下的最佳配比。结果写到标准输出。用自己的数据时，建议先按一个模型、一种精度、一个 W、一个后端组合生成一份 [plotted.csv](plotted.csv) 格式的文件。

```bash
# 将 GH200 实测点放到新目录，避免覆盖 5090 的记录
mkdir -p logs/gh200
python scripts/analysis/td_capacity.py logs/gh200/plotted.csv --gpus 8 72 \
  --all-splits --simulate > logs/gh200/splits.csv
```

最小输入示例如下。这里抽取了 16K 的部分测量点，仅示范字段。正式模拟请使用完整曲线。

```csv
context,mode,bs,mean_ms,effective_tok_s,steady_tau
16384,D,1,3.1459580063819885,,
16384,D,384,64.91923141479492,,
16384,SD,4,21.839104175567627,957.7621178283983,5.229166666666667
16384,T,1,14.182399988174438,,
16384,T,7,21.256420135498047,,
```

- `context` 是 prompt token 数。T、D 的 `mean_ms` 是整批一次 graph 的时间，单位 ms。SD 用实测 `effective_tok_s` 和同窗口 `steady_tau`。AR 可保留作参考。每个 (context, mode, bs) 仅留一行。可选 `model,w` 用于混跑检查。
- 模拟要求 T 和 D 都有 BS 1，区间内线性插值 **ms**，不外推。默认每 worker 的驻留数取其最大实测 BS。若已独立测得更大的驻留数，按 context 分文件传 `--t-slots`、`--d-slots`。它们不会扩大 graph 的最大 BS。只测到峰值就停止 sweep 会低估可驻留数。
- `ideal_gain`、`sim_gain` 分母均为同卡数的最佳 serial SD。后缀 `_fraction` 的分母是该配比的独立峰值上界。`bound_fraction` 取驻留时间约束和相邻批约束中更紧的一个。`sim_fraction` 是给定策略的估计，有限窗口有波动。

## 2. 单卡测了什么

[模型和软件快照](manifest.json) · [各次启动、命令与哈希](sources.json) · [graph 捕获](capture.csv) · [实际准入](admission.csv) · [全量曲线](curves.csv) · [峰值](summary.csv)

x5 的 RTX 5090，每次单卡，SGLang `bc47ea1aa125e400342095b3cf0e6f550b9614f2`，FlashInfer 0.7.8，PyTorch 2.14.1，JetSpec pin `673267e4faba71a63099c258f0802c2f3aa44f8e`。Target 使用 FlashInfer + Triton GDN，draft 使用 FA4。28 次完成的启动，314 个有效点，合并重复配置后 269 个点。优先取较长输出和较小 request cap，避免挑最快一次。

| Mode | Input and timing | Primary metric |
| --- | --- | --- |
| AR | Native greedy decode, one token per step | committed tok/s |
| SD | Native colocated DFlash2, W=8, both graphs replayed | committed tok/s, tokens/round |
| T | Isolated verify, synthetic disjoint KV, lossless GDN tuple | request-blocks/s |
| D | Isolated draft, synthetic disjoint KV ring, shared I/O retained, selector enabled | request-blocks/s |

AR、SD 用 GSM8K worked examples 填充到指定长度，greedy、ignore EOS、关闭 prefix cache，生成 96 tokens，部分边界点延长到 192。排除 prefill 和 batch 变化区间，用相邻 step 结束事件计时，按实际提交量计算有效吞吐。仅保留稳定的满 batch，核对实际 replay 和 graph shape。AR 在 1K、BS 36 使用了 BS 40 的 graph。T、D 每个 shape 预热 5 次、计时 16 次。独立图不含 scheduler、跨卡消息、特征传输和额外 draft KV append。故相对 native SD 的推算偏乐观，可用 [crosscheck.csv](crosscheck.csv) 对照图内外耗时。

**正确性限制**　[配对检查](native_pairs.csv) 中 81 条序列有 13 条的前 96 个输出完全相同。量化和不同 shape 的影响还未分离。另有历史 BF16 AR/tree 分歧记录。这里比较性能，不能据此声称 token 等价或精度无损。

![Target and draft data flow](architecture.png)

- Target 有 64 层，16 组 3 层 Gated DeltaNet 加 1 层 gated GQA。FFN 为 NVFP4，attention 部分投影为 FP8，KV 为 BF16。每 token 的 full-attention KV 为 64 KiB，每请求另有 144 MiB recurrent state 和卷积状态。W8 的 lossless tuple 每 slot 约 18.07 MiB，避免保存 8 份完整状态。
- DFlash2 约 1.924B 参数，BF16，5 层 non-causal SWA，window 2048，每请求 ring 2057 行，约 40.18 MiB。取已提交位置 H6/20/34/48/62，拼接后压到 5120 维，再投影并写 draft KV。一个 anchor 加 7 个候选构成 W8。若直接跨卡传这五层原始 BF16 特征，每提交一个 token 需 50 KiB，16K 的理想 7T1D 约需 0.62 GB/s 单向 payload。另计消息延迟、同步、返回 token 和排队。
- 16K 的 [显存分解](memory.csv) 中，SD 的 target 约 19.69 GiB、draft 增量约 3.81 GiB，pool 约 5.25 GiB。独立 T 的 pool 可达 9.06 GiB。两者 graph 活跃分配增量约 0.33 和 0.37 GiB。分别记录 live allocation、reserved 和设备用量，勿将 workspace 或 allocator 保留空间重复计入 graph。

![Memory and admission](capacity.png)

| Context | AR peak BS · tok/s | SD peak BS · tok/s | T peak BS · block/s | D peak BS · block/s | First D BS ≥95% peak | τ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 41 · 1680 | 16 · 3580 | 32 · 1118 | 128 · 6517 | 64 | 6.17 |
| 4K | 22 · 1073 | 10 · 2229 | 21 · 790 | 384 · 5917 | 80 | 5.76 |
| 8K | 13 · 644 | 7 · 1540 | 13 · 573 | 384 · 5915 | 96 | 5.47 |
| 16K | 7 · 354 | 4 · 958 | 7 · 329 | 384 · 5915 | 96 | 5.23 |
| 32K | 4 · 204 | 2 · 500 | 4 · 201 | 128 · 5984 | 64 | 5.42 |

**读曲线时分清三种 BS**　最大可准入、峰值吞吐和首次达到 95% 峰值。D 在 BS 416 通过，448 捕获 OOM。16K 下从 BS 96 起已有峰值的 95%。1K 的 T 最大测到 38，但峰值在 32。逐项查 [端点](endpoints.csv) 和 [失败记录](failed_launches.json)，request cap、未采到稳定样本和真实 OOM 需要分开记录。

![Forward latency](latency.png)
![Service throughput](throughput.png)

AR 的主要线性层通常处理 M≈BS 行，verify 和并行 draft 常处理 M≈W×BS 行。同一 BS 下后两者更早进入 GEMM 吞吐平台。tile 切分、kernel 切换、wave 尾部和 padding 都可能造成局部跳变，跨模型的拐点不必严格相差 W 倍。仅凭 latency 随 BS 近线性增长不能判定已用满 FLOPS。应在拐点两侧固定 graph、检查实际 M/N/K、kernel、GEMM 与 attention 时间，再用硬件计数器区分算力和带宽瓶颈。长 context 会提高 T 的 KV 压力，D 的局部窗口使其曲线相对稳定。[D 小 batch 细节](draft_detail.png)

## 3. 从一次测量推到集群上界

一个 block 指一条请求的一轮工作。每轮用一次 D、一次 T，平均提交 τ 个 token，含 bonus。固定 context，记 V(b)、F(c) 为 T 和 D 单批 ms，S 为最佳单卡 native serial SD tok/s，τ 取 **同一个 SD 点**。

```text
C_T = max_b 1000 b / V(b)                 C_D = max_c 1000 c / F(c)
G = T + D                                 R = C_D / C_T
X_peak = min(T C_T, D C_D)                tokens/s = τ X_peak
gain = τ X_peak / (G S)                   break_even_tau = G S / X_peak
D* = G / (1 + R)                          T* = G - D*
```

左侧 T 容量随 D 数量线性递减，右侧 D 容量线性递增，连续最优在交点。整数只需检查相邻的 floor 和 ceil，限制两边至少一张卡。连续最优增益为 τ C_T C_D / ((C_T + C_D) S)。要让所有 T 以峰值运行，必要条件是 D C_D ≥ T C_T。R > 1 只表示一张 D 比一张 T 快。若每轮生成多条分支、重试或增加 append，要按新的实际工作量重测容量。

**16K 算例**　V(7) = 21.256 ms，C_T = 329.31。F(384) = 64.919 ms，C_D = 5915.04。R ≈ 17.96。7T1D 的瓶颈是 7 × 329.31 = 2305.19 block/s。乘 5.229 得 12054 tok/s，除以 8 × 957.76 = 7662 tok/s，得到 1.57×。72 卡若只配一张 D，仅有 0.45×。改为 68T4D 为 1.70×，67T5D 为 1.67×。

| Context | 8 GPUs · ideal | 72 GPUs · ideal |
| --- | ---: | ---: |
| 1K | 6T2D · 1.45× | 61T11D · 1.63× |
| 4K | 7T1D · 1.79× | 63T9D · 1.79× |
| 8K | 7T1D · 1.78× | 65T7D · 1.84× |
| 16K | 7T1D · 1.57× | 68T4D · 1.70× |
| 32K | 7T1D · 1.91× | 69T3D · 2.09× |

![Capacity heatmap](cluster_capacity/heatmap.png)

[2–128 卡的整数最优解](cluster_capacity/optimum.csv) · [配比明细](cluster_capacity/ideal.csv) · [配比随卡数变化](cluster_capacity/optimal_splits.png)

## 4. 为什么给足请求也达不到峰值

无提前 draft，同一请求在 T 和 D 间串行往返。每个 T、D 分别能驻留 K_T、K_D 个请求时，池中活跃请求数 N ≤ min(T K_T, D K_D)。等待进入的请求不能立即提供带有就绪 KV 的新 block。16K 的 7T1D 只有 49 个驻留请求，D 的 batch 不可能达到 384。只要更小的 D batch 可以供得上，这一点本身未必构成瓶颈。

按完成的请求轮次加权，下面三个必要条件分别限制 T 工作量、D 工作量和请求占用时间。X 的单位是 block/s。

```text
X E[V(b)/b] ≤ 1000 T
X E[F(c)/c] ≤ 1000 D
X E[V(b)+F(c)] ≤ 1000 N
```

[模拟器](../../scripts/analysis/sync_pool_sim.py) 的 upper 用非负权重网格组合上述约束，给出乐观上界。再考虑同一 T 的相邻两批，若 a+b > K_T，必有至少一条请求重复，两个 batch 间至少需要一次最快的 draft。相邻批循环求和，时间间隔会被算两遍，故单 T 还受下式限制。

```text
C_pair = max_{a,b} 1000(a+b) / (V(a)+V(b)+2 min_c F(c) × 1[a+b>K_T])
X ≤ T C_pair
```

16K、K_T=7，最快 D 为 3.093 ms。最优相邻批为 7 和 7，T 利用峰值的比例至多 21.256/(21.256+3.093) = 87.3%。即使外部请求无限，这个固定驻留模型也无法用调度填满最后 12.7%。换入已准备好的请求、增加 KV 空间或提前 draft 会改变约束。

| 16K | Ideal gain | Tighter bound / ideal | Sim / ideal | Sim gain | Mean T / D batch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7T1D | 1.57× | 87.3% | 85.4% | 1.34× | 7 / 8.17 |
| 68T4D | 1.70× | 86.1% | 76.3% | 1.30× | 7 / 23.51 |
| 64T8D | 1.60× | — | 84.5% | 1.35× | 7 / 8.78 |

[模拟参数](cluster_capacity/manifest.json) · [全部 390 个配比](cluster_capacity/finite.csv) · [分 seed 结果](cluster_capacity/seeds.csv) · [相邻批上界](cluster_capacity/pair_bound.csv)

每请求固定 T、D owner，按 T 分组随机起始相位，立即合批，固定服务时间，1 秒预热、5 秒计数、3 个 seed。仅按完成的 verify 轮次乘 τ。无 prefill、请求更替成本、抖动、通信或预测。finite.csv 中的 bound 只含驻留时间约束，表中再取相邻批上界的较小值。配比的模拟排名可以翻转。

![Gap between model and simulation](cluster_capacity/gap_16k.png)

**调度和驻留分别影响什么**

- 同步 7T1D 全批的周期为 V(7)+F(49) ≈ 30.31 ms。DBO 将同一份 7 slots 切为 3+4 后约 33.56 ms，因小批效率下降而吃亏。错开 7 个 T、每次 D 做 7 条时周期为 max(V(7)+F(7), 7F(7)) ≈ 24.50 ms，约 1.37×。这些是按曲线构造的时间线，包含插值。[策略表](pool_model/rates.csv) · [时间线](pool_model/timeline.png)
- 保持 16K 的 V(b) 和最大 graph BS 7 不变，假设额外提供 KV。7T1D 的 K_T 从 7→8→14，就绪即发模拟从理想的 85.4%→68.5%→99.9%。8 个槽时平均 T batch 掉到 4，适当等待可避免碎批。把最老请求的等待上限改成 32 ms 这一对照点可恢复到 85.9%，实际还需检查尾延迟。68T4D 在 14 个槽时达到 99.2%。这些额外 slots 是反事实实验。[slot sweep](cluster_capacity/slot_sweep.csv) · [等待时间](cluster_capacity/T_wait.csv)

![Sensitivity to residency](cluster_capacity/slot_sweep.png)

## 5. GH200 上按什么顺序测

1. **先定硬件与软件路径。** [GH200 的 Grace CPU 与 Hopper GPU](https://docs.nvidia.com/dccpu/grace-perf-tuning-guide/) 需要适配 Arm 的软件环境。[5090 用的 NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) 面向 Blackwell。建议先验证 Qwen3.8-27B BF16 与 [DFlash2 BF16](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) 的兼容性和显存。记录硬件、权重 revision、实际 dtype、SGLang commit、CUDA、torch、attention 和 GDN backend，先做 BS1 逐 token 对照。更换精度后单独成表。
2. **先测 16K 四条曲线，再补 1/4/8/32K。** 每个角色单独启动。先倍增 batch 找区间，再在拐点、95% 峰值、graph bucket、OOM 边界附近加密。检查实际 active BS、graph replay、padding 与 fallback。量出权重、KV、GDN、graph、workspace 和剩余显存，区分最大 graph BS 和最大 resident slots。保留失败原因。若峰值仍在最右侧，标为目前测得的峰值。
3. **检查 T 有没有多余 KV 容纳下一批。** 同时报 K_T、B_T,95 和 K_T / B_T,95。若能驻留两组高效率 batch，先模拟无需预测的错峰、DBO 和短等待。若接近一组，先算相邻批上界，再判断提前 draft 值得多大预测开销。两组 batch 只是候选条件，还要检查 D 容量、排队与等待。
4. **从容量过渡到真机。** 先用 CLI 搜配比，再在相同 BS 下对齐 standalone 与 colocated graph 时间。补测 feature pack、通信、draft KV append、控制路径和服务时间分布。以相同总 GPU 和相同提交 token 口径对比 native SD，并报告 TPOT 和尾延迟。容量上界是筛选依据，多卡加速需要端到端验证。

**代码边界**　[5090 启动器](../../scripts/experiments/q38_flashinfer.py)、[batch 扫描](../../scripts/experiments/hybrid_refresh.py)、[T/D 独立图](../../scripts/experiments/hybrid_roles.py) 和 [准入检查](../../scripts/experiments/bscale_guard.py) 保留原实验的 x5/x6、RTX 5090、离线模型、SGLang sidecar 和 FA4 依赖。GH200 采集端尚未验证，不能直接调用原启动器或绕过准入检查。移植时在仓库的 `.venv-sglang` 中按实际架构建立环境，显式指定获准的空闲设备，单独设置日志目录。参考 [模型配置](../../scripts/experiments/nt_matrix.py)、[语料生成](../../scripts/experiments/nt_night.py) 与 [prompt 构造](../../scripts/experiments/dflash2_long.py)。外部权重、离线语料、CUDA 扩展和 `profiles/` 下的依赖未随仓库分发。SGLang submodule 的默认 revision 与此轮 sidecar 不同。

## 6. 归档复算

以下命令在独立工作副本运行，会重写相应的派生文件。首段从事件、token、graph 记录恢复表格，无需 GPU。完整的 `q38_flashinfer_curves.py` 入口另会检查本机模型和历史文件，离线复算用下面的函数即可。三版历史 worker 原件保留在 [archive](../../scripts/experiments/archive/q38_fi_20261228)。

```bash
export OPENBLAS_NUM_THREADS=1
PYTHONPATH=scripts/analysis python - <<'PY'
import q38_flashinfer_curves as q
raw, memory = q.audit.audit(q.D, "flashinfer", q.LAUNCH)
rows = q.select(raw)
lengths = sorted({r["context"] for r in rows})
q.audit.save(q.D / "plotted.csv", rows)
q.summarize(rows, lengths)
q.draw(rows, lengths)
q.memory_chart(rows, memory, lengths)
q.architecture()
PY
python scripts/analysis/q38_pool_bounds.py
python scripts/analysis/q38_cluster_capacity.py
python scripts/analysis/plot_q38_cluster.py
python scripts/analysis/q38_residency.py
```
