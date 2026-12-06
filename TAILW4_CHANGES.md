# Tail-W4：这个 verl fork 相对上游改了什么

- 分支：`tailw4-release`；上游基点：`2390a3f5`（`git diff 2390a3f5 HEAD` 看全部改动）。
- 整体结构和两个 fork 怎么配合，见入口仓库 [`docs/CHANGES.md`](https://github.com/huanchen-stack/tailw4-release/blob/main/docs/CHANGES.md)。这里只讲本 fork。
- 本 fork 是**训练端**：校准出初始策略、训练中在线更新策略、把配置翻译给 vLLM、在训练器里等新策略，外加跑 Qwen3.5 / Phi-4-mini Megatron LoRA 所需的模型支持和全部运行脚本。真正执行切换的是 vLLM fork。
- **全部默认关闭**：不设 `actor_rollout_ref.rollout.precision_scheduler.*` 时行为和上游 verl 一样。
- 规模：`verl/` 下约 5K 行；`examples/`、`scripts/`、`tools/` 约 3–4K 行；测试约 9K 行。
- `docs/precision_scheduler/` 下是更早的设计文档，部分已过时（例如 `pending_vllm_patches/` 里的补丁已经合进 vLLM fork），以本文件为准。

---

## 1. 新增模块

### A. 策略工具包：`verl/experimental/precision_scheduler/`（只依赖 numpy）

| 文件 | 做什么 | 为什么 |
|---|---|---|
| `traces.py` | 读三种文件：请求生命周期 trace（每个请求的开始 / 结束、长度）、vLLM 写的 switch 记录、训练 metrics | 校准和在线更新都靠这些数据 |
| `hazard.py` | 回答长度的离散 hazard 表（按 250 token 一格；只从切换点开始计数；长度上限算截断而不是结束） | 用来估计"走到第 f 个 token 时还剩多少请求" |
| `tpot_grid.py` | 读 vLLM 测出来的 `heatmap.json` 并插值；中位加速比低于 1.02 时拒绝 | 成本模型里 rollout 时间的来源 |
| `cost_model.py` | 从某个状态往后解码的预期成本 = rollout 时间（测速表 × 预期在跑请求数）+ 训练端时间（斜率 × token 数） | 回答变长不只拖慢 rollout，也拖慢 log-prob 和 update |
| `calibration.py` | 把 BF16 trace 和 W4 continuation trace 组装成初始校准（一份 BF16 分布 + 每个切点一组 W4 分布） | |
| `tail_w4_calibration.py` | 校准第二遍：把在各切点（BF16 长度的 66.7/75/80/90 分位）还没结束的请求，带着它自己的 BF16 前缀，换成 INT4 接着生成 | 测的是"中途切换"的真实效果，而不是"从头用 INT4" |
| `policy_builder.py` | 全局搜索：每个状态比较"一直 BF16"和"BF16 到 f 再切 INT4"，只在严格更便宜时才切；写出 vLLM 读的 `policy.json`（含 `policy_revision`） | |
| `online_ema.py` | `OnlineEmaWatcher`，训练时的旁路进程：读本次训练的 trace 和 switch 记录，加权更新分布估计，重算策略，原子覆盖 `policy.json`（revision = 已完成步数）；同时写 `online_ema_state.json` 和 `online_ema_history.jsonl`（每次更新一行） | 训练中回答长度分布会变，策略要跟着变 |
| `downstream_regression.py` | 拟合"rollout 之外的单步训练时间 ∝ token 数"的斜率 | 成本模型的训练端部分 |
| `cli.py` | 命令行：`build-policy`、`watch-ema`、`calib-tail-w4`、`fit-downstream`、`grid`、`build-fixed-frontier` | 运行脚本通过它调用以上模块 |
| `replay_regression/` | 用录好的 rollout 在单卡上给 Megatron 计时，另一种拟合斜率的方法 | **主流程不用**（主流程用 metrics 拟合） |

### B. 配置：`verl/workers/config/precision_scheduler.py` 和 YAML
- `PrecisionSchedulerConfig` 是 `actor_rollout_ref.rollout.precision_scheduler.*` 的唯一定义；`ENV_BY_KEY` 是配置项 → vLLM 环境变量的对照表；`to_vllm_env()` 做翻译。
- 打开时强制 sleep level 1（level 2 会丢掉 INT4 shadow）。
- 等待新策略的辅助函数：`read_policy_revision`、`wait_for_policy_revision`。
- YAML：`verl/trainer/config/rollout/rollout.yaml` 加了这一块；`ppo_trainer.yaml` 加了 trainer 键；`actor.yaml` 加了 `old_log_prob_calculate_entropy`；四个 `_generated_*.yaml` 重新生成。

### C. rollout 端
- `vllm_rollout/request_trace.py`：`RequestLifetimeTracer`，每个请求写一行开始（prompt 长度）和一行结束（生成长度、结束原因、可选 token id），文件 `traces/request_lifetimes_replica000_node000.jsonl`。watcher 和校准按这个文件名和字段读，**格式不要改**。
- `vllm_async_server.py`：创建 tracer；启动 vLLM server 时注入 `to_vllm_env(...)` 翻译出的环境变量；sleep 走强制的 level。
- `vllm_rollout/utils.py`：权重同步时把 INT4 shadow 临时藏起来（Marlin 重排不能做两次）；按 `VERL_ZMQ_NAMESPACE` 给权重同步的 ZMQ socket 起名（同机多个训练互不干扰）。
- `vllm_rollout.py`、`llm_server.py`、`single_turn_agent_loop.py`：传一个稳定的 `trace_request_id`，让 trace 和 switch 记录能对上。

### D. 训练器：`verl/trainer/ppo/v1/trainer_base.py`
- `_policy_revision_barrier()`：每轮 rollout 开始前（第一轮除外）等 `policy.json` 的 revision 前进，超时（`policy_barrier_timeout_s`）报错。**这是训练器和 watcher 的同步点。**
- `trainer.rollout_only`：只跑 rollout 不训练（校准第一遍用）。
- `save_initial_checkpoint` / `exit_after_initial_checkpoint`：存第 0 步的 adapter（所有组共享的初始 LoRA）。
- `stable_sample_uid`：样本 id 跨组一致，方便对比。
- `ray_master_port_range`：同机多个 Ray 集群用不同端口段。
- `old_log_prob_calculate_entropy`：old log-prob 那一步可以不算 entropy。
- `trainer_{sync,colocate_async,separate_async}.py`：权重同步的分项耗时并入 `timing_raw`。

### E. 模型和引擎支持（跑 Qwen3.5 / Phi-4-mini 的 Megatron LoRA 必需，和 Tail-W4 方法本身无关）
- `verl/utils/megatron_peft_utils.py`：Megatron LoRA 层名 ↔ HF / vLLM 层名（Qwen3.5 GatedDeltaNet 的 `in_proj` 拆成 `in_proj_{qkv,z,b,a}`；Phi3 的 fused `qkv_proj` / `gate_up_proj`）。
- `verl/models/mcore/phi3_bridge.py`：Phi3 的 Megatron-Bridge（fused 层、partial rotary、LongRoPE、LoRA 导出行序）。
- `verl/utils/tensordict_utils.py`：Qwen3.5 M-RoPE position_ids 的 jagged `index_select`。
- `verl/experimental/agent_loop/agent_loop.py`：只在有图像网格时才标多模态 token（否则 Qwen3.5 的 rope 会崩）。
- `checkpoint_engine/base.py`、`engine_workers.py`：权重同步分项计时；恢复 vLLM 权重前清显存，避免 OOM。
- `verl/utils/megatron_utils.py`、`engine/fsdp/transformer_impl.py`：其他模型 / FSDP 的小修，不在主流程上。

### F. 其他
- `verl/experimental/agent_loop/replay_agent_loop.py`：返回录好的回答而不是生成，用于不跑 rollout 只给训练计时。主流程不用。

---

## 2. 改动的上游文件（一句话）

- `checkpoint_engine/base.py`：权重同步分项耗时。
- `experimental/agent_loop/agent_loop.py`：多模态 token 标注修复。
- `experimental/agent_loop/single_turn_agent_loop.py`：传 `trace_request_id`。
- `models/mcore/bridge.py`：注册 `phi3_bridge`。
- `trainer/config/{ppo_trainer,actor/actor,rollout/rollout}.yaml` 和 `_generated_*`：新配置项。
- `trainer/constants_ppo.py`、`main_ppo.py`：把配置翻译出的环境变量放进 Ray runtime env。
- `trainer/ppo/ray_trainer.py`：`PS_DUMP_TOKEN_LOGPROBS` 导出 token logprob。**注意：这在旧版 trainer 里，我们跑的是 v1 trainer，所以实际不生效。**
- `trainer/ppo/v1/trainer_base.py`：同步点、rollout-only、初始 checkpoint、稳定 uid、端口段、entropy 开关。
- `trainer/ppo/v1/trainer_{sync,colocate_async,separate_async}.py`：分项耗时。
- `utils/{megatron_peft_utils,megatron_utils,net_utils,tensordict_utils}.py`：见 1E。
- `workers/config/{__init__,actor,rollout}.py`：新配置字段。
- `workers/engine/{fsdp,megatron}/transformer_impl.py`：entropy / logits 修复；PEFT 映射传 `model_type`。
- `workers/engine_workers.py`：同步计时、恢复前清显存。
- `workers/rollout/llm_server.py`、`vllm_rollout/{vllm_async_server,utils,vllm_rollout}.py`：见 1C。

---

## 3. 运行时流程

### 3.1 校准（入口仓库 `calib/` 下的四个任务）
1. **测速表**：调用 vLLM fork 的 `tools/precision_scheduler/tpot_heatmap.py`（配全零 LoRA）→ `heatmap.json`。
2. **长度分布**：`examples/precision_scheduler/recipes/calibrate_tail_w4.sh`
   - 第一遍 `rollout_only.sh`，纯 BF16，记录 token → BF16 trace；
   - 第二遍 `cli calib-tail-w4`，切点处换 INT4 接着生成 → W4 continuation trace。
3. **斜率**：一小段 BF16 完整训练（`long_run/train_arm.sh`），再 `cli fit-downstream --kind metrics` → `downstream_slope.json`。
4. **静态策略**：`cli watch-ema --initialize-only` 写出第 0 版策略 `policy_static.json`，给"静态 Tail-W4"组用。它和在线组的第 0 版用同一套参数，所以两组起点完全一样。

### 3.2 一步训练（在线更新组，`recipes/continuous_ema.sh`）
启动：watcher 先写 `RUN_DIR/policy.json`（revision 0），然后后台运行 watcher，前台运行 `full_step.sh` → `run_fullstep.sh` → `common.sh` → `verl.trainer.main_ppo`（Megatron）。

每一步：
1. **同步点**（verl）：等 `policy.json` 的 revision 前进。
2. **rollout**（vLLM）：在 rollout 边界重读策略；BF16 生成，到切点切 INT4；vLLM 写 `switch_observations.jsonl`，verl 的 tracer 写 `traces/request_lifetimes_*.jsonl`。
3. **watcher**（旁路进程，靠文件通信）：数完成了几轮，读入对应的 switch 记录，更新分布，重算策略，原子覆盖 `policy.json` 和 `online_ema_state.json`，往 `online_ema_history.jsonl` 追加一行。
4. **训练**（Megatron）：reward、old log-prob（不算 entropy）、ref、GRPO update。
5. **权重同步**：只把 LoRA 发给 vLLM（ZMQ / 共享内存），INT4 shadow 不动。

保护：watcher 中途挂了，脚本会停掉训练并写 `RUN_DIR/FAILED`。多卡数据并行时 watcher 只从第 0 个副本的 trace 学习，所有副本读同一个策略文件。

### 3.3 其他组（`long_run/train_arm.sh`，不起 watcher）
策略是固定字符串或固定文件：`fixed_frontier:100000000`（BF16 基线，同一引擎永不切）、`uniform_w4`、`fixed_frontier:<K>`、`policy_static.json`；原版 vLLM BF16 参考组不开双精度。

---

## 4. 新增配置项

**`actor_rollout_ref.rollout.precision_scheduler.*`**（括号里是对应的 vLLM 环境变量）
- `enable`（`VLLM_DUAL_PRECISION_ROLLOUT`）：总开关
- `lora_fast_path`（`ROLLOUT_QLORA`）、`lora_dual_stream`、`lora_fuse_packed`：LoRA 快速路径相关
- `int4_model`（`VLLM_DUAL_PRECISION_INT4_MODEL`）：INT4 checkpoint
- `policy`（`VLLM_DUAL_PRECISION_POLICY`）：策略字符串或文件
- `bf16_layers` / `int4_modules`：哪些层保持 BF16 / 哪些模块用 INT4
- `reload_policy_each_rollout`、`online_observations`、`require_policy_advance`：在线更新相关
- `reprefill`：re-prefill 消融（脚本里设为 false）
- `sleep_level`：打开时强制 1
- `validate_shadow` / `validate_lifecycle`：检查
- `request_trace_dir` / `request_trace_log_tokens`：请求 trace
- `zmq_namespace` / `force_shm_weight_transfer`：同机隔离
- `policy_barrier_timeout_s`：仅 verl，同步点超时

**`trainer.*`**：`rollout_only`、`rollout_only_steps`、`save_initial_checkpoint`、`exit_after_initial_checkpoint`、`ray_master_port_range`、`stable_sample_uid`。
**其他**：`rollout.model_path`、`actor.old_log_prob_calculate_entropy`、`ray_kwargs.ray_init.{include_dashboard,_temp_dir}`。
运行脚本吃的环境变量（`RUN_DIR`、`MODEL_KEY`、`POLICY`、`LORA_FAST_PATH`、`EMA_*` 等）写在 `examples/precision_scheduler/common.sh` 文件头。

---

## 5. 脚本：哪些是主流程用的

"主流程"= 入口仓库 `tailw4/plan.py` 直接或间接调用。

| 路径 | 用途 | 主流程 |
|---|---|---|
| `examples/precision_scheduler/common.sh` | 公共函数：策略 → Hydra 参数、模型配置叠加、run 目录结构、启动 | 用 |
| `examples/precision_scheduler/run_fullstep.sh` | 唯一的 GRPO 启动脚本（默认 Megatron） | 用 |
| `recipes/calibrate_tail_w4.sh`、`recipes/rollout_only.sh` | 校准两遍 | 用 |
| `recipes/continuous_ema.sh`、`recipes/full_step.sh` | 在线更新组：watcher + 训练 | 用 |
| `long_run/train_arm.sh` | 其他组、共享初始 adapter、斜率探测 | 用 |
| `long_run/evaluate_lora_patch.py` | held-out 评测 | 用（accuracy 线） |
| `data/prepare_{gsm8k,bigmath,math_sets}.py` | 数据集 | 用 |
| `rewards.py` | 奖励函数 | 用 |
| `models/{qwen3_5_4b,qwen3_5_9b,phi4_mini_reasoning}.yaml` | 每个模型的配置（HF id、LoRA 目标层、INT4 checkpoint） | 用 |
| `scripts/precision_scheduler/env/run_gpu.sh` | GPU 启动包装（独立进程组、私有 Ray 临时目录、拒绝占用中的 GPU） | 用 |
| `scripts/precision_scheduler/quantize_w8a16.py` | uniform W8 对照组的 checkpoint | 有 W8 组时用 |
| `run_megatron_fullstep.sh`、`run_fsdp_fullstep.sh` | 两行包装 | 不用（测试） |
| `recipes/train_replay.sh`、`analysis/build_replay.py` | 不跑 rollout 的训练计时 | 不用 |
| `long_run/summarize_runs.py` | 效率汇总 | 不用（分析在我们自己这边做） |
| `scripts/precision_scheduler/env/{activate.sh,check_env.py,populate_vllm_worktree.sh}` 等 | 旧的环境脚本 | 不用（已被入口仓库 `setup.sh` 取代） |
| `tools/precision_scheduling/policies/build_static_policy.py` | 生成固定策略 JSON | 不用（主流程用策略字符串） |
| `tools/validate_rollout_run.py` | rollout run 的验收检查 | 不用（测试用） |

---

## 6. 测试

- `tests/experimental/precision_scheduler/`：策略工具包的单元测试和 golden 测试（附测试数据）。
- `tests/precision_scheduler/`：运行脚本的 CPU dry run、环境约定、数据准备和奖励的 golden 测试；`gpu/test_recipes_gpu_smoke.py`。
- `tests/workers/rollout/`：请求 trace、配置 → 环境变量、ZMQ 命名、双精度相关钩子。
- `tests/trainer/ppo/v1/test_rollout_only_fit_on_cpu.py`、`tests/special_e2e/precision_scheduler/`。
- 模型支持：phi3 bridge（GPU）、padded entropy、rope、PEFT 层名映射、jagged index_select 等。
