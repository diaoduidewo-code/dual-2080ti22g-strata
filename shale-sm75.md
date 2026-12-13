# Shale (2954-ly/shale) sm_75 单卡复现 → 双卡 layer-split 调优全记录

> 机器：5800X / 2×RTX 2080Ti 22G（TU102-300 **非 A**，功耗墙锁 250 W）｜GPU1 在 x16 槽（主卡）、GPU0 在 x4
> 部署：独立目录 `~/shale`，端口 8000（与原生 strata 一致），**不动生产 strata**
> 模型：单卡阶段用 `SC117/...-IQ3_XXS`（15.54 GB）；双卡阶段换 `UD-IQ4_XS abliterated`（20.5 + 11.5 GB 双 shard）
> 日期：2026-12-13 → 12-14

**两条主线**：① 单卡能不能复现上游 301–344（见 §2–§3）；② 双卡 layer-split 能不能更好（见 §4b–§4m）。
一句话结论：**单卡复现成功（prose 206.8），双卡只在长上下文 prefill 与长代码生成上有收益，散文/中文反而 −6~10%**。

## 0. 功耗墙声明

测试卡 TU102-300 非 A 版，**实际可用功耗墙只有 250 W**。上传 280/320 W 属于无效设置（vBIOS 只声明范围，非 A 版不放开）。
所有对比数据均在 **250 W** 下取得。Shale README 的 320 W 数据**不可直接同口径对比**。

## 1. 编译

```bash
cmake -S engine -B build-shale-sm75 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75-real -DSTRATA_GEOMETRY=flash_next -DSTRATA_ENABLE_CUDA=ON
cmake --build build-shale-sm75 --target strata-poly -j16
```

CUDA 13 工具链，编译约 15–20 min。产物 `build-shale-sm75/strata-poly`。

## 2. 关键发现：两个 prefill 开关默认是关的

引擎启动日志会打印：

```
strata-poly: Qwen4 STRATA_GDN_MMA: unchanged (unsupported shape, architecture or shared memory)
```

这不是"形状不支持"，而是 **sm_75 的门默认关闭**。源码 `gdn_mma.cu:513`：

> The sm_75 FP16 tensor-core arm is opt-in: `STRATA_GDN_MMA_TURING=1` turns it on.

同理 `STRATA_PF_I8MMA_TURING`（Turing prefill INT8 张量核）默认不开。

### 16K prompt prefill 实测（250 W，同一条 prompt，只改环境变量）

| 配置 | prefill tok/s | 相对基线 |
|---|---|---|
| A 全默认 | 1,399 | — |
| B `GDN_MMA=1 GDN_MMA_TURING=1` | 1,513 | +8.2% |
| C `PF_I8MMA_TURING=1` | **2,229** | **+59.3%** |
| D `PF_FUSED_SM75=1 PF_FUSED_SM75_IQ=1 PF_SM75_COMPACT=1` | 1,385 | −1.0%（**无益，勿开**）|
| E B+C | **2,563** | **+83.2%** |

**结论：radical 的 prefill 差距几乎全部来自 `STRATA_PF_I8MMA_TURING`。** 之前拿默认配置测出的 1399 是"没开门"的数，不是引擎上限。

### decode 不受影响（验证）

同一套开关开/关，prose 512：206.3 → 206.8 / 207.5 / 202.3；zh：170.5/175.6 → 180.6/176.6。
差异在噪声内，**这两个开关是纯 prefill 收益，可放心常开**。

## 3. 250 W 完整数据表

启动命令（`CUDA_VISIBLE_DEVICES=1` 单卡、x16 槽位）：

```bash
export STRATA_GDN_MMA=1 STRATA_GDN_MMA_TURING=1 STRATA_PF_I8MMA_TURING=1
./build-shale-sm75/strata-poly \
  --model models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00001-of-00002.gguf \
  --vram-pool --kv q8_0 --kv-resident 131072 --max-context 524288 \
  --prompt-batch 2048 --lookup 3 --window 8 --expert-swaps 0 --cpu-share 0 \
  --draft-vocab-file models/qwen4-draft-131072-enzh.bin \
  --tokens @models/ids_xxx.txt --max-new N
```

| 项目 | 本机 250 W | Shale README（320 W） | 差距归因 |
|---|---|---|---|
| **prefill 16K** | **2,576** | 2,819.5 | 功耗 + 编译开关差异 |
| prose 512 单流 | **206.8 / 207.5 / 202.3** | 228.2 | ~10%，功耗 |
| 中文 512 | **180.6 / 176.6** | 228.2（中文长文）| 未对齐口径 |
| code4k 1500 | **240 / 288 / 296**（曾达 392） | 437 | 波动大，需控温重测 |
| decode @16K 上下文 | 175.1 | — | — |

极稳项是 prose（三次 202–207），**206 可视为本机 250 W 单卡定值**。

## 4. 与自家 strata 双卡 IQ4_XS 对比

| | strata 双卡 IQ4_XS（250 W） | shale 单卡 IQ3_XXS（250 W） |
|---|---|---|
| decode 短任务 | 189 | **206.8** |
| prefill 16K–37K | 3,458 @37.5K | 2,576 @16K |
| 显存 | 13.9 + 15.2 GiB | 18.47 GiB（单卡） |

**单卡 decode 已超双卡 9.3%**；prefill 仍双卡占优（两张卡分层并行，符合预期）。

## 4b. 双卡 `--layer-split 20` 实测（2026-12-13 02:45）

卡序 `CUDA_VISIBLE_DEVICES=1,0`（GPU1 在 x16 槽，作主卡）。日志确认生效：

```
layers 0 to 19 on card 0: 5120 of 5120 routed experts in VRAM (5.3 GiB)
layers 20 to 39 on card 1: 5376 of 5376 routed experts in VRAM (6.5 GiB)
```

### 交替 A/B（同一 prompt，单/双卡轮流各 3 轮，250 W，均不带 draft vocab）

| 用例 | 单卡 | 双卡 split20 | 变化 |
|---|---|---|---|
| prose 512 | 212.9 / 212.0 / 202.3 | 189.2 / 188.3 / 189.1 | **−9.7%** |
| code4k 1500 | 283.0 / 286.7 / 286.0 | 302.4 / 301.2 / 319.5 | **+7.9%** |
| 中文 512 | 166.9 / 176.0 | 159.8 / 163.3 | −5.8% |
| prefill 16K | 2,615.9 | 2,615.9 | 0（见下）|
| prefill 4K | 2,585.6 | 2,415.6 | −6.6% |

**prefill 两端完全相同**：层切分下 prefill 也是卡0 跑完 0–19 层、卡1 再跑 20–39 层，总计算量与串行总时长不变，没有可并行的部分。

### 分卡比例扫描（prose / code4k）

| split | prose | code4k | zh |
|---|---|---|---|
| 20 (20/20) | 189.1 | 302–319 | 160 |
| 24 (24/16) | 190.1 | 300.3 | 159.4 |
| 28 (28/12) | 190.3 | 271.7 | 167.8 |

比例调整无收益，prose 恒定 190 左右 → **不是不平衡造成的，是每步跨卡 hand-off 的固定延迟**。

### 流水/重叠开关无效

`STRATA_PIPELINE_AUTO` / `STRATA_SPLIT_OVERLAP` / `STRATA_HANDOFF_PIPE` 单独或组合打开，
prose 落在 184.7–192.8（基线本身波动 ±3%），无显著差异。

### Decode 期间功耗/占用（dmon）

| 卡 | 功耗 | SM 占用 |
|---|---|---|
| card0（0–19 层） | 183 W | 52% |
| card1（20–39 层 + LM head + 采样） | 222 W | 47% |

两卡确实都在跑（有 token 级流水），但**都只到约 50% SM**，气泡占了一半。

### 结论

- **双卡 layer-split 对本模型没有整体收益**：散文/中文 −6~10%，只有长代码生成 +8%。
- code4k 的"变快"有一部分来自接受率变化（单卡 79.3%，双卡 87.2%），不是纯算力收益。
- 与官方 strata 双卡 IQ4_XS 的 189 tok/s 几乎重合，说明这是"每卡每层一半 + 一手交棒"这类切分的固有水平，与引擎无关。

### 已知硬限制：`--draft-vocab-file` 与 layer-split 不兼容

```
strata-poly: card 0: --draft-vocab-file: output head has no usable rows
```

源码 `engine.cpp:4171`：`output_.p == nullptr` 时直接 throw。层切分下 output head 只在最后一张卡上，卡0 没有行可用。这是 bug 级限制，不是参数问题。

## 4c. KV 纯显存热环扩容（`--kv-resident`）——收益最大的一项

背景：`--kv-resident 131072` 时，热环只有 128K 格在显存里，超出部分走 UVA（pinned RAM）滑移。
q8_0 KV 为 **544 B/row**，扩容代价很小。

### 显存代价（单卡）

| `--kv-resident` | VRAM pool | 相对 128K |
|---|---|---|
| 131072 | 14,084 MiB | — |
| **262144** | **15,580 MiB** | +1.46 GiB |
| 524288 | 17,266 MiB（卡上 17,953 可用，余 687 MiB）| +3.1 GiB |

### 224K 真实长任务（prompt 229,376 tokens，250 W）

| 配置 | 热环 | prefill | decode |
|---|---|---|---|
| 单卡 | 131072 | 1,573.5 | 259.1 |
| **单卡** | **262144** | **2,101.0** | **314.3** |
| 单卡 | 524288 | 2,096.7 | 312.0 |
| 双卡 split20 | 131072 | 1,412.1 | 157.2 |
| **双卡 split20** | **262144** | **3,466 / 3,444** | **291.0 / 290.1** |

- 单卡扩到 256K：**prefill +33.5%，decode +21.3%**。256K 与 512K 性能相同（224K 早已全在环内），**262144 是性价比点**。
- 双卡扩到 256K：**prefill 从 1,412 涨到 3,466（+145%）**，decode 157 → 291（+85%）。UVA 滑移在双卡下代价更重。

### 16K 上下文对照（不受热环影响）

| 配置 | 热环 | prefill | decode |
|---|---|---|---|
| 单卡 | 131072 / 262144 | 2,615.9 / 2,569.3 | 175.7 / 175.7 |
| 双卡 split20 | 131072 / 262144 | 2,597.9 / 2,602.1 | 176.0 / 175.8 |

16K 全部落在 128K 环内，热环扩容与层切分都不改变结果。

### 双卡在长上下文 prefill 上反超（关键）

224K 时双卡 prefill 3,466 vs 单卡 2,101，**1.65×**；16K 时两者打平（2,598 vs 2,569）。
解释：prefill 分块数 8 块（16K/2048）时流水填充/排空吃掉收益；112 块（224K/2048）进入稳态后，
卡1 处理第 n−1 块、卡0 处理第 n 块，两张卡真正并行。

**换算成墙钟**（224K 首轮）：

| | prefill 耗时 | 之后 512 token decode |
|---|---|---|
| 单卡 262144 | 109.2 s | 1.63 s |
| 双卡 262144 | 66.2 s（省 43 s） | 1.76 s |

长上下文 agent 的首轮由 prefill 主导，**双卡在长上下文场景整体更划算**；短对话则是单卡更优。

## 4d. 双卡热环 512K / 1M 与 1M 上下文实测（2026-12-13 03:30）

背景：4c 只验到 256K 热环，且 224K prompt 全在环内，无法判断"更大的环有没有用"。
本节把 prompt 推到 384K / 640K，让它真正越过环边界。双卡 `--layer-split 20`，`CUDA_VISIBLE_DEVICES=1,0`，250 W。

> **本节仍用单文件 IQ3_XXS**（pool 明显小于后面 §4g 的 IQ4_XS：16.1 vs 21.2 GiB）。
> 换到 IQ4_XS 后热环行为一致，但显存更紧，见 §4g–§4h。

### 224K prompt（229,376 tokens）——环大小无关

| `--kv-resident` | `--max-context` | prefill | decode | VRAM pool（卡0/卡1） |
|---|---|---|---|---|
| 262144 | 524288 | 3,486.6 | 290.93 | 7,266 / 8,824 |
| 524288 | 524288 | 3,461.7 | 289.69 | 8,946 / 10,840 |
| 262144 | 1048576 | 3,440.7 | 283.89 | 7,266 / 8,824 |
| 524288 | 1048576 | 3,444.8 | 284.68 | 8,626 / 10,456 |

- 224K 早已全在 256K 环内，**扩到 512K 零收益**（−0.7%，噪声），仍要多占 ~1.7/2.0 GiB。
- `--max-context 1048576` 本身约 **−1.3~1.9%**（大地址空间的代价），量级在噪声边缘但两次一致。

### 384K prompt（393,216 tokens）——越过 256K 边界，收益出现

| `--kv-resident` | prefill | decode | VRAM pool | 墙钟 |
|---|---|---|---|---|
| 262144（仍溢出） | 2,236.9 | 182.14 | 7,266 / 8,824 | 190 s |
| **524288（全程锁显存）** | **3,159.1** | **287.62** | 8,626 / 10,456 | **138 s** |
| 1048576（1M 环） | 3,186.9 | 285.83 | 11,986 / 14,488 | 130 s |

- 262144 → 524288：**prefill +41.2%，decode +57.9%，墙钟省 52 s（−27%）**。
- 524288 → 1048576：+0.9% / −0.6%，纯噪声，但多占 **3.4/4.0 GiB**。384K 用 512K 环刚好。

### 640K prompt（655,360 tokens）——512K 环也不够了

| `--kv-resident` | prefill | decode | VRAM pool | 墙钟 |
|---|---|---|---|---|
| 524288（溢出） | 2,050.7 | 176.40 | 8,626 / 10,456 | 334 s |
| **1048576（全驻留）** | **2,645.7** | **227.81** | 11,986 / 14,488 | **254 s** |

- 溢出 → 全驻留：**prefill +29.0%，decode +29.1%，墙钟省 80 s（−24%）**。

### 满 1M 上下文（prompt 1,048,544 tokens，1M 全驻留）——打穿上限

| 项目 | 值 |
|---|---|
| prefill | **2,079.0 tok/s** |
| decode（32 token） | **182.38 tok/s**（28/28 guessed） |
| VRAM pool | 11,986 / 14,488 MiB（两卡各 22,528，仍有余量） |
| 墙钟（含加载 + 1M prefill） | 511 s |

与 640K 同配置（2,645.7 / 227.81）相比：**满 1M 时 prefill −21.4%、decode −19.9%**。
这是上下文长度本身（KV 读写量翻倍）的代价，不是热环或切分的问题——1M 全程都在显存里。

> 坑：`prompt + --max-new` 必须 ≤ `--max-context`，否则直接报
> `the prompt and --max-new together exceed --max-context`。满 1M 测试要用 1,048,544 token 的 prompt 留出生成余量。

### 三档结论（照上下文长度选，不按"越大越好"）

| 上下文 | 推荐 `--kv-resident` | 依据 |
|---|---|---|
| ≤256K（Codex 常态） | **262144** | 512K 零收益，省 1.7–2.0 GiB |
| 256K–512K | **524288** | 比 256K 环快 41%/58%；比 1M 环快 0 但省 3.4 GiB |
| >512K | **1048576** | 1M 全驻留，双卡仍有富余 |

`--max-context 1048576` 只要不是跑 >512K，一律付 ~1.5% 的代价；常态会话建议仍写 524288。

## 4e. 修掉 `--draft-vocab-file` × layer-split 的崩溃，并把 decode 找回 7.1%

### 真实原因（不是"取错卡"）

```cpp
if (hi_ == n_layer_) {                 // 只有"层范围结束在最后一层"的那张卡上传 output head
    output_ = upload(head ? head : gg_->find("token_embd.weight"), "output.weight", ...);
}
...
if (!own_blocks()) build_draft_vocab_head();   // 每张卡都会调用
```

`build_draft_vocab_head()` 里原本是：

```cpp
if (row == 0 || output_.p == nullptr) throw std::runtime_error("--draft-vocab-file: output head has no usable rows");
```

所以主卡必然拿到 `output_.p == nullptr` 并抛异常。**交换 `CUDA_VISIBLE_DEVICES` 解决不了**：
它只改物理卡编号，层切分仍把 20–39 层（含 output head）放在最后一站逻辑卡上。

### 一行修法

```diff
+    // Layer split: only the card whose range ends at the last layer uploads the output head.  The other cards
+    // hold no rows to gather and compute no draft logits, so the compact head is built there and left empty here.
+    if (output_.p == nullptr) return;
     const size_t row = strata::quant::row_bytes((int) output_.type, n_embd_);
-    if (row == 0 || output_.p == nullptr) throw ...
+    if (row == 0) throw ...
```

`cmake --build build-shale-sm75 --target strata-poly -j16` 约 90 s。启动日志出现（只在最后一站）：

```
qwen4: Split-2/2 draft head 131072/248320 rows (src type 14, 144.0 MiB; target output.weight untouched)
```

补丁留档：`ref-patch/shale-draftvocab-layer-split.patch.md`，远端备份 `engine/src/poly/engine.cpp.draftvocab.bak`。

### 效果（250 W，交错 A/B，配对比较）

| 用例 | 全量 248K 草稿头 | 紧凑 131K 草稿头 | 变化 |
|---|---|---|---|
| **双卡 prose 512** | 173.52 / 173.16 / 181.35 / 177.96 / 181.97 / 176.80（均 177.5） | 193.43 / 192.05 / 182.69 / 190.50 / 184.66 / 197.41（均 190.1） | **+7.1%**，6 组配对全胜 |
| 双卡中文 512 | 156.27 / 158.59（均 157.4） | 161.95 / 166.00（均 164.0） | +4.2% |
| 双卡 code4k 1500 | 289.97 | 301.79 | +4.1% |
| 单卡 prose 512 | 206.23 / 200.61（均 203.4） | 210.04 / 207.33（均 208.7） | +2.6% |
| 单卡中文 512 | 168.88 | 178.29 | +5.6% |

双卡收益比单卡大，原因：**流水吞吐由最慢 stage 决定**，最后一站要跑 20 层 + LM head + 草稿头；
把草稿头的行数从 248,320 削到 131,072（−47%）直接缩短关键路径。单卡没有这个 stage 竞争，只省算力本身。
注：`STRATA_DRAFT_HEAD_Q4=0`（改成 gather 出 fp16 紧凑头）反而更慢（182.5 vs 198.6），不要关。

### 同时排除的三类"补救"（全是噪声）

| 尝试 | 结果 |
|---|---|
| `STRATA_P2P_HANDOFF=1`（hand-off 缓冲区放下游卡显存、走 NVLink 直写） | 192.52 vs 基线 191.39 |
| `+STRATA_HANDOFF_PIPE=4` | 191.77 |
| `STRATA_PEER_DIRECT=1` / `STRATA_P2P_DECODE_SCATTER=1` | 189.58 / 188.91 |
| `--window 4 / 8 / 5-lookup / 0-lookup` | 194.86 / 193.58 / 188.79 / 194.08（噪声内） |
| `--window 12 / 16` | 直接拒绝：`a window is 1 to 8 tokens, or 0 for the model's own` |
| `--no-draft`（关草稿） | **124.68**（草稿值 1.55×，验证接受率才是主杠杆） |

结论：**hand-off 的 2 KB 传输不是瓶颈（P2P 直写无收益），代价在每步一次的同步往返**；
`--window` 上限 8 把"每步多带 token"这条路封住了；能改的只有让关键 stage 变短，也就是这个紧凑草稿头。

### 还没试的（源码里有，但不在 strata-poly 前端）

`engine/src/program/generate.cpp`（另一个前端，未编译进构建）里有两项专门解决双 stage 解码：

- `--mtp` + `--spec N` + `mtp_first`：0.1.44 起草稿器可以放在**第一张卡**上
  （条件是 draft head 用 subset 文件——正好是我们现在的配置），草稿链不再阻塞最后一站；
- `--pipeline-windows 2`：stage0 跑下一个窗口、stage1 校验当前窗口。注释明确写"两个 stage 时会输，
  因为草稿链与窗口抢最后一张卡"——即 `mtp_first` 是它生效的前提。

要验需要单独编译那个前端（`--mtp/--spec/--pipeline-windows` 在 strata-poly 的 `--help` 里没有）。

## 4f. 外部 DFlash2 神经侧车：验完即弃（2026-12-13 上午）

先纠正一个误判：**v0.3.5 (db36253) 源码里 DFlash2 是完整存在的**——`grep -rn -i dflash engine/` 命中 1599 处，
二进制已编入 `dflash2_poly.cu.o`，`--help` 有 `--dflash2 PATH`。drafter 也顺利下载
（`RadixArk/Qwen4-35B-A3B-Dflash2`，790 MB，81 张量，`fc.weight=[2048,10240]=5 taps×2048`），
config 各项（hidden 2048 / 5 层 / inter 6144 / rank 256 / topk 16 / window 2048）全部通过 loader 校验。

**但它有两道硬阻断**：

1. **设计层**：`engine/src/poly/qwen4.cpp:477-482` —— `if (split_ || opt_.batch>0)` 直接抛
   `DFlash2 drafter disabled (--layer-split is active)`，无环境变量可绕。**双卡 + DFlash2 在当前二进制上不可能存在。**
2. **模型匹配层**：单卡（`CUDA_VISIBLE_DEVICES=1`，去掉 layer-split）能正常加载——

   ```
   DFlash2 drafter loaded (Q8_0, 5 layers, block=8, taps=5, head_vocab=131072/248320,
                           causal=1, 542.1 MiB VRAM, capture=64.6 ms)
   ```

   但**接受率 0.00 over 8 rounds**（`0 of 51 guessed` / `1 of 53`），引擎自停 `DFlash2 paused -> lookup3`，
   decode 掉到 **79.7–99.5 tok/s**（单卡 MTP 同期 206.8）。

已排除：`STRATA_DRAFT_HEAD_Q4=0`（仍 1/53 死）、rope_theta（已正确从 config 读到 1e7）。
真因在 taps 架构侧——drafter 的 taps 是 19/23/27/31/35，需要 target 的 4 条 hyper-connection 流均值，对不上。

**结论：舍弃。** 继续用模型自带的 `blk.40.nextn` MTP + 131K 剪枝词表（§4e 里那套）。

## 4g. 换模型：UD-IQ4_XS 双卡基线四档（2026-12-13 下午）

IQ3_XXS 单卡已经跑赢原生双卡 decode（§4），但语义质量是 3.06 bpw 的代价。双卡有 44 GB 显存，
所以换高精度的 **UD-IQ4_XS abliterated**（bpw 4.25）看能不能两头都要。

**权重构成**（`~/shale/models/q4xs/`，注意是软链拼的）：

| shard | 文件 | 大小 | 内容 |
|---|---|---|---|
| shard1 | `Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf` | 20.5 G | 911 张量，`block_count=41`，含 `blk.40.nextn.*` 6 张量 |
| shard2 | 软链 → `UD-Q4_K_XL-00002.gguf` | 11.5 G | 只有 1 个张量：PLE 表 |

参数：`split20 / q8_0 KV / kv-resident 262144 / max-context 1048576 / lookup 3 / window 8 / 131K 词表 / 250 W`

| 用例 | decode | prefill | 接受率 |
|---|---:|---:|---:|
| prose 512 | **168.1** | — | 57–59% |
| 中文 512 | **155.8** | — | 53–59% |
| code4k 1500 | **278.5** | — | 87.9% |
| 16K | 153.9 | 2 708 | — |
| 224K | 265.4 | 3 581 | 93% |

显存 pool 10 202 / 11 002 MiB（专家 8.1 + 8.7 GiB，10496/10496 全在显存），加载 20.7 s。

**对原生 strata 生产基线**（0.1.78 `q4_lite` + DFlash2 spec4 + chunk 8192）。
注意两者 prompt 不同源，只能看量级，不能当严格配对：

| 档 | 原生 strata | shale IQ4_XS 双卡 |
|---|---|---|
| 短 prose decode | 189 | 168（**−11%**）|
| 4.6K decode | 132.0 | —（code4k 278.5，输入不同，不可直比）|
| 154K | pre 3 849 · dec 110.7 | — |
| 224K | pre 3 580 | pre 3 581 · dec **265.4** |
| 466K | dec 105.2 | — |
| 934K | pre 2 529 · dec 93.3 | 未测 |

**224K 起 prefill 打平、decode 约 2.4×**（原生在 154K/466K 是 110.7/105.2，224K 落在 105–111 区间）。
只有**短档输 11%**——原生那套 DFlash2 spec4 在短 prompt 上吃满，而我们的 lookup3 短链草稿不够长。

## 4h. 640K prefill 悬崖：`--kv-resident` 必须跟着 `--max-context` 一起上 1M

第一次跑 640K 时 prefill 只有 **903**、1M 只有 **571**（decode 124 / 88），断崖式崩塌。
不是上下文太长算不动，是 **`--kv-resident 262144` 把热环钉在 256K**：超出部分走 UVA（pinned RAM）滑移，
而 `--max-context` 又开着 1M，大地址空间 + 滑移叠在一起。

改成 `--kv-resident 1048576 --max-context 1048576` 后（同 655 360 token prompt）：

| 配置 | prefill | decode | pool（card0/card1） |
|---|---:|---:|---|
| res 262144 | 903 | 124.2 | 10 202 / 11 002 |
| **res 1048576** | **2 737.5** | **170.56** | 14 922 / 16 666 |

**prefill 3.03×、decode +37%**，接受率 27/32，experts 100% VRAM，加载只要 5.9 s。

代价：1M KV 环约 **5.4 GiB**（q8_0 是 544 B/row/层），card1 只剩 **687 MiB** 余量（free 17457）→ 可行但贴边，不能再往上加东西。

> **结论：IQ4_XS 生产化必须 `res = ctx = 1M`。256K 热环只适合确定 ≤256K 的任务。**

## 4i. `--prompt-batch`：4096 是硬上限，而且是次优点 → 降到 1024

原生 strata 把 `--prefill` 从 4096 改到 8192 时 prefill 涨了一大截，这里能不能照抄？**不能。**

- **硬上限**：`engine/src/poly/engine.cpp:4207` `if (prompt_batch < 1 || > 4096) throw "a prompt batch is 1 to 4096 tokens"`。
  写 8192 启动即拒。所以对不齐原生那套 chunk 8192。
- **显存成本**：每 1024 token ≈ **0.5 MiB/卡**（实测，help 里写的 1.4 MiB 不对）。pb=4096 比 1024 多占 1.5–1.6 GiB/卡。
- **大 batch 反而更慢**（16K prompt）：

| pb | 512 | 1024 | 2048 | 3072 | 4096 |
|---|---:|---:|---:|---:|---:|
| prefill | 3 217 | 3 214 | 2 721 | 2 708 | 2 695 |

≥2048 直接掉 16–19%。怀疑 `rows≥2048` 触发 pooled 路径的 `rekeep / pool_reseed`
（`engine.cpp:6631`、`7054` 在 `prompt_rows_ >= 4096` 处有额外 reseed）。

**落地改成 1024 后全档复测**（res=ctx=1M、split20、250 W、双卡）：

| 档 | pb 4096 | **pb 1024** | 变化 |
|---|---:|---:|---|
| prose 512 decode | 169.8 / 169.5 | 169.79 / 170.59 | 持平 |
| 16K prefill | 2 695–2 724 | **3 239.0 / 3 239.8** | **+20.2%** |
| 16K decode | 173.5 | 170.33 / 170.45 | −1.8%（噪声内）|
| 224K prefill | 3 566–3 581 | 3 612.5 / 3 586.3 | +1.2% |
| 224K decode | 203–208 | **205.77 / 205.75** | 持平 |
| 640K prefill | 2 737 | 2 716.5 | −0.8% |
| 640K decode | 170.6 | 167.25 | −2% |

**16K 档 +20%，长档持平，还白赚 1.5 GiB/卡** → 1024 是这套引擎的甜点。
（原生那次 4096→8192 的收益来自 `q4_lite` 引擎——kv-resident 32768、int8 KV、chunk 8192——不可移植。）

## 4j. layer-split 显存平衡扫描：23 是平衡点，但不是最优点

先修正卡序映射：**引擎日志的 `card0` = nvidia-smi 的 GPU1（x16），`card1` = GPU0（x4）**。
每移 1 层 = **416 MiB** 池。总池恒定 31 588 MiB；固定开销 GPU1 ≈ 3850、GPU0 ≈ 4470 MiB（CUDA ctx + decode graph + scratch）。

| split | GPU1 used / 余 | GPU0 used / 余 | 两卡余量差 |
|---|---|---|---:|
| 20 | 18 654 / 3 874 | 21 210 / 1 318 | 2 556 |
| 21 | 19 150 / 3 378 | 20 784 / 1 744 | 1 634 |
| 22 | 19 618 / 2 910 | 20 322 / 2 206 | 704 |
| **23** | 20 088 / 2 440 | 19 860 / 2 668 | **228**（层粒度 416 → 理论下限 ±208）|
| 24 | 反向失衡 | — | — |

**但代价不在噪声里**（接受数完全可复现）：

| split | prose 512 | code4k decode | code4k 接受率 |
|---|---:|---:|---:|
| 20 | 169.8 / 169.5 | **215.9 / 215.4** | 389/504 = 77% |
| 22 | 168.9 / 174.9 | 173.4 / 173.1 | 345/524 = 66% |
| 23 | 171.3 / 177.0（+2.6%）| 186.3 / 186.0 | 361/506 = 71% |

**split 23 让 code4k decode 掉 13.7%**，prefill 三者同档（2 478–2 520）。
散文略涨 2.6%，但代码是重负载场景。

> **结论：保持 20。** 多出来的 1.3 GiB 余量不值 13.7% 的代码吞吐；split 22 是两头不讨好（平衡没到位 + 代码更慢）。

## 4k. 显存账目：20.7 GiB 池里没有 PLE，PLE 在主机内存

一个容易误判的点：模型加载后两卡只有 8.1 + 8.7 GiB 专家权重，看起来"很空"，于是怀疑 PLE 表没进显存会拖慢。
实际情况：

```
pool 20.71 GiB = routed experts 16.8 GiB
               + dense 层 / MTP 头 / 131K 剪枝草稿头 / KV 环 / scratch  约 4.0 GiB
```

**PLE 是 10.7 GiB 的主机 mmap，从来不进显存。** 源码 `qwen4.cpp:275` 注释写得很明确：

> Keep the 11+ GB PLE table mmap'd on host; never upload to VRAM.

`per_layer_token_embd.weight [128, 160003584]` type 20，`ple.ngram_size=3`、`heads_per_ngram=8`。
每个 prompt 块由 CPU 反量化 16 行 → pinned 缓冲 → `cudaMemcpyAsync` 上卡。所以它**本来就不该占 VRAM**，
不存在"缺页"问题。

**PCIe 实测**（`dmon` + 自建 probe，16K 生僻字 / 长代码任务）：加载期 11.6 s、峰值 11.5 GB/s；
推理期 **0.3–1.3 MB/s**，无任何尖峰。→ 这条路可以放心。

## 4l. 三方同口径对照（同 prompt、同一条 `/v1`、250 W、`last_timings` 取数）

| 用例（输入/输出） | shale IQ4_XS 双卡 | shale IQ3_XXS 单卡 | 原生 strata |
|---|---|---|---|
| code779 778/768 | pre 1 698 · dec **231.9** · acc 79.2% | pre 1 672 · dec 265.9 · acc 77.7% | pre 1 493 · dec 190.3 · acc 82.2% |
| 4 568/192 | 3 055 · **181.4** · 68.2% | 2 382 · 173.4 · 55.4% | 2 370 · 156.7 · 71.0% |
| 37 516 | 4 044 · **172.7** · 70.2% | 2 349 · 172.9 · 57.8% | 4 043 · 140.4 · 65.8% |
| 76 680 | 3 957 · **165.1** · 66.8% | 2 243 · 178.6 · 62.1% | 4 245 · 134.1 · 65.4% |
| 154 384 | 3 813 · **158.6** · 67.6% | 2 088 · 176.8 · 63.2% | 4 157 · 128.8 · 62.3% |
| 477 560 | 3 081 · 128.4 · 58.0% | 1 622 · 119.0 · (100%*) | 3 362 · 126.5 · 69.8% |

- **decode：shale 双卡全面领先原生 15–35%**（短 1.22×、4.5K 1.16×、37K 1.23×、77K 1.23×、154K 1.23×、477K 1.02×）。
- **IQ3_XXS 单卡在中长上下文 decode 与双卡打平甚至更好**（173–179 平台），但 prefill 只有双卡一半（单卡算力）。
- **原生 prefill 在 ≥77K 略胜 6–9%**（`--prefill 8192` 的功劳，见 §4i：我们这引擎抄不了）。
- 数据瑕疵：IQ3 r2 与原生 r2 的 `last_timings` 出现串档（报 `output_n 256 / acc 100%`），以 r1 为准。

## 4m. 生产化：`shale` / `shale1` 一体启动器（引擎 + PolyStrata 网页）

`strata-poly` 本体是 CLI，没有端口；`--serve` 只是 stdin/stdout 行协议。
HTTP + 网页由 `terminal/serve/server.py` 提供，所以"像原生 strata 一样自带网页"要自己做托管壳。

```
~/shale/shale                                         # 一份实现，按 basename 分派
~/bin/shale    → IQ4_XS 双卡 split20, res=ctx 1M       #   :8000
~/bin/shale1   → IQ3_XXS 单卡(GPU1), res=ctx 524288    #   :8000
~/bin/qwen4-shale                                     # 兼容旧名
```

用法 `shale [start|stop|status|restart]`，与 `~/bin/qwen4` 同形：等 health 匹配 model 名、pid 文件、summary、stop。

| 项 | 落地方式 |
|---|---|
| 端口 | **统一 8000**（与原生 strata 一致），原 :8096/:8097 退役 |
| 互斥 | 22.5 G×2 装不下两套 → start 时先 TERM 另一个；8000 被非 shale 进程占用则拒绝并提示先 `qwen4 stop` |
| 开机自启 | **全部为 0**：systemd(user/system)、crontab、/etc/cron.d、rc.local、~/.config/autostart、bashrc/profile 均无条目，只有手动命令 |
| API key | **两份 config 都没有 `api_key`**，`/health` 报 `"api_key": false`，监听 0.0.0.0:8000。局域网裸奔（已知风险）；要鉴权只需 config 加一行再 restart |
| 视觉 | config 加 `vision` 块（`exe/ mmproj/ model/ gpu:true`），`/health` → `"images": true` |

两个坑（都踩过）：

1. `python -m serve.server` **必须在 `~/shale/terminal` 做 cwd**，否则 `ModuleNotFoundError: No module named 'serve'`。
2. `~/shale/.venv` 缺 jinja2 → 改用 control 自带 python 3.12（0.1.78）；tokenizer 必须用
   `packs/qwen4-35b-a3b-ud-iq4_xs/tokenizer`（含 `token_type.json`），`models/tok2` 缺它。

**视觉塔固定到 GPU1（x16）**：`CUDA_VISIBLE_DEVICES=1,0` 下 device0 = 物理 GPU1，视觉塔随之钉在 x16 那张。
实测（shale restart 后）：`images: true`，带 64×64 PNG 的 `/v1/responses` → 200 且正确描述图片（0.9 s，input 41 tokens）；
显存 GPU0 19 650 / GPU1 18 332（视觉 **+1096 MiB** 全在 GPU1），余量 2 878 / 4 196 MiB。

## 5. 未解决 / 待验

1. **code4k 波动 240–392**：接受率 1 127–1 205/1 451 相对稳定，tok/s 却差 60%，怀疑核心频率/温度墙。需 `nvidia-smi dmon` 同步采样后再定值。
2. **MTP 已接入，但不是侧车**：用的是模型自带 `blk.40.nextn`（`qwen4exp.nextn_predict_layers=1`、`block_count=41`）+ 131K 剪枝词表；
   外部 DFlash2 侧车已验证为 0 接受率并舍弃（§4f）。`generate.cpp` 前端（未编进构建）里的 `--mtp / --spec + mtp_first` 仍未验。
3. **高并发 1M 未验**：满 1M 单流已通（prefill 2 079 / decode 182.4），多流并发会额外吃 KV 环，card1 余量只有 687 MiB。
4. **`shale1`(IQ3_XXS) 的视觉未实测**：config 已带 vision 块、model 指向 IQ3 shard1，但没启动验证过。
5. **`STRATA_PF_FUSED_SM75` 系明确无益**，不要和其他 prefill 开关混在一起报"总收益"。
6. **上游双卡代码未公开**（仓库只有 main、无 dual 分支）→ 见 §7 的验收口径。

## 6. 给上游 strata 0.1.77 的可抄项

- `STRATA_PF_I8MMA_TURING` 思路：Turing 的 INT8 张量核（`mma.16816.s8`）用于 prompt GEMM。官方 0.1.77 是否有等价路径未查（需 `strings` 扫）。
- 其余 SASS 级优化（Q6_K IMMA LM Head、QSA Indexer 三核并行、GPU 采样）需确认官方二进制是否已含。

## 7. 单卡 → 双卡：全过程一览

### 7.1 关键节点

| 阶段 | 动作 | 结果 |
|---|---|---|
| 编译 | CUDA 13 / `sm_75-real` / flash_next | 15–20 min，`strata-poly` 17 min；产出 `build-shale-sm75/strata-poly` |
| 单卡起步 | IQ3_XXS + 250 W | prose **206.8**（上游 README 301–344 为 320 W 口径，250 W 折算后同水平）|
| prefill 开关 | `STRATA_GDN_MMA_TURING`、`STRATA_PF_I8MMA_TURING` 默认关 | 16K prefill 大跳，decode 不受影响 |
| 双卡 | `--layer-split 20` + `CUDA_VISIBLE_DEVICES=1,0` | prose **−8~10%**、code4k **+7.9%**、长 ctx prefill **1.65×** |
| 修崩溃 | `build_draft_vocab_head` 的 `output_.p==nullptr` 早退 | 双卡能挂 131K 词表，decode **+7.1%** |
| 显存热环 | `--kv-resident` 131072 → 262144 | 224K：prefill +33.5%（单卡）/ +145%（双卡）|
| 换模型 | IQ3_XXS → UD-IQ4_XS 双 shard | 质量上台阶，decode 168（短）/ 265（224K）|
| 修悬崖 | `res = ctx = 1M` | 640K prefill **903 → 2 737.5（3.03×）** |
| batch | `--prompt-batch` 4096 → 1024 | 16K **+20.2%**，省 1.5 GiB/卡 |
| 平衡 | split 20 → 22 → 23 → 回 20 | 23 显存最平（差 228 MiB），但 code4k **−13.7%** → 保持 20 |
| 弃侧车 | DFlash2 | 与 layer-split 互斥 + 单卡 0% 接受率 → 舍弃 |
| 生产化 | `shale` / `shale1`，端口 8000，无自启 | 网页 + API 一体，`images: true` |

### 7.2 最终生产配置（`shale`）

```
IQ4_XS 双 shard ｜ --layer-split 20 ｜ CUDA_VISIBLE_DEVICES=1,0
--kv-resident 1048576  --max-context 1048576       # 两个必须一起给
--prompt-batch 1024                                 # 4096 是硬上限且次优
q8_0 KV ｜ --lookup 3 ｜ --window 8 ｜ 131K 剪枝草稿头
250 W ｜ port 8000 ｜ 无 API key ｜ 视觉塔固定 GPU1
```

稳态：两卡约 19.6 / 18.3 GiB（含视觉 1.1 GiB），余量 2.9 / 4.2 GiB。

### 7.3 一句话取舍

- **短对话 / 短问答** → 单卡 IQ3_XXS 更划算（decode 208 vs 190），且少一张卡的 hand-off。
- **长上下文 agent 首轮**（prefill 主导）→ 双卡 IQ4_XS，224K 省 43 s 墙钟，且质量更高。
- **长文档多轮续写**（decode 主导，≥37K）→ 双卡 IQ4_XS，165 vs 原生 134。
- **要 500+ tok/s** → layer-split 给不了（decode 0.92–1.08×是架构上限），只有 TP 能，而上游 TP2 代码未公开。

### 7.4 上游放出 TP2 后的验收口径

上游仓库目前只有 `main`、无 dual 分支，"双卡 500+" 的说法没有代码可验。
真出代码后按这个顺序走，别被单个数字带跑：

1. **先判性质**：`grep -rniE 'nccl|all_?reduce|world_size|tp_size' engine/src`。
   有 all-reduce 通路才是真 TP；只有 `layer-split` 就还是换了说法的层切分。
2. **再对基线**：他的 500+ 分母若是单卡代码峰值 466.9，只需 1.07×（层切分都够）；若是仓库均值 344，需 1.45×（必须 TP）；
   若是中文 228 / 英文 237，需 2.1–2.2×（TP2 也偏乐观）。**口径不公开，"要做多久"这个问题甚至不成立。**
3. **我们这边的成功线**：IQ4_XS 双卡现状 168（短）/ 265（224K），TP2 净收益按 1.45× 算 →
   **短档 450–460 才算成功，不是 500**（500 是 IQ3_XXS 3.06 bpw 的口径）。
4. **最后看长档**：154K 接受率 67.6%、477K 58%。TP2 的 KV 切分若伤到 attention 数值或效率，
   接受率一掉，前面的并行红利全吐回去——**4.5K 档看天花板，154K/477K 看接受率**，两条都要过。
