---
title: "SGLang Qwen3 MoE：Attention 切开后，KV 怎么走？"
date: 2026-12-05
categories: [AI, 推理优化]
tags: [sglang, qwen3, context-parallelism, ascend, mooncake]
permalink: /posts/qwen3-pcp-ring-kv/
description: "用 16 个 token 看懂 Qwen3 MoE Prefill Context Parallel：用 Ring 跑分块因果 Attention，再用 Mooncake 把 KV 页写回 Decode 的原序位置。"
---

<link rel="stylesheet" href="{{ '/assets/posts/qwen3-pcp-ring-kv/diagrams.css' | relative_url }}">
<script defer src="{{ '/assets/posts/qwen3-pcp-ring-kv/diagrams.js' | relative_url }}"></script>

<div class="pcp-cover">
  <div class="pcp-cover-track" aria-hidden="true">
    <span>B0</span><span>B1</span><span>B2</span><span>B3</span><span>B4</span><span>B5</span><span>B6</span><span>B7</span>
  </div>
  <p class="pcp-cover-lead">同一份 KV，两种传输。</p>
  <div class="pcp-cover-paths">
    <div><strong>Prefill 层内</strong><span>Q 留在本卡。K/V 按 Ring 轮转，每轮只算因果可见的块。</span></div>
    <div><strong>Prefill → Decode</strong><span>各 rank 把自己的持久缓存页直接写到 Decode 的目标物理页。</span></div>
  </div>
</div>

这篇文章沿 [SGLang PR #12](https://github.com/randgun/sglang/pull/12/files) 的提交 `b715cb206f29` 走一遍。下面始终用一个请求、16 个 token、4 个 PCP rank。两个 token 一块，也恰好一页。页大小和物理页号用于讲解。

## 一个序列，为什么每卡拿一头一尾

PCP（Prefill Context Parallel）切的是 **token 轴**。把请求均分成 8 块，rank `r` 拿原序中的 `Bᵣ` 和 `B₇₋ᵣ`。

| Rank | 前块 | 后块 | 本地 token 顺序 |
|:---|:---|:---|:---|
| R0 | B0 | B7 | 0, 1, 14, 15 |
| R1 | B1 | B6 | 2, 3, 12, 13 |
| R2 | B2 | B5 | 4, 5, 10, 11 |
| R3 | B3 | B4 | 6, 7, 8, 9 |

后面的 Q 能看更多历史 token。等长块情况下，前后配对让每卡的因果可见元素总数相同。这里的前块和后块都指序列位置。GQA 的 attention heads 在另一维，由 attention TP 切分。

Qwen3 MoE 构造 `cp_metadata`，继承的模型代码按同一份 metadata 切 hidden states 和 positions。以 R1 为例，RoPE 用的仍是原始位置 `2,3,12,13`。模型末端 gather 的 hidden states 按 `B0,B7,B1,B6,B2,B5,B3,B4` 到齐，再按 `[0,2,4,6,7,5,3,1]` 恢复原序交给 logits。 [Qwen3 模型入口][qwen3] · [模型切分和恢复][qwen2]

## Attention 的 mask 怎样落到块上

因果规则是 **K 的原序位置 ≤ Q 的原序位置**。放到块上，规则只剩三种。

| K/V 块的位置 | FIA 计算 |
|:---|:---|
| 早于 Q 块 | 全部可见。传 `atten_mask=None`、`sparse_mode=0`。 |
| 与 Q 同块 | 保留因果三角和对角线。传 `self.fia_mask.unsqueeze(0)`、`sparse_mode=3`。mask 的上三角 `True` 标记未来位置。 |
| 晚于 Q 块 | 跳过这组 Q 和 K/V，省掉相应的 FIA 调用。 |

<div class="pcp-lab" data-pcp-lab hidden>
  <div class="pcp-lab-head">
    <strong>逐轮看 Ring Attention</strong>
    <div class="pcp-control" data-control="rank" role="group" aria-label="选择查询所在的 PCP rank">
      <button type="button" data-value="0" aria-pressed="false">R0</button>
      <button type="button" data-value="1" aria-pressed="true">R1</button>
      <button type="button" data-value="2" aria-pressed="false">R2</button>
      <button type="button" data-value="3" aria-pressed="false">R3</button>
    </div>
  </div>
  <div class="pcp-lab-body">
    <div>
      <table class="pcp-matrix" aria-label="因果 Attention 块矩阵，行是 Q，列是 K/V"></table>
      <div class="pcp-legend" aria-label="矩阵图例">
        <span><i class="pcp-full" aria-hidden="true"></i>全看</span>
        <span><i class="pcp-causal" aria-hidden="true"></i>块内三角</span>
        <span><i class="pcp-skip" aria-hidden="true"></i>跳过</span>
      </div>
    </div>
    <div class="pcp-round">
      <span class="pcp-round-label">选择轮次</span>
      <div class="pcp-control" data-control="round" role="group" aria-label="选择 Ring 轮次">
        <button type="button" data-value="0" aria-pressed="true">0</button>
        <button type="button" data-value="1" aria-pressed="false">1</button>
        <button type="button" data-value="2" aria-pressed="false">2</button>
        <button type="button" data-value="3" aria-pressed="false">3</button>
      </div>
      <p class="pcp-round-info" aria-live="polite"></p>
      <p class="pcp-round-note">行标签高亮本地 Q，列标签高亮本轮送到本卡的 K/V。</p>
    </div>
  </div>
</div>

例如 R1 的前块是 B1。Q=2 能看 `0,1,2`，Q=3 再多看 token 3。后块是 B6，Q=12 能一路看到 `0…12`。对 B1 来说是未来的 B3，对 B6 来说已经是历史，所以同一轮的两个 Q 块可以做不同的事。 [FIA mask 和 Ring 分支][ring-mask]

## Ring 每轮传什么，怎么合并结果

每层先对本地 token 做 QKV 投影和 RoPE。K 与 V 分别按 `[前块; 后块]` 排成 `[Tlocal, Hkv_local, D]`，FIA 调用加上批轴后使用 `BSND`。Q 一直留在本卡。

<p class="pcp-ring-order" aria-label="通信方向从 R0 到 R1 到 R2 到 R3，再回到 R0"><b>R0</b><span>→</span><b>R1</b><span>→</span><b>R2</b><span>→</span><b>R3</b><span>→ R0</span></p>

每轮先用 `batch_isend_irecv` 提交 K 和 V 的收发，再拿当前缓冲区算 Attention。等收发完成后，下轮使用刚收到的 K/V。最后一轮只算。对 R1 来说，收到的块顺序如下。

| 轮次 | 当前 K/V 来源 | Q 前块 B1 | Q 后块 B6 |
|:---:|:---|:---|:---|
| 0 | 本地 R1 · B1 / B6 | B1 三角 | B1 全看，B6 三角 |
| 1 | R0 · B0 / B7 | B0 全看 | B0 全看 |
| 2 | R3 · B3 / B4 | 跳过 | B3、B4 全看 |
| 3 | R2 · B2 / B5 | 跳过 | B2、B5 全看 |

第 `loop` 轮的来源是 `(r − loop) mod P`。在 `1 ≤ loop ≤ r` 时，来源前块早于本地两个 Q 块，来源后块晚于它们。回绕后的来源两块都在本地前块与后块之间，只有后块 Q 能看。即使本卡跳过某个块，也仍会转发它，下游 rank 可能需要它。 [P2P 收发][ring-comms] · [各轮的计算分支][ring-mask]

每个 FIA 调用返回局部输出 `Oᵢ` 和这一块的 `LSEᵢ = log Σ exp(score)`。局部输出合并时按该块占全局 softmax 分母的比例加权。

<div class="pcp-equation" aria-label="分块 Softmax 合并公式">
  <code>LSE = logsumexp(LSE₀, LSE₁, …)</code>
  <code>O = Σ exp(LSEᵢ − LSE) · Oᵢ</code>
</div>

如果两个块的局部分母是 1 和 3，合并权重就是 ¼ 和 ¾。代码边算边更新累计输出和 LSE。这个 head 上，非 MLA 的 Ascend FIA PCP 路径实际调用 `forward_ring_pcp`。全量 gather 后按索引选 K/V 的 `forward_fia_pcp` 调用留在注释中。 [在线 Softmax 合并][lse] · [Ascend FIA 入口][ascend-entry]

## Prefill 持久 KV 怎么排

Ring 转的是每层投影后用于计算的临时 K/V。持久缓存的写入位置由 `out_cache_loc` 指定，每卡只写自己产生的 K/V。到 P→D 阶段，发送方才按这个缓存的物理页读数据。

PD 模式先把全长向上对齐到 `2P × page_size`，再切成等长块。每卡按前块、后块分配槽位。构造 `out_cache_loc` 时只取真实 token 的槽位，`req_to_token` 则按这些 token 的原序位置记录槽位。NPU GQA 缓存的底层布局是 `[K/V, 本地层, 物理页, 页内 token, 本地 KV heads, head_dim]`。

R0 的 B0 和 B7 假设落到物理页 7、11。页大小为 2，四个 token 的缓存槽就是 `[14,15,22,23]`。请求表仍把 `0,1,14,15` 分别指到这四个槽位。 [调度侧页对齐][allocation] · [紧凑槽位][slots] · [按原序写请求表][cache-indices] · [NPU 内存池][pool]

## Mooncake 如何写回 Decode 的原序

Decode 先分配目的缓存，把按请求原序排列的物理页表 `dst_kv_indices` 告诉 Prefill。每个 Prefill rank 按本地 zigzag 顺序列出源页，并带上各块的实际页数 `block_page_counts`。Mooncake 用块在原序中的位置算出 Decode 逻辑页，查表后直接写目标物理页。

<figure class="pcp-page-map">
  <div class="pcp-map-stages">
    <div><span>R0 的源物理页</span><strong>11</strong><small>存 B7 的 token 14、15</small></div>
    <span class="pcp-map-arrow" aria-hidden="true">→</span>
    <div><span>请求逻辑页</span><strong>7</strong><small>B7 起点 14 ÷ 页大小 2</small></div>
    <span class="pcp-map-arrow" aria-hidden="true">→</span>
    <div><span>Decode 目标物理页</span><strong>96</strong><small>dst_kv_indices[7]</small></div>
  </div>
  <figcaption>同一块数据从 Prefill 的页 11 直写 Decode 的页 96。逻辑页 7 是查表下标。</figcaption>
</figure>

| Prefill rank | 源物理页 | Decode 请求逻辑页 | Decode 目标物理页 |
|:---|:---|:---|:---|
| R0 | 7, 11 | 0, 7 | 40, 96 |
| R1 | 20, 21 | 1, 6 | 41, 95 |
| R2 | 30, 38 | 2, 5 | 55, 81 |
| R3 | 15, 17 | 3, 4 | 56, 80 |

Decode 按自己的页表 `[40,41,55,56,80,81,95,96]` 读取，看到的就是 B0 到 B7。attention TP 相同时，传输按各层的 K 和 V 缓冲区基址与页跨度算地址。两端都连续的页可以合并。GQA 两端 attention TP 不同时，传输按页定位，再逐 token 拷贝 head 区间。Decode 等齐所需 PCP rank 的完成回执。 [Decode 分配目的页][decode] · [Prefill 组页][prefill] · [Mooncake 页映射][mooncake-map] · [页内 head 切片][mooncake-slice] · [回执计数][responses]

## 这个提交还要验证什么

| 项目 | 结果 |
|:---|:---|
| 等长 Ring 和逻辑页映射 | CPU 推演覆盖 1,960 个 query 行与 8,372 组逻辑页覆盖算例。 |
| 启动检查 | 编译 PR 变更文件时发现 `layer_norm` 重复形参。把两处 PCP 选项注册原样交给标准 `argparse`，复现了重复选项冲突。 |
| Ascend 端到端 | 这个 head 的 NPU 精度、传输与性能仍待验证。 |

**不齐长时，计算切块和分配切块要对齐。** 把请求缩到 14 token，其余参数不变。调度侧仍按 8 个 2-token 块分配，R0 的 B7 没有真实 token。模型侧按真实长度均摊，得到 `[2,2,2,2,2,2,1,1]`，把 token 13 放到了 R0 的 B7。这个 head 将调度侧的 `prefill_cp_metadata` 写进了 `ModelWorkerBatch`，但未接进 Qwen3 的 `ForwardBatch.cp_metadata`。此外，此例各 rank 的模型 token 数是 `[3,3,4,4]`，Ring 的 `zeros_like` 接收缓冲区按本地形状建。实际写缓存和收发会怎样，需要在设备上验证。 [调度侧对齐][allocation] · [模型侧均摊][model-split] · [接收缓冲区][ring-comms]

**页号对了，还要看字节跨度。** FIA 把每层池视图展平成 `[slots,1,Hkv,D]`，这个 head 取该视图的 `[0].nbytes` 作 `item_len`。Mooncake 用页号乘 `item_len` 寻址。按源码推导，`page_size > 1` 时，一个 token 槽与一个物理页的字节数会差一个 `page_size` 因子。需要以设备侧实测确认。 [NPU 缓存视图][pool] · [传输地址计算][mooncake-address]

以上结论绑定 PR 的这一个提交。Ascend 的参数校验还要求 PCP 关闭 chunked prefill 和 radix cache，并禁止在 Decode 侧开启 PCP。 [重复形参][duplicate-argument] · [PCP 选项一][cli-one] · [PCP 选项二][cli-two] · [运行约束][constraints]

[qwen3]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/models/qwen3_moe.py#L1011-L1048
[qwen2]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/models/qwen2_moe.py#L634-L712
[ring-mask]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py#L1074-L1126
[ring-comms]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/hardware_backend/npu/attention/ring_utils.py#L56-L102
[lse]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/hardware_backend/npu/attention/ring_utils.py#L14-L53
[ascend-entry]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/hardware_backend/npu/attention/ascend_backend.py#L1212-L1237
[allocation]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/managers/schedule_batch.py#L1550-L1660
[slots]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/managers/schedule_batch.py#L1834-L1865
[cache-indices]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/mem_cache/common.py#L133-L179
[pool]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/hardware_backend/npu/memory_pool_npu.py#L51-L110
[decode]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/disaggregation/decode.py#L573-L595
[prefill]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/disaggregation/prefill.py#L719-L830
[mooncake-map]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/disaggregation/mooncake/conn.py#L386-L455
[mooncake-slice]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/disaggregation/mooncake/conn.py#L483-L627
[responses]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/disaggregation/common/conn.py#L417-L445
[model-split]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/layers/attention/nsa/utils.py#L642-L666
[mooncake-address]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/disaggregation/mooncake/conn.py#L334-L345
[duplicate-argument]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/layers/communicator_nsa_cp.py#L222-L233
[cli-one]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/server_args.py#L4652-L4658
[cli-two]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/server_args.py#L4705-L4711
[constraints]: https://github.com/randgun/sglang/blob/b715cb206f293fe5a2ac93c25ebf92f24b0a1000/python/sglang/srt/server_args.py#L5032-L5046
