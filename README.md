# oplus-causal-training

面向移动端低延迟实时人声 / 伴奏双轨分离（Causal 2-Stem Separation）的独立算法研究、端侧流式架构演进与封口模型归档仓库。

本项目围绕 **48 kHz 立体声、零前瞻（0-lookahead）、85.33 ms/块** 的实时 CPU 流式分轨约束，系统探索了冻结因果底座（1.205M 参数）之上的频带注意力与全分辨率复数双源混合头（Head）、有限前瞻（512 ms）、逐字歌词软先验（Lyric Soft-Prior）、高频救援滚降及短时分带正交双源投影护盾等路线，并完整记录了每条路线的正向收益与负向证伪结论。

> **封口发行版已发布**：[`v5.3c-causal-closeout`](https://github.com/syh0119/oplus-causal-training/releases/tag/v5.3c-causal-closeout)（包含开箱即用的 8.0 MB Opset-13 流式 ONNX 模型 `model.onnx`、部署清单 `manifest.json` 与 PyTorch EMA 权重 `band_head_v53c_ortho_vleak_360_ema.pt`）。

---

## 核心特性（V5.3c 封口版）

| 项目 | 规格说明 |
|---|---|
| 任务语义 | 2-Stem 实时分离（`vocals` + `background` 能量守恒双轨，兼容 4-stem 槽位输出求和） |
| 采样率 / 声道 | `48,000 Hz` / 立体声（Stereo, 2 ch） |
| STFT 契约 | `N_FFT = 2048`，`hop = 512`（10.67 ms/帧），对称 Hamming 窗，保留 `0..1023` 频点（丢弃 Nyquist 1024） |
| 流式块大小 | `8 frames / run`（`4096 samples = 85.33 ms / block`），**严格 0 帧未来前瞻（Causal）** |
| 模型架构 | 冻结 TFC-TDF 因果底座（`1,205,192` 参数）+ V5.3 全分辨率 1024-bin 复数双源混合头（`677,822` 参数），合计 **`1,883,014` 参数** |
| ONNX 体积与算子 | `8,003,670 B`（约 `7.63 MiB` / `8.0 MB`），Opset-13，30 输入 / 30 输出显式循环状态张量 |
| 实测推理速度 | 桌面 CPU 2 线程：`8.58 ms / block`（`RTF = 0.101`）；桌面单线程：`19.59 ms` 中位（`RTF = 0.230`）；移动端 CPU 可实时流式运行 |
| 数值一致性 | ONNX vs PyTorch 6 块连续流式误差 `max_y_err = 1.67e-6`，`max_state_err = 1.81e-4` |

---

## 网络架构总览

V5.3c 在冻结的 1.205M 因果 TFC-TDF 底座之上，挂载了一套 **全分辨率复数双源混合头（`FullResComplexMixBandHead_V53`）**：

```text
Stereo Mix STFT [1, 8, 4, 1024]  (L_re, L_im, R_re, R_im)
        │
        ├──► Frozen Causal TFC-TDF Base (1.205M params, 28 conv/state buffers)
        │         └──► Base outputs: v0 (vocals), b0 (background) [1, 8, 4, 1024]
        │
        └──► FullResComplexMixBandHead_V53 (677.8k params, 1 GRU state [1, 14, 96])
                  ├──► 14-Band Frequency Pooling + 2-Layer Cross-Band Self-Attention (d=96)
                  ├──► Causal Per-Band GRU (hidden=96, 0-lookahead)
                  ├──► Full-Resolution 1024-bin Fusion (Conv1d over freq, c_full=24)
                  └──► Bounded Dual-Source Complex Mixer:
                         • d_v_real  : 人声基底实部增益/削减修正
                         • d_v_cplx  : 人声复数相位与残差微调
                         • d_b_rescue: 背景基底向人声的弱唱救援通路（6 kHz 以上余弦滚降至 0，切断高频串音）
                         • Conservation: b_out = mix - v_out（保证重构严格守恒）
```

### 为什么选择 `V5.3c` 作为 CPU 因果线封口版？
在 404 例分组聚合（先按父录音、再按歌手聚合，杜绝同曲重复刷分）开发集基准中，我们完整勾勒出了冻结 1.2M 底座下纯声学 Head 的帕累托前沿：
- **`V5.3b`** 获得了最高的综合分（`Raw 65.3132 / Host 61.9302`）和最强的纯器乐压制（`-63.63 dB`），但在真实多轨弱唱宿主门上回退了 4 项硬门（`[18]/[36]/[38]/[48]` 翻红，硬门跌至 `70/22/8`），且低频 B1 宿主极性检查失败（`B1_host_pol = False`）。
- **`V5.3c`** 通过引入单变量改进——**短时分带正交双源投影护盾（16 帧 / 170.7 ms 短窗 × 2×2 正交最小二乘投影 + B1 极性保护）**，在不增加任何推理参数或延迟的前提下：
  - 将全部 4 项回退硬门一次性拉回 PASS（**`70 -> 74 PASS`**，追平历史稳态基线 `V4.24`）；
  - 修复 `B1` 低频宿主极性异常（`False -> True`）；
  - 相比 `V4.24`，仍保持更低的纯器乐泄漏（`-62.44 vs -61.05 dB`）、更干净的冷启动首 250 ms（`-56.95 vs -55.59 dB`）、更低的古筝/二胡串音，以及更高的弱唱 `±1 dB` 命中率（`29/26` vs `27/24`）。

---

## 404 例官方分组聚合评测对比

> 所有指标均在统一 404 有效例开发集、关闭 TF32（`TF32=False`）、同源抽样指纹（`360/360` 严格一致）下评测，按父录音 → 歌手两级聚合。

| 指标（官方分组聚合口径） | V4.24 (历史基线) | V5.1-A (512ms前瞻) | V5.2-A LP-G (歌词软先验) | V5.3 (复数头初版) | V5.3b (高频滚降) | **V5.3c (封口版)** | 方向 / 门限 |
|---|---:|---:|---:|---:|---:|---:|---|
| `raw_score` | 64.3514 | 63.9605 | 65.2272* | 64.7733 | **65.3132** | 64.2788 | 越高越好 |
| `host_score` | 61.3028 | 61.1295 | 62.6856* | 61.2274 | **61.9302** | 61.1795 | 越高越好 |
| 100 项硬门 (`PASS / FAIL / NA`) | **74 / 18 / 8** | 74 / 18 / 8 | 72 / 20 / 8 | 72 / 20 / 8 | 70 / 22 / 8 | **74 / 18 / 8** | PASS 越多越好 |
| `[00]` 主端点 gain_error raw (diag) | 0.4609 (F) | 0.4498 (F) | 0.6361 (P) | 0.4965 (F) | **0.5549 (P)** | **0.5335 (P)** | `>= 0.50` |
| `[18]` weak hf_ref_error 2–6k raw | -0.2354 (F) | -0.2196 (F) | -0.3884 (F) | -0.1973 (P) | -0.2182 (F) | **-0.1931 (P)** | `>= -0.20` |
| `[22]` weak hf_sir 6–12k raw | 0.0365 (P) | - | -0.414 (F) | -0.2654 (F) | **0.2734 (P)** | **0.1787 (P)** | `>= 0.0` |
| `[36]` weak 伴奏 SIR host vs A | **-0.0379 (P)** | - | +0.4681 (P) | -0.3762 (F) | -0.3492 (F) | **-0.1797 (P)** | `>= -0.20` |
| `[38]` weak 人声 SI-SDR host vs A | **-0.1657 (P)** | -0.1809 (P) | -0.1516 (P) | -0.1965 (P) | -0.2174 (F) | **-0.1744 (P)** | `>= -0.20` |
| `[39]` weak ref_error host vs A | **-0.1940 (P)** | -0.1982 (P) | -0.2509 (F) | -0.2375 (F) | -0.2365 (F) | -0.2087 (F) | `>= -0.20` |
| `[48]` weak hf_ref_error 2–6k host | **-0.1557 (P)** | - | -0.324 (F) | -0.1853 (P) | -0.2021 (F) | **-0.1774 (P)** | `>= -0.20` |
| `[12]/[42]` 弱唱 `±1 dB` 命中 (raw/host) | 27 / 24 | - | 30 / 29 | 28 / 26 | **29 / 26** | **29 / 26** | `/ 64` |
| `B1` 低频宿主极性一致 (`polarity_positive`) | **True** | - | - | False | False | **True** | `True` |
| 纯器乐泄漏中位 raw / host (dB) | -48.00 / -61.05 | - | - | -49.71 / -63.55 | **-49.98 / -63.63** | -49.19 / -62.44 | 越低越干净 |
| 冷启动首 250ms 泄漏 raw / host (dB) | -47.96 / -55.59 | - | - | -51.38 / -57.53 | **-51.87 / -57.75** | -50.42 / -56.95 | 越低越干净 |
| 古筝 `dev::96` 泄漏 raw / host (dB) | -16.77 / -16.86 | ~-17 | -16.10 (假词恶化) | -17.23 / -17.80 | **-17.29 / -17.88** | -17.00 / -17.52 | 越低越干净 |
| 二胡 `intro::175` 250ms raw / host (dB) | -32.42 / -34.31 | - | - | -33.44 / -35.66 | **-33.46 / -35.68** | -33.04 / -35.19 | 越低越干净 |

*\*注：`V5.2-A LP-G` 经同占空比零重训置乱对照证实，约 89% 的提分来自恒定正向增益偏置而非歌词时间轴信息，且假词时纯器乐（笙/古筝/笛子）最坏恶化 `+4.0 ~ +5.8 dB`，已正式归档止损。*

### 坦诚的已知局限（为什么在此封口）
1. **底座容量天花板**：冻结的 1.2M 因果底座在 0-lookahead 约束下，对高能量民族弦乐/弹拨乐（如古筝 `dev::96` 约 `-17.5 dB`）及极弱唱（被底座吞没至 `-40 dB` 的人声）已触及物理辨识上限；
2. **弱唱与净度的窄帕累托拉锯**：`V5.3b` 与 `V5.3c` 证明，在冻结底座上继续微调 Head 损失，只能在 `raw 64.3–65.3` / `PASS 70–74` 区间内左右腾挪，无法同时突破真多轨 P10（`-2.92 dB` vs 门限 `-0.30 dB`）与弱唱命中率；
3. 因此，**CPU 0-lookahead 因果 Head 调参路线于 `V5.3c` 正式封口**，不再消耗算力内卷。

---

## 研发演进脉络

完整的分阶段实验记录、失败根因拆解与机制消融详见：[docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md)。

1. **Stage-1 / D1–D4 弱唱尾段课程**：建立 48 kHz 流式 STFT 工程链路、数据集去重与 100 项双链路评测门禁，探索弱唱能量均衡。
2. **Stage-2 `V4.2 -> V4.24` 冻结底座 Head 演进**：收敛高频 2–6 kHz / 6–12 kHz 参考误差分母与 PCGrad 冲突，确立纯声学稳态基线 `V4.24`（`64.35 / 61.30`, `74/18/8`）。
3. **`V5.0 -> V5.1` 有限前瞻探索（512 ms）**：定位并修复「双零初始化死锁（Double-Zero Init Deadlock）」，实测证明在冻结 1.2M 底座上付出 `512 ms` 未来前瞻仅换来 `+0.03 raw / +0.06 host` 且无法解决古筝串音，果断止损。
4. **`V5.2-A` 歌词软先验（`LP-G / LP-GR / Placebo`）**：通过同占空比置乱配对实验 + Bootstrap 95% CI 证伪了微小旁路歌词门控的时间轴独立贡献，同时发现假词泄漏风险，归档结案。
5. **`V5.3 -> V5.3b -> V5.3c` 全分辨率复数双源头**：
   - `V5.3`：升级 1024-bin 全分辨率复数双源头，显著拉低纯器乐与冷启动泄漏；
   - `V5.3b`：引入 `6 kHz` 以上 `b_rescue` 余弦滚降，拉正 `[22]` 高频 SIR 并创下最高综合分（`65.31 / 61.93`），同时通过机制消融定位了 `act_floor` 反向识别缺陷；
   - `V5.3c`：引入 16 帧短时分带正交双源投影护盾，单变量拉回 4 项宿主页硬门与 `B1` 极性一致，达成最终可部署平衡点并封口打包。

---

## 流式推理快速上手（ONNXRuntime）

从 [Releases](https://github.com/syh0119/oplus-causal-training/releases) 下载 `model.onnx` 与 `manifest.json` 后，可直接按以下契约执行流式推理：

- **输入 `input_1`**：`[1, 8, 4, 1024]`（`float32`），表示连续 8 帧 STFT 复数谱，通道顺序为 `[L_real, L_imag, R_real, R_imag]`，频点 `0..1023`。
- **输入 `input_2 .. input_30`**：29 个显式循环状态张量（形状见 `manifest.json` 的 `io_shapes`），首块全零初始化，后续每块将上一块输出的 `Identity_1 .. Identity_29` 回填。
- **输出 `Identity`**：`[1, 8, 16, 1024]`（`float32`），4 个逻辑槽位 × 4 复数通道：
  - `[:, :, 0:4, :]`：`vocals`（人声）
  - `[:, :, 4:8, :] + [:, :, 8:12, :] + [:, :, 12:16, :]`：`background`（伴奏；`semantic_mode = 2stem_sum_bg`）

```python
import json, numpy as np, onnxruntime as ort

manifest = json.load(open("manifest.json", "r", encoding="utf-8"))
sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])

# 1. 初始化 29 个流式状态
states = {
    name: np.zeros(manifest["io_shapes"][name], dtype=np.float32)
    for name in manifest["input_names"][1:]
}

# 2. 逐块推理（每块 8 帧 = 85.33 ms @ 48 kHz, hop=512）
def step(stft_block: np.ndarray):
    # stft_block: float32 [1, 8, 4, 1024]
    feed = {manifest["input_names"][0]: stft_block, **states}
    outs = sess.run(manifest["output_names"], feed)
    for in_name, out_tensor in zip(manifest["input_names"][1:], outs[1:]):
        states[in_name] = out_tensor
    y = outs[0]  # [1, 8, 16, 1024]
    vocals = y[:, :, 0:4, :]
    background = y[:, :, 4:8, :] + y[:, :, 8:12, :] + y[:, :, 12:16, :]
    return vocals, background
```

---

## 下一阶段路线图：旗舰 NPU 静态短窗���清分支（<= 1 s）

`V5.3c` 封口后，后续高音质研发将转向 **旗舰移动端 NPU 静态短窗路线**：
- **延迟预算**：`<= 1.0 s` 滑动重叠窗（允许块内双向时频注意力，彻底打破 0-lookahead 物理上限）；
- **算子亲和性**：摒弃 CPU-only 递归 GRU 状态图，采用静态 Shape 的 `Conv2d` / `Band-Split` / 轻量 `Transformer` 块，适配 QNN / HTP FP16 & W8A16 推理；
- **定位分工**：`V5.3c` 作为全机型零依赖的**通用分轨（CPU 极速）**底座长期保留；NPU 分支作为旗舰机**超清分轨**独立演进。

---

## License & 说明

- 本仓库仅包含研究文档、架构说明与经独立微调训练的封口模型发行物，**不包含任何受版权保护的原始音频数据集**。
- 如引用或复用本仓库的评测方法与封口权重，请注明来源 `syh0119/oplus-causal-training`。
