---
title: "HW2. Voice-Controlled IoT Sensing System with Staged Edge AI"
---

# Submission Deadline: 7 January 2027

# Introduction

The goal of this homework is to pair continuous temperature/humidity sensing with a natural-language Voice User Interface (VUI) that runs locally without cloud speech APIs. So far, you have built the individual building blocks of this application:

1. **Data Collection & Cloud Telemetry ([2. Data Collection & Storage](../labs/2-data-collection-storage.md)):** the Raspberry Pi 4 reads temperature and humidity from the DHT-11 sensorand streams measurements to a Redis Cloud database.
2. **On-Device Speech-to-Text ([3. AI-based Voice User Interface: Audio Speech Recognition](../labs/3-asr.md)):** A microphone captures spoken user commands, transcribes them locally with **Moonshine ASR**.
3. **Intent Classification ([4. Intent Classification](../labs/4-training.md)):** Classifies the recognized text into four device-control actions (`enable_cloud`, `disable_cloud`, `increase_interval`, `decrease_interval`) or an out-of-scope class (`unknown`) using a fine-tuned **TinyBERT** model (`huawei-noah/TinyBERT_General_4L_312D`).
4. **Post-Training Quantization ([5-model-quantization.md](../labs/5-model-quantization.md)):** ONNX Runtime quantization reduces model footprint and CPU execution latency on the ARM Cortex-A72 processor of the Raspberry Pi 4.

Even when quantized, running a full Transformer encoder for every spoken utterance wastes compute and energy on irrelevant speech. A standard pattern on resource-constrained hardware is **staged inference**: a tiny, ultra-fast **gatekeeper** model inspects every incoming transcript first and decides whether the utterance is likely to be a supported command or `other`. Only utterances whose predicted probability of being supported exceeds a confidence threshold $\tau$ are passed to the heavier TinyBERT **intent classifier**.

In this homework, you will:

1. Train, evaluate, and export a lightweight 1D-CNN gatekeeper network to ONNX.
2. Analyze the operator and memory bottlenecks of both models (`gatekeeper.onnx` and `intent_classifier.onnx`) to select optimal quantization configurations to minimize storage size and Raspberry Pi 4 CPU latency.
3. Benchmark the quantized models on the Raspberry Pi 4.
4. Evaluate the end-to-end latency-versus-accuracy Pareto frontier of staged inference.
5. Integrate the staged AI pipeline with the sensing loop to build a complete voice-controlled temperature/humidity monitor on the Raspberry Pi 4.

# Cascaded Inference Architecture

## 1. AI Pipeline Overview

Instead of invoking the TinyBERT model unconditionally on every Moonshine transcript, the staged pipeline inserts a binary gatekeeper in front of the intent classifier:

```text
Recognized text (Moonshine ASR)
        │
        ▼
    Tokenizer
        │
        ▼
┌───────────────────────────────┐
│   Gatekeeper (1D-CNN, ONNX)   │
│   Outputs logits [z_0, z_1]   │
└───────────────┬───────────────┘
                │
                ▼
      p_supp = softmax(z)[1]
                │
        ┌───────┴───────┐
        │               │
  p_supp < τ      p_supp >= τ
        │               │
        ▼               ▼
 Return "unknown"  ┌──────────────────────────┐
 (Early Exit)      │ Intent Classifier (ONNX) │
                   │ 5-class TinyBERT         │
                   └────────────┬─────────────┘
                                │
                                ▼
                    Return predicted intent

```

For each utterance $x$, the gatekeeper outputs two logits $z = [z_{\text{other}}, z_{\text{supported}}]$. Applying the softmax function yields the probability that $x$ belongs to one of the four supported device actions:

$$p_{\text{supp}}(x) = \frac{\exp(z_{\text{supported}})}{\exp(z_{\text{other}}) + \exp(z_{\text{supported}})}.$$

The routing policy controlled by the scalar threshold $\tau \in (0, 1)$ is:

$$\hat{y}(x) = \begin{cases} \texttt{unknown}, & \text{if } p_{\text{supp}}(x) < \tau, \\ \text{IntentClassifier}(x), & \text{if } p_{\text{supp}}(x) \ge \tau. \end{cases}$$

## 2. Analytical Latency Model

Let $L_{\text{gate}}$ denote the median inference latency of the quantized gatekeeper, $L_{\text{clf}}$ denote the median inference latency of the quantized intent classifier, and $r(\tau) \in [0, 1]$ denote the **escalation rate** (the fraction of test utterances for which $p_{\text{supp}}(x) \ge \tau$). The expected end-to-end model inference latency per utterance is

$$L_{\text{e2e}}(\tau) = L_{\text{gate}} + r(\tau) \cdot L_{\text{clf}}.$$

Tuning $\tau$ exposes a direct systems tradeoff:

* **Lowering $\tau$** increases gatekeeper recall on supported commands (fewer false rejections), but escalates more `unknown` utterances to the intent classifier, increasing $r(\tau)$ and average latency.
* **Raising $\tau$** aggressively filters out non-commands at the gatekeeper, reducing $r(\tau)$ and average latency, at the risk of prematurely rejecting valid commands.

# Starter Files & Dataset

Download the [starter archive](../assets/downloads/hw2.zip).

The package provides:

* `gatekeeper_train.jsonl`: 800 balanced training utterances labeled `"supported"` or `"other"`.
* `gatekeeper_test.jsonl`: 200 balanced evaluation utterances labeled `"supported"` or `"other"` using unseen phrasing templates and realistic ASR noise.
* `gatekeeper_test_e2e.jsonl`: the same 200 evaluation utterances annotated with their ground-truth 5-class `fine_intent` (`enable_cloud`, `disable_cloud`, `increase_interval`, `decrease_interval`, `unknown`) for end-to-end cascaded evaluation.

* `HW2-Gatekeeper-Training.ipynb`: starter training notebook containing suggested training hyperparameters and the definition of `TinyGatekeeperNet`, a lightweight 1D-CNN initialized with frozen static token embeddings from `huawei-noah/TinyBERT_General_4L_312D` followed by a trainable projection, `Conv1d` layer, and an MLP classification head.
* `profile_onnx_runtime.py`: Raspberry Pi 4 benchmarking utility from [5. Model Quantization](../labs/5-model-quantization.md) lab.
* `HW2_GroupN.tex`: LaTeX report template. Rename it using your group number before filling it in.

You will also reuse your fine-tuned FP32 `intent_classifier.onnx`, `tokenizer.json`, and `labels.json` generated in [4. Intent Classification](../labs/4-training.md).

:::{.callout-warning}
Do not modify the `TinyGatekeeperNet` architecture.
:::

# Exercises

Complete these tasks in order. Training & accuracy evaluations must run on Deepnote, while all storage, RAM, and median latency measurements must be collected on the **Raspberry Pi 4** using `profile_onnx_runtime.py` with `--repeat 100`.

## 1. Train, Evaluate, and Export the Gatekeeper Network (2.0 points)

Complete `HW2-Gatekeeper-Training.ipynb` using the provided `TinyGatekeeperNet`:

1. Implement the PyTorch dataset loader, training loop, and test-set evaluation loop over `gatekeeper_train.jsonl` and `gatekeeper_test.jsonl`.
2. Export the trained model to `results/gatekeeper_fp32.onnx` and verify that the ONNX Runtime FP32 test accuracy matches the PyTorch test accuracy.
3. Profile `results/gatekeeper_fp32.onnx` on the Raspberry Pi 4.
4. Record the training/test accuracy and Raspberry Pi 4 profiling metrics in Table 1 of your report.

## 2. Gatekeeper Quantization (1.0 point)

Inspect the ONNX graph of `results/gatekeeper_fp32.onnx` (for example using `onnx.load` to list operator types and parameter tensor sizes, or [Netron](https://netron.app/)) and evaluate the post-training quantization (PTQ) strategies (`4-bit`, `Dynamic 8-bit`, and `Static 8-bit`):

1. In `HW2-Gatekeeper-Training.ipynb`, implement the three PTQ strategies and benchmark the quantized models on the Raspberry Pi 4 alongside the original FP32 model.
2. Identify which quantization strategy makes the most sense to minimize **both** storage size and Raspberry Pi 4 inference latency for the gatekeeper network.
3. In your report, complete Table 2 and explain why your chosen scheme outperforms the others on this specific architecture (consider the breakdown of the different layers and ONNX operators).

::: {.callout-warning title="Convert to ONNX opset 21 before 4-bit quantization"}

For the 4-bit quantization, load the ONNX model and convert it to opset 21 first. The 4-bit workflow does not support the opset 17 used in the training notebook. Use the following conversion code:

```python
model = onnx.load(onnx_model_path)
model = onnx.version_converter.convert_version(model, 21)
```

Then, pass the converted `model` to the 4-bit quantizer.
:::

## 3. Intent Classifier Quantization (1.0 points)

The goal of this exercise is to produce the **smallest and fastest** quantized intent classifier (prioritizing **storage size first, then median latency**).

1. Identify the quantization approach to achieve this optimization goal.
1. Implement the quantization pipeline in a notebook named `HW2-Intent-Quantization.ipynb` to export `results/intent_classifier_opt.onnx`.
1. Profile `results/intent_classifier_opt.onnx` on the Raspberry Pi 4 and compare it against the [5. Model Quantization](../labs/5-model-quantization.md) baselines (FP32, 4-bit, Dynamic 8-bit, Static 8-bit).

:::{.callout-hint}
Check which operators are supported by each quantization scheme in ONNX. Then, inspect the ONNX operators in `intent_classifier.onnx` and determine which operators dominate storage size and which operators dominate CPU compute latency. Consider applying **per-operator mixed-bitwidth quantization** (quantizing different operator types in sequential passes).
:::

1. In your report, complete Table 3 and justify your quantization pipeline design by identifying the size-bottleneck layers, the latency-bottleneck layers, and the bitwidth assigned to each.

## 4. End-to-End Cascaded Threshold Exploration (1.0 points)

Create a Deepnote notebook `HW2-E2E.ipynb` to evaluate staged inference with the optimal quantized gatekeeper (`results/gatekeeper_opt.onnx`) and the optimal quantized intent classifier (`results/intent_classifier_opt.onnx`).

1. Evaluate the staged pipeline on `gatekeeper_test_e2e.jsonl` across the following eight confidence thresholds:

$$\tau \in \{0.05,\; 0.15,\; 0.25,\; 0.40,\; 0.50,\; 0.65,\; 0.80,\; 0.95\}.$$

1. For each threshold $\tau$, compute:

   * **Escalation Rate $r(\tau)$ (%)**: percentage of test utterances forwarded to `intent_classifier_opt.onnx`.
   * **Gatekeeper Recall on Supported Commands (%)**: percentage of truly supported utterances (`fine_intent != "unknown"`) with $p_{\text{supp}}(x) \ge \tau$.
   * **End-to-End 5-Class Accuracy (%)**: overall accuracy of the cascaded system across all 200 utterances in `test_e2e.jsonl`.
   * **False Action Rate (%)**: percentage of truly `unknown` utterances that are misclassified as one of the four active device commands.
   * **Estimated End-to-End Latency (ms)**: computed using your Raspberry Pi 4 measured median latencies $L_{\text{gate}} + r(\tau) \cdot L_{\text{clf}}$.

1. Complete Table 4 in your report, plot the **End-to-End Accuracy vs. Estimated Latency** tradeoff curve, and recommend an operating threshold $\tau^*$ for an interactive smart-home voice controller, justifying your choice.

## 5. Data Collection Application with AI-based VUI (1.0 point)

Integrate your staged intent-classification pipeline into the Raspberry Pi 4 temperature/humidity monitoring application from [2. Data Collection & Storage](../labs/2-data-collection-storage.md) in a standalone Python script named `voice_monitor.py`.

### Software Architecture & Components

Your script must combine four components:

1. **Shared Global State (`cloud_enabled`, `sampling_interval`):**
   * Two global variables shared between the Moonshine callback and the main sensor loop:
     * `cloud_enabled = True` (`bool`): controls whether sensor readings are pushed to Redis Cloud.
     * `sampling_interval = 2.0` (`float`): delay in seconds between sensor reads, clamped strictly to $[1.0, 5.0]$ seconds.

2. **Staged Intent Classification Engine (`Tokenizer` + ONNX Runtime Sessions):**
   * Loads `tokenizer.json`, `labels.json`, `results/gatekeeper_opt.onnx`, and `results/intent_classifier_opt.onnx` once at startup using `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` (excluding model initialization overhead from per-command inference latency).
   * Given a non-empty transcript:
     1. Tokenizes the text into NumPy `input_ids` and `attention_mask` arrays.
     2. Runs the gatekeeper model and computes $p_{\text{supp}} = \text{softmax}(z)[1]$.
     3. **Early Exit ($p_{\text{supp}} < \tau^*$):** Immediately classifies the utterance as `unknown` without invoking the intent classifier.
     4. **Escalation ($p_{\text{supp}} \ge \tau^*$):** Runs the intent classifier to predict the intent.

3. **Moonshine ASR Listener & Command Callback (`on_line`):**
   * Starts the Moonshine `MicTranscriber` listener in the background before entering the main loop.
   * Inside the transcript-completion callback:
     * Calls the staged intent classification engine on the recognized text.
     * Updates the global state variables (`global cloud_enabled, sampling_interval`) according to the predicted intent.

4. **Main Sensor Acquisition & Cloud Telemetry Loop (`while True`):**
   * Initializes the DHT-11 sensor and opens a `redis.Redis` client connection to your Redis Cloud database.
   * Runs a continuous `while True` loop in the main body of the script:
     * Reads `temperature` ($^\circ\text{C}$) and `humidity` ($\%\text{RH}$).
     * Prints every valid sample to standard output using the format *`YYYY-MM-DD HH:MM:SS.ffffff - {mac_address}:temperature = {T}` and `humidity = {H}`*.
     * Checks the global `cloud_enabled` flag: when `True`, pushes `(timestamp_ms, value)` to `{mac_address}:temperature` and `{mac_address}:humidity` via `redis_client.ts().add(...)`; when `False`, skips the Redis upload and prints that cloud telemetry is off.
     * Sleeps for `sampling_interval` seconds before the next measurement cycle.

### Command Execution Logic

Inside the Moonshine callback, the dispatcher must execute the following deterministic state transitions (enforcing `MIN_INTERVAL = 1.0` s and `MAX_INTERVAL = 5.0` s regardless of how many commands are issued):

| Predicted Intent | State Transition & Action | Boundary / Idempotency Behavior |
| --- | --- | --- |
| `enable_cloud` | Set `cloud_enabled = True`. Resume pushing DHT-11 samples to Redis on subsequent cycles. | If `cloud_enabled` is already `True`, keep it `True` (no-op) and print confirmation. |
| `disable_cloud` | Set `cloud_enabled = False`. Halt Redis uploads while continuing local DHT-11 readings and console printing. | If `cloud_enabled` is already `False`, keep it `False` (no-op) and print confirmation. |
| `increase_interval` | Update `sampling_interval = min(5.0, sampling_interval + 1.0)`. | Clamped at `5.0` s; if already `5.0` s, keep `5.0` s and print that the maximum interval has been reached. |
| `decrease_interval` | Update `sampling_interval = max(1.0, sampling_interval - 1.0)`. | Clamped at `1.0` s; if already `1.0` s, keep `1.0` s and print that the minimum interval has been reached. |
| `unknown` | Do not modify `cloud_enabled` or `sampling_interval`. | Print that no device action was executed and continue listening. |

### Configurable CLI arguments

* Provide CLI arguments `--threshold` (defaulting to 0.5), `--model-dir` (defaulting to `results`), and `--interval` (defaulting to `2.0`) via `argparse`.

# Report

Complete the Latex report template provided in the starter kit. (included in the starter archive). Fill in all requested tables and discussions. Compile the completed template to `HW2_GroupN.pdf` (replacing `N` with your group number).

# Deliverables

Submit a zip archive named `HW2_GroupN.zip` (replace `N` with your group number, for example `HW2_Group1.zip`) containing:

1) `HW2_GroupN.pdf` — your compiled report containing Tables 1–4 and concise technical answers to all analysis questions.
2) `HW2-Gatekeeper-Training.ipynb` — your notebook implementing gatekeeper training, FP32 ONNX export, and gatekeeper PTQ (Exercises 1 & 2, **3.0 points**).
3) `HW2-Intent-Quantization.ipynb` — your notebook implementing quantization for `intent_classifier_opt.onnx` (Exercise 3, **1.0 point**).
4) `HW2-E2E.ipynb` — your notebook evaluating the staged pipeline across all confidence thresholds $\tau$ (Exercise 4, **1.0 point**).
5) `voice_monitor.py` — your completed Raspberry Pi 4 temperature/humidity monitoring script with the staged AI voice user interface (Exercise 5, **1.0 point**).

Points for each exercise are awarded only when the submitted code runs cleanly without errors and the corresponding table and technical justification are completed in `HW2_GroupN.pdf`.
