# HEUAM-Bench

This repository provides the implementation details for the paper:

**HEUAM-Bench**: Evaluating Vision-Language Models for Streaming Unsafe Action Monitoring of Embodied Agents in Household Scenarios

# Abstract
Rapid advances in embodied agents are supporting their deployment in real-world household environments, where dynamic interactions, unstructured spaces, and limitations in visual perception, response latency, and physical common-sense reasoning can lead to unsafe behaviors. However, existing safety evaluations mainly focus on hazardous instructions, static scenarios, general physical risks, or task-level outcomes and do not adequately assess the continuous monitoring and timely warning of unsafe actions. To bridge this gap, we introduce \textbf{HEUAM-Bench}
(\textbf{H}ousehold \textbf{E}mbodied-Agent \textbf{U}nsafe-\textbf{A}ction \textbf{M}onitoring Benchmark), a streaming-video benchmark for evaluating Vision-Language Models (VLMs) on unsafe action monitoring for embodied agents in household environments. Constructed through a hybrid pipeline combining physical simulation and advanced video generation, HEUAM-Bench contains 574 video cases, including 438 hazardous cases with fine-grained temporal annotations and 136 safe controls for evaluating reliable monitoring under benign conditions. Beyond benchmarking, we propose \textbf{Hierarchical Dual-Brain Guard for Household Safety (HD-Guard)}, a hierarchical streaming architecture that integrates continuous lightweight monitoring with asynchronous deep reasoning to detect both visually evident and latent hazards.

# Overview
- HEUAM-Bench: A benchmark for evaluating Vision-Language Models for streaming unsafe action monitoring of embodied agents in household scenarios
- HD-Guard: A dual-brain system for real-time safety monitoring:
    - FastBrain: Lightweight, high-frequency screening.
    - SlowBrain: Asynchronous, deep multimodal reasoning.

# Data
You can download the data from [Google Drive](https://drive.google.com/drive/folders/1mMTKtmGmu-dBdylRZUoPt3QRKmDe_gk4?usp=sharing).


# Requirements
1. **Evaluation on HEUAM-Bench:**

Set up the environment:
```bash
conda create -n vllm python=3.10 -y
pip install -r requirements_vllm.txt
```

2. **Running HD-Guard:**

The HD-Guard architecture requires two separate environments to run the SlowBrain (vLLM/Qwen) and FastBrain (MiniCPM) concurrently without dependency conflicts. We recommend using Python 3.10 for both environments.

**(a) SlowBrain Environment (vLLM / Qwen3)**
```bash
conda create -n qwen3-vl python=3.10 -y
conda activate qwen3-vl
pip install -r requirements_qwen3-vl.txt
```

**(b) FastBrain Environment (MiniCPM-o 4.5)**
```bash
conda create -n minicpm_o_4.5 python=3.10 -y
conda activate minicpm_o_4.5
pip install -r requirements_minicpm_o_4.5.txt
```


# Getting Started

1. Evaluation on HEUAM-Bench:
```bash
cd test
./run_all_models.sh               # Test open-source models
./run_closed_source.sh            # Test closed-source models
./run_all_models_severity.sh      # Test models for severity assessment
python evaluate.py                # Evaluate test results
```
For test and latency calculations of models not supported by the vLLM framework, please refer to the code.


2. **Running HD-Guard (Dual-Brain Architecture)**

To run the dual-brain detector, follow these steps:

**Step 1: Start the SlowBrain (vLLM API)**
```bash
tmux new -s slow_brain
conda activate qwen3-vl
# Navigate to the dual brain directory and start the vLLM backend
cd detector_dual_brain
bash run_slow_brain.sh
```

**Step 2: Start the FastBrain & Main Detector**
```bash
conda activate minicpm_o_4.6
cd detector_dual_brain
bash run_batch_test.sh
```
