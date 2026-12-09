# VEC-TTA: Visual-Evidence-Calibrated Test-Time Adaptation for Compact Multimodal Language Models
## Introduction
This repo contains the source code of paper **VEC-TTA: Visual-Evidence-Calibrated Test-Time Adaptation for Compact Multimodal Language Models**

## Motivation
![framework](./imgs/intro.png)
* Even with the original image present, answer preferences persisting without visual content can outweigh visual evidence near the output, and because this balance varies sharply across individual image--query pairs, visual-evidence calibration should be performed at the instance level.

## Proposed Method

The VEC-TTA consists of three complementary components: 
(1) Query-Conditioned Evidence Elicitation (QEE) constructs query-conditioned pseudo-supervision from the current image--query instance;
(2) Invariant Evidence Consolidation (IEC) fits this supervision while encouraging consistency across weak visual variations; and
(3) Counterfactual Evidence Calibration (CEC) further calibrates the relative support for the same pseudo-target between the associated image and its all-black counterpart.

![framework](./imgs/fram.png)

## Experiment Results
![framework](./imgs/table.png)

## Case Study
![framework](./imgs/qa.png)

## Usage
```shell
cd VEC-TTA
conda create -n VECTTA python=3.10
conda activate VECTTA
pip install -r requirements.txt
bash scripts/run_8gpu.sh benchmark_configs/smolvlm2_2b.json
bash scripts/run_8gpu.sh benchmark_configs/qwen3_vl_2b.json
```