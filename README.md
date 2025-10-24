

# Mitigating Coordinate Prediction Bias from Positional Encoding Failures

This is the **official repository** for the paper:
> **Mitigating Coordinate Prediction Bias from Positional Encoding Failures**

Our work focuses on addressing the **systematic coordinate prediction bias** caused by positional encoding failures in multimodal large language models (MLLMs), and proposes **Vision-PE Shuffle Guidance (VPSG)** to enhance spatial reasoning and coordinate accuracy.

---

## 📦 Installation

Clone this repository and install all dependencies:

```bash
pip install -r requirements.txt

```
> 💡 Recommended: Python 3.10 with CUDA-enabled PyTorch.

---

## 📂 Dataset Preparation

Please download the **ScreenSpot-Pro** dataset and place it in the repository under the following directory:


````
./ScreenSpot-Pro/
├── images/
└── annotations/
    └── merged.json

````

This directory structure is required for the provided inference scripts.

---

## 🚀 Run Inference

We provide a simple bash script for running VPSG inference:

```bash
bash run.sh
```

### Default Parameters in `run.sh`

* `--model_path` : path to your pretrained model
* `--image_path` : path to ScreenSpot-Pro images
* `--test_json` : test annotation file
* `--test_name` : experiment name
* `--seeds` : list of random seeds (default: `15 23 42`)
* `--alpha_digit` : digit token guidance weight (default: `0.55`)
* `--decay` : coefficient decay factor (default: `0.4`)

### Example `run.sh`

```bash
#!/bin/bash
echo "Job started at $(date)"

# Paths
MODEL_PATH="Your Model Path"
IMG_PATH="ScreenSpot-Pro/images"
TEST_JSON="ScreenSpot-Pro/annotations/merged.json"
TEST_NAME="VPSG"

# VPSG parameters
SEEDS="15 23 42"
ALPHA_DIGIT=0.55
DECAY=0.4

CUDA_VISIBLE_DEVICES=0 python main.py \
    --model_path "${MODEL_PATH}" \
    --image_path "${IMG_PATH}" \
    --test_json "${TEST_JSON}" \
    --test_name "${TEST_NAME}" \
    --seeds ${SEEDS} \
    --alpha_digit ${ALPHA_DIGIT} \
    --decay ${DECAY}

echo "Job ended at $(date)"
```

> 📝 You can modify the above bash file to run your own experiments.

---

## 🙏 Acknowledgements

Our implementation builds upon the excellent work:
[https://github.com/Tencent/SelfEvolvingAgent/tree/main/VScan](https://github.com/Tencent/SelfEvolvingAgent/tree/main/VScan)

We sincerely thank the authors for making their code open source.

---

[//]: # (## 📚 Citation)

[//]: # ()
[//]: # (If you find our work useful in your research, please consider citing:)

[//]: # ()
[//]: # (```)

[//]: # (@article{YourPaper2025,)

[//]: # (  title={Mitigating Coordinate Prediction Bias from Positional Encoding Failures},)

[//]: # (  author={Your Name et al.},)

[//]: # (  journal={arXiv preprint arXiv:xxxx.xxxxx},)

[//]: # (  year={2025})

[//]: # (})

[//]: # (```)


