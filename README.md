# MERN Coder Fine-Tuning (Qwen2.5-Coder-3B-Instruct)

Fine-tunes `unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit` on a MERN stack dataset using QLoRA on a Google Colab **T4 GPU**, exports to `q4_k_m` GGUF, and pushes to Hugging Face Hub.

## Google Colab 3-Step Quickstart

Select **Runtime → Change runtime type → T4 GPU**, then run these 3 cells:

### 1. Clone this repository and install dependencies
```bash
!git clone <YOUR_REPO_URL>
%cd my-coder-train
!pip install -q -r requirements.txt
```

### 2. Set your Hugging Face credentials
```python
import os

os.environ["HF_TOKEN"] = "hf_your_write_token_here"
os.environ["HF_REPO"] = "your-username/qwen2.5-coder-3b-mern-gguf"
```

### 3. Run the fine-tuning and GGUF upload script
```bash
!python train.py
```
