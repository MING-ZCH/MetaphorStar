# Training with MetaphorGRPO

The [main experiments](https://openreview.net/pdf?id=O2ZUx1KvnA#page=5) train Qwen2.5-VL directly on 984 true–false questions from 100 images. MetaphorGRPO uses the standard GRPO objective. The task-specific components are the statement-level supervision, the response template and the two-part reward.

[Training diagram](../assets/MetaphorStar-Fig2.pdf) · [Training prompt](../assets/tables/MetaphorStar-Table04.pdf) · [Hyperparameters](../assets/tables/MetaphorStar-Table18.pdf)

## Run a training job

The training code builds on [EasyR1](https://github.com/hiyouga/EasyR1) and [verl](https://github.com/volcengine/verl). Use a separate Linux GPU environment with compatible versions of CUDA, PyTorch, FlashAttention and vLLM. The training dependencies are in [requirements.txt](requirements.txt).

```bash
git clone https://github.com/MING-ZCH/MetaphorStar.git
cd MetaphorStar/train
conda create --name metaphorstar python=3.10 -y
conda activate metaphorstar
python -m pip install -e .
bash examples/qwen2_5_vl_7b_TFQ_Data_Lite_TFQ_GRPO.sh
```

Each launcher selects a base checkpoint, the prompt template, the reward function and the datasets. The older `TFQ_GRPO` filenames and `TFQ-Data-Lite` and `TFQ-Bench-Lite` release IDs remain compatible with previous commands.

| Model | Launcher | GPUs | Rollout tensor parallelism |
| --- | --- | ---: | ---: |
| [MetaphorStar-3B](https://huggingface.co/MING-ZCH/MetaphorStar-3B) | [3B](examples/qwen2_5_vl_3b_TFQ_Data_Lite_TFQ_GRPO.sh) | 2 | 1 |
| [MetaphorStar-7B](https://huggingface.co/MING-ZCH/MetaphorStar-7B) | [7B](examples/qwen2_5_vl_7b_TFQ_Data_Lite_TFQ_GRPO.sh) | 8 | 1 |
| [MetaphorStar-32B](https://huggingface.co/MING-ZCH/MetaphorStar-32B) | [32B](examples/qwen2_5_vl_32b_TFQ_Data_Lite_TFQ_GRPO.sh) | 8 | 2 |

The default is the corresponding Qwen2.5-VL Instruct model. Set `MODEL_PATH` to use a verified local copy. The [configuration](examples/config.yaml) enables console and Weights & Biases logging. Use console-only logging or set `WANDB_MODE=offline` to keep logs local.

## Training recipe

- One image and one statement form a prompt. The [template](examples/format_prompt/TFQ-GRPO_format.jinja) asks the model to describe the image, interpret it and answer T or F.
- Sample five responses to the same prompt. The [reward](examples/reward_function/TFQ-GRPO_reward.py) gives 0.5 points for the correct answer and 0.5 for the required response format. No LLM judge participates in training.
- Compare rewards within each group to update the policy. The main runs use no supervised warmup and train the vision tower.

| Setting | Value |
| --- | --- |
| Epochs, rollout batch, update batch | 5, 64, 32 |
| Rollout temperature, top-p | 1.0, 0.99 |
| Maximum prompt and response lengths | 5,500 and 2,048 tokens |
| AdamW learning rate, weight decay | 1e-6 with no warmup, 0.01 |
| Gradient norm limit, KL coefficient | 1.0, 0.01 |
| Minimum and maximum image pixels | 262,144 and 4,194,304 |

Use the model launchers with the shared configuration. The launchers override generic dataset and reward defaults. Periodic validation uses MetaphorBench. Report strict item accuracy with the [evaluation scripts](../evaluation/README.md), since a positive training reward alone does not imply a correct item.

[All hyperparameters, Table 18](https://openreview.net/pdf?id=O2ZUx1KvnA#page=22) · [Training strategies](../results/training-strategies.csv) · [Worked example](../assets/MetaphorStar-Fig2.pdf)

## Checkpoint export

For locally produced FSDP shards, point the [merger](scripts/model_merger.py) at a saved actor directory. Use only trusted checkpoints from your training run.

```bash
python scripts/model_merger.py --local_dir checkpoints/easy_r1/qwen2_5_vl_7b_TFQ_Data_Lite_reasoning_grpo/global_step_5/actor
```
