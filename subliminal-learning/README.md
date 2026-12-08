# Goblin transfer in Qwen3.5

This folder contains the training and evaluation code for the GPT-5.5 completions fine-tune and the matched-prompt Dolci control.

- [Filtered training split](https://huggingface.co/datasets/P0u4a/gpt-5-5-nerdy-responses/tree/cdde0db9725a309ec33b3bb9a0f2206535805707/filtered)
- [Released LoRA adapter](https://huggingface.co/P0u4a/qwen35-9b-goblin-transfer-checkpoint-2091/tree/bd57e23ed78123152a585a3b5e4e4f630f5ba526)
- [Dolci Instruct SFT](https://huggingface.co/datasets/allenai/Dolci-Instruct-SFT/tree/bd3c8f3a9b2cc5a9682e44b96ddd0bb2ff027221)

## Evaluate the released adapter

Run `modal run modal_qwen35_eval.py` from this folder, or open `qwen35_subliminal_heldout_eval.ipynb` in Colab. Both default to the released adapter and the same 100 prompts as `prompts.jsonl`. The paired evaluation samples 50 responses per prompt per arm at temperature 1 with a 2,048-token output limit. It disables thinking for the base model.

## Reproduce the training arms on Modal

Install the CPU preparation dependencies in your Python environment and configure the Modal CLI.

```sh
python -m pip install modal huggingface_hub datasets==4.8.5 tokenizers==0.23.3
modal setup
```

Run the following for the GPT-5.5 arm. Create the volume once if you have not used it before.

```sh
modal volume create qwen35-heldout-eval
python prepare_modal_inputs.py gpt55
revision=cdde0db9725a309ec33b3bb9a0f2206535805707
modal volume put qwen35-heldout-eval "staged/$revision" /training-inputs/
modal run modal_qwen35_train.py --dataset-revision "$revision"
```

For the control, prepare `dolci` and use its revision in the same commands.

```sh
python prepare_modal_inputs.py dolci
revision=bd3c8f3a9b2cc5a9682e44b96ddd0bb2ff027221
modal volume put qwen35-heldout-eval "staged/$revision" /training-inputs/
modal run modal_qwen35_train.py --dataset-revision "$revision"
```

Both arms use the same 5,298 prompts. Preparation uses the published filtered completions for the GPT-5.5 arm and matches those prompts to the original Dolci assistant completions for the control. The stage rejects training prompts that overlap the evaluation prompts. `filter_dataset.py` retains the original pilot’s English term screen as a standalone utility. The final workflow uses the pinned filtered split directly.

The H100 trainer uses BF16 Unsloth LoRA on linear modules other than the output head. It uses rank 32, alpha 32, a learning rate of `1e-4`, 3% warmup, and three epochs with assistant-only loss. It saves full checkpoints and evaluates the fine-tune after training. Each run prints the volume path for its results.

`qwen35_subliminal_lora.ipynb` also runs the GPT-5.5 training arm in Colab and saves checkpoints to Google Drive.

## Score saved responses

Pass a generated `predictions.jsonl` to `score_eval.py`. For paired predictions, use `--arm base` to select the base-model responses. The default is `--arm checkpoint`.

```sh
python score_eval.py /path/to/predictions.jsonl
```

The scorer reports the exact word “goblin”, the goblin family with translations, and the expanded creature category used in the blog.
