# Model and Fine Tuning Status

**Status snapshot: 27 November 2026**

## Current model

The contextual VLM configured for hazard analysis is `models/moondream2-q4_k_m.gguf`. This is the pretrained Moondream 2B model in Q4_K_M GGUF format, loaded locally through `llama.cpp`. No CCTV-specific Moondream fine-tuned checkpoint or adapter has been validated or deployed. Use this wording in presentations: **“The prototype currently evaluates a pretrained Moondream model; CCTV fine-tuning is planned but not complete.”**

The MobileNetV3 trigger and Fire/Smoke YOLO checkpoints are separate models with separate purposes. Detector experiments do not show that Moondream was fine-tuned.

## Fine-tuning notebook

`notebooks/colab_moondream_cctv_finetune.ipynb` uses Moondream's hosted fine-tuning API. The training job runs in Moondream Cloud, while Colab is used to prepare and send image/label examples. This is different from local QLoRA training on the Colab GPU.

The notebook currently:

1. Mounts Google Drive and finds or extracts the dataset archive.
2. Resolves image paths and validates the required `image`, `hazard`, `location`, `severity`, and `action` fields.
3. Shuffles the examples and reserves 10% for validation.
4. Runs a preflight model query, then uses supervised fine-tuning examples whose target is the requested JSON string.
5. Evaluates JSON validity and exact-match accuracy, then saves a checkpoint and provider model ID.

The saved provider ID is not itself a local GGUF file. The notebook's deployment notes correctly require export or download, conversion, quantization, and local validation before replacing the configured model.

## Dataset snapshot

The project log records a 50-image starter set with 15 FIRE, 32 SMOKE, and 3 OTHER_DANGER labels. It contains no SAFE examples because all selected source images contained hazard annotations. Project notes also say the set needs hard negatives such as steam, fog, glare, headlights, and orange reflections. The notebook recommends at least 500 to 1,000 labeled images and a held-out split by video sequence.

The notebook currently makes a randomized row-level split. If nearby frames or images from the same video appear in both partitions, validation may overestimate generalization. A grouped split by camera or source video should be used before reporting a model comparison.

## Training history recorded in the project

The project progress log records an earlier reinforcement-learning trial on the 50-image starter set. That run saved provider model ID `45`, but its reported validation was 0.0 exact match and 0.0 valid JSON. It was not considered suitable for deployment. The notebook was later revised to bootstrap with supervised fine-tuning because exact labels are available and the earlier method did not produce usable outputs. The log does not record a successful completed run of the revised SFT workflow.

Therefore:

- The pretrained Moondream model remains the active configured model.
- There is no successful fine-tuned Moondream result to report.
- There is no local fine-tuned GGUF to deploy.
- The detector benchmark figures are separate from Moondream fine-tuning.

## Evidence needed before claiming successful fine tuning

1. Review and expand the dataset, including SAFE and hard-negative examples.
2. Split by recording or camera sequence before training.
3. Save the base model's outputs and metrics on the held-out set before training.
4. Train the revised SFT job and report checkpoint step, example counts, and settings.
5. Compare the fine-tuned checkpoint and pretrained base with the same prompt and decoding settings.
6. Report valid-JSON rate, exact or field-level label scores, per-class precision/recall, and uncertainty on the held-out set.
7. If exporting locally, validate the converted GGUF against the hosted checkpoint and repeat latency and memory measurements on the target board.

Moondream's documentation describes hosted fine-tuning, with supervised fine-tuning for direct correct-answer targets and reinforcement learning for scored rollouts. The current notebook follows the supervised path for exact JSON labels.

## References

- [Moondream fine-tuning documentation](https://docs.moondream.ai/finetuning/)
- [Moondream Python SDK documentation](https://docs.moondream.ai/finetuning/python-sdk/)
- [llama.cpp model format documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/models.md)

## Project files

- [Active model configuration](../config/rpi5_16gb.yaml)
- [Moondream Colab notebook](../notebooks/colab_moondream_cctv_finetune.ipynb)
- [Starter dataset JSONL](../data/cctv_hazard_train.jsonl)
- [Training and dataset progress log](../progress.md)

