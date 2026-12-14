# Accelerating Parallel Speculative Decoding

Parallel speculative decoding framework accelerated with speculative refinement.

## Setup

To install dependencies:

```bash
pip install -r requirements.txt
```

Our framework uses [MDFlash](https://modelscope.cn/models/fvliang/Qwen3-8B-MDFlash) and a [speculator](https://huggingface.co/seankim42/Qwen3-8B-Speculative-Refinement) for accelerating parallel speculative decoding. To download:

```bash
python checkpoint.py --speculator --backbone
```

To generate with accelerated parallel speculative decoding:

```bash
python engine.py --accelerated --prompt "Explain quantum mechanics"
```

## Training

The instructions to prepare the training dataset are in [data/nemotron/readme.md](data/nemotron/readme.md). Train our model, e.g. on 8 GPUs:

```bash
torchrun --standalone --nproc_per_node=8 train.py
```

This will take ~15 hours to run. It uses 200K steps (50K conversations) and saves checkpoints to `out/step_*/speculator.pt`. To use the final checkpoint for inference and evaluation:

```bash
mkdir -p checkpoints/psd_speculator
cp out/step_200000/speculator.pt checkpoints/psd_speculator/
```

## Profiling

Profile accelerated parallel speculative decoding with PyTorch profiler:

```bash
python profiling.py --prompt "Explain quantum mechanics."
```

This generates:

1. `profiles/trace.json`
2. `profiles/cuda_stats.txt`
3. `profiles/cpu_stats.txt`

## Evaluation

Run evaluation:

```bash
python eval.py --accelerated-psd \
    --target_name_or_path Qwen/Qwen3-8B \
    --draft_name_or_path checkpoints/mdflash
```

This evaluates the benchmarks specified in `TASKS` inside `eval.py` and prints the results. There are also evaluators for vanilla [Parallel](https://arxiv.org/abs/2609.27396), [DSpark](https://arxiv.org/abs/2607.05147), [DFlash](https://arxiv.org/abs/2602.06036), and [EAGLE-3](https://arxiv.org/abs/2503.01840) in `deepspec/eval/`. You can run these with `eval.py`, or to evaluate the baseline:

```bash
python eval_ar.py \
--target_name_or_path Qwen/Qwen3-8B \
--max-new-tokens 2048
```

## File structure

```
.
├── LICENSE
├── NOTICE
├── README.md
├── checkpoint.py                 # Download checkpoints
├── data
│   ├── generate.py               # Generate target responses
│   ├── launch_sglang_server.sh   
│   └── nemotron
│       ├── conversation_utils.py # Dataset utilities
│       ├── prepare.py            # Prepare training prompts
│       └── readme.md             
├── deepspec
│   ├── eval
│   │   ├── base_evaluator.py     # Evaluation framework
│   │   ├── dspark                # Evaluator: DSpark, DFlash
│   │   ├── eagle3                # Evaluator: EAGLE-3
│   │   └── psd.py                # Evaluator: parallel speculative decoding
│   └── ...                       
├── engine.py                     # Inference engine
├── eval.py                       # Evaluate
├── eval_ar.py                    # Evaluate autoregressive baseline
├── eval_datasets                 # Benchmark datasets
├── model.py                      # Accelerated parallel speculative decoding framework
├── modeling_qwen3.py             # Qwen3 target
├── profiling.py                  # Profiler
├── psd.py                        # Parallel speculative decoding without speculative refinement 
├── requirements.txt
└── train.py                      # Train for speculative refinement
```

## Acknowledgements

- This repository builds on [DeepSpec](https://github.com/deepseek-ai/DeepSpec).
- The implementation of parallel speculative decoding is based on [DPara: When Parallel Drafter Meets Parallel Speculative Decoding](https://arxiv.org/abs/2609.27396) (Liu et al., 2026).

## License

MIT