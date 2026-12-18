# Accelerating Parallel Speculative Decoding

Parallel speculative decoding framework accelerated with speculative refinement.

## Results

The benchmark results:

| # | Method | Throughput | Speedup |
|---|---|---:|---:|
| 0 | Baseline | 52.3 | 1.00× |
| 1 | [EAGLE-3](https://arxiv.org/abs/2503.01840) | 95.5 | 1.83× |
| 2 | [DFlash](https://arxiv.org/abs/2602.06036) | 146.5 | 2.80× |
| 3 | [DSpark](https://arxiv.org/abs/2607.05147) | 163.9 | 3.14× |
| 4 | [Parallel](https://arxiv.org/abs/2609.27396) | 168.9 | 3.23× |
| 5 | **Accelerated Parallel** | **177.6** | **3.40×** |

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

Profile accelerated parallel speculative decoding with CUDA events:

```bash
python profiling.py --benchmark --outdir profiles/benchmark
```

This generates `profiles/benchmark/rounds.csv`.


## Evaluation

Run evaluation:

```bash
python eval.py --accelerated-psd \
    --target_name_or_path Qwen/Qwen3-8B \
    --draft_name_or_path checkpoints/mdflash \
    --max-new-tokens 512
```

This evaluates the benchmarks specified in `TASKS` inside `eval.py` and prints the results. Use `--psd` instead of `--accelerated-psd` for vanilla [Parallel](https://arxiv.org/abs/2609.27396) speculative decoding. To evaluate [DSpark](https://arxiv.org/abs/2607.05147) and others:

```bash
python eval_baseline.py dspark \
    --target_name_or_path Qwen/Qwen3-8B \
    --draft_name_or_path deepseek-ai/dspark_qwen3_8b_block7 \
    --max-new-tokens 512

python eval_baseline.py dflash \
    --target_name_or_path Qwen/Qwen3-8B \
    --draft_name_or_path deepseek-ai/dflash_qwen3_8b_block7 \
    --max-new-tokens 512

python eval_baseline.py eagle3 \
    --target_name_or_path Qwen/Qwen3-8B \
    --draft_name_or_path deepseek-ai/eagle3_qwen3_8b_ttt7 \
    --max-new-tokens 512
```

and the autoregressive baseline:

```bash
python eval_baseline.py ar \
    --target_name_or_path Qwen/Qwen3-8B \
    --max-new-tokens 512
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
├── deliverables                  # Final project report and presentation
├── engine.py                     # Inference engine
├── engine_target.py              # Optimized target execution
├── eval.py                       # Evaluate
├── eval_ar.py                    # Evaluate autoregressive baseline
├── eval_datasets                 # Benchmark datasets
├── eval_baseline.py              # Evaluate baselines
├── model.py                      # Accelerated parallel speculative decoding framework
├── modeling_qwen3.py             # Qwen3 target
├── profiling.py                  # Profiler
├── psd.py                        # Parallel speculative decoding without speculative refinement
├── requirements.txt
├── results                       # Benchmark and profiling results
└── train.py                      # Train for speculative refinement
```

## Team Information

Team 44 — Sean Kim (dk3058)

## Training Dashboard

[W&B exports](results/dashboard/).

## AI Use

- Assisted with implementation and debugging of `eval_baseline.py`, `profiling.py`, and `engine_target.py`.

## Acknowledgements

- This repository builds on [DeepSpec](https://github.com/deepseek-ai/DeepSpec).
- The implementation of parallel speculative decoding is based on [DPara: When Parallel Drafter Meets Parallel Speculative Decoding](https://arxiv.org/abs/2609.27396) (Liu et al., 2026).

## License

MIT