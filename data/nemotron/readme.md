# nemotron

Puzzle-KD Nemotron Post-Training v2 dataset.

After running `prepare.py`:

- `prompts.jsonl` has 80,000 conversations sampled proportionally by category, with assistant responses removed. 

The number of conversations can be specified with `--num_examples`.

After running `generate.py`:

- `data.jsonl` has conversations with target-generated responses.

`conversation_utils.py` is from [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer/blob/main/examples/dataset/conversation_utils.py).