
## Setup

```shell
conda create -n mant python=3.10.16 -y
conda activate mant
pip install --upgrade pip  # enable PEP 660 support
pip install -e .

pip install seaborn -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install matplotlib -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## Usage

Evaluate LLaMa on multiple tasks with ANT data type (simulated pseudo quantization). Now we only use flint_0 (fp4, e2m1) in meta_flint set. You can select more data type in 4-bit meta_flint. 

```bash
# Change the model_path based on your path.

# ANT, OliVe channel/tensor-wise
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 ant int-flint-pot -1 w4a4k16v16
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 ant int-flint-pot -1 w8a8k16v16

CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 olive int-flint -1 w4a4k16v16
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 olive int-flint -1 w8a8k16v16

# Giant Ours
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 giant int 64 w4a8k16v16
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 giant int 64 w4a8k4v4
# The search of `a` takes about 20 minutes, recommend use `dump` to save the weight in the first quantization and `load` to load it.

# ANT, OliVe group-wise
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 ant int-flint-pot 64 w4a4k16v16
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 ant int-flint-pot 64 w8a8k16v16
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 olive int 64 w4a4k16v16
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 olive int 64 w8a8k16v16

# 运行 65B 模型
CUDA_VISIBLE_DEVICES=0,1,2,3 ./scripts/llama_run.sh 65 wikitext 0 ant int-flint-pot -1 w4a4k16v16
# 运行 OPT 模型
CUDA_VISIBLE_DEVICES=0 ./scripts/opt_run.sh 6.7 wikitext 0 ant int-flint-pot -1 w4a4k16v16
# 测试 c4 数据集
CUDA_VISIBLE_DEVICES=0 ./scripts/llama_run.sh 7 c4 0 ant int-flint-pot -1 w4a4k16v16

# entry_wikitext requires lm-eval==0.3.0
# entry.py requires lm-eval==0.4.4
# 2024-09-28 15:37:06, not entry.py can evaluate the wiktiext dataset, and it also can evaluate OPT and Bloom model.
```

## Setting

quant_mode = [giant, ant, olive, mokey, gobo, mx, awq]
+ giant: W4A8, W4KV4A8
+ ant: W4A4, W8A8. ant do not quantize the attention, and target CNN and BERT.
+ olive: W4A4, W8A8. olive do not quantize the attention
+ mokey: W4A4. Mokey only evaluate the BERT model
+ GOBO: W8A16. GOBO can not quantize the KV
+ AWQ: W4A16. weight-only

## Mixed-precision in performance evaluation

Use a `JSON` file to indicate the configuration of baseline accelerators.

## Reproduce Log

All results in llama-2-7B

MANT 
+ w4a8k16v16, 5.578  <--->  5.57
+ w4a8k4v4, 3 dtypes search, 5.799  <--->  5.79
+ w4a8k4v4, 8 dtypes, variance search, 5.854
+ w4a8k4v4, INT, 6.05

ANT 
+ w4a4, g64, 6.40    <--->   6.38 
+ w4a4, w-1a-2, 94.67   <--->   124
+ w8a8, w-1a-2, 10.65   <--->   10.68

OliVe
+ w4a4, g64   16435.55 (a_alpha, w_alpha=1.0, exp_base=7)   <--->   6.31
+ w4a4, g64   6.90 (a_alpha=1.0, w_alpha=1.0, exp_base=5)   <--->   6.31
+ w4a4, g64   6.39 (a_alpha=self.input_alpha, w_alpha=1.0, exp_base=5)   <--->   6.31
+ w4a4, g64   6.50 (a_alpha=self.input_alpha, w_alpha=self.weight_alpha, exp_base=5)   <--->   6.31
+ w4a4, w-1a-2, 44.26   <--->   44.07
+ w8a8, w-1a-2, 5.734   <--->   5.73


- **2025-08-16**: Good to run. 