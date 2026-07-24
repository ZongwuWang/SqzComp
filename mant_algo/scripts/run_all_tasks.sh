CUDA_VISIBLE_DEVICES=0 ./scripts/llama_run.sh 7 wikitext 0 ant int-flint-float-pot 64 w4a4k16v16 quant

CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 ant int-flint-float-pot 64 w4a4k16v16 quant
CUDA_VISIBLE_DEVICES=0 ./scripts/opt_run.sh 6.7 wikitext 0 ant int-flint-float-pot 64 w4a4k16v16 quant
CUDA_VISIBLE_DEVICES=0 ./scripts/bloom_run.sh 7 wikitext 0 ant int-flint-float-pot 64 w4a4k16v16 quant

CUDA_VISIBLE_DEVICES=0 ./scripts/llama_run.sh 7 wikitext 0 olive int-flint 64 w4a4k16v16 quant


CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run_load.sh 7 wikitext 0 giant int 64 4 4 1 10
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run_load.sh 7 coqa 0 giant int 64 4 4 1 10
CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run_load.sh 7 gsm8k 0 giant int 64 4 4 1 10

CUDA_VISIBLE_DEVICES=0 ./scripts/llama2_run.sh 7 wikitext 0 giant int 64 w4a8k16v16 load
