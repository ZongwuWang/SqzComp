CUDA_VISIBLE_DEVICES=1 ./scripts/llama2_run.sh 7 wikitext 0 giant int 64 w4a8k16v16 quant
CUDA_VISIBLE_DEVICES=1 ./scripts/llama2_run.sh 7 wikitext 0 ant int-flint-pot -1 w4a4k16v16 quant
CUDA_VISIBLE_DEVICES=1 ./scripts/llama2_run.sh 7 wikitext 0 olive int-flint -1 w4a4k16v16 quant




CUDA_VISIBLE_DEVICES=0 ./scripts/opt_run.sh 6.7 wikitext 0 int int 64 w4a8k16v16 quant
