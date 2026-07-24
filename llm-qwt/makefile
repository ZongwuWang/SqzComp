models = opt-125m TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B llama-13b-hf Llama-2-13b-hf opt-125m opt-1.3b opt-2.7b opt-6.7b opt-13b Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B Qwen2.5-14B llama-7b-hf llama-13b-hf llama-30b-hf
models = TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B
methods = --eval_base --eval_quant --eval_clamp --eval_quant_qwt --eval_clamp_qwt

models = TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B
models = DeepSeek-R1-Distill-Qwen-1.5B DeepSeek-R1-Distill-Qwen-7B llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B
methods = --eval_clamp_qwt
tasks = wikitext c4

reproduce:
	@methods="--eval_clamp --eval_clamp_qwt --wgt_nbit=4 --act_nbit=8"; \
	methods="--eval_clamp_qwt --wgt_nbit=4 --act_nbit=8"; \
	models="TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B llama-13b-hf Llama-2-13b-hf Qwen2.5-14B"; \
	models="llama-2-7b-hf Qwen2.5-7B"; \
	tasks="wikitext"; \
	start=$$(date +%s); \
	for model in $$models; do \
		for task in $$tasks; do \
			echo "CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/lm_eval_llm.py --model_name=$$model --task=$$task $$methods"; \
			TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"

zero: #zero_shot
	@methods="--eval_clamp --eval_clamp_qwt --wgt_nbit=4 --act_nbit=8"; \
	methods="--eval_base --eval_quant --eval_clamp --eval_clamp_qwt --save_tensor"; \
	methods="--eval_clamp_qwt --save_tensor"; \
	models="llama-2-7b-hf Meta-Llama-3-8B-hf Qwen2.5-7B Mistral-7B-v0.3"; \
	models="Mistral-7B-v0.3"; \
	tasks="arc_easy arc_challenge hellaswag piqa winogrande boolq"; \
	tasks="boolq"; \
	start=$$(date +%s); \
	for model in $$models; do \
		for task in $$tasks; do \
			echo "CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/lm_eval_llm.py --model_name=$$model --task=$$task $$methods"; \
			CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/lm_eval_llm.py --model_name=$$model --task=$$task $$methods; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"

reason: #zero_shot
	@methods="--eval_clamp --eval_clamp_qwt --wgt_nbit=4 --act_nbit=8"; \
	methods="--eval_clamp_qwt --save_tensor"; \
	methods="--eval_base"; \
	models="DeepSeek-R1-Distill-Qwen-1.5B"; \
	tasks="aime"; \
	start=$$(date +%s); \
	for model in $$models; do \
		for task in $$tasks; do \
			echo "CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/lm_eval_reasoning_task.py --model_name=$$model --task=$$task $$methods"; \
			CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/lm_eval_reasoning_task.py --model_name=$$model --task=$$task $$methods; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"

qwen:
	TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=llama-2-7b-hf --eval_clamp_qwt
llama:
	TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=Qwen2.5-1.5B --eval_quant_qwt
tmp:
	TOKENIZERS_PARALLELISM=false python mycode/lm_eval_llm.py --model_name=llama-2-7b-hf --task=arc_easy --batch_size=8 --eval_base

opt:
	TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=opt-2.7b --n_samples=40 --eval_clamp_qwt

vit:
	TOKENIZERS_PARALLELISM=false python mycode/vit.py

data:
	python mycode/data_process.py


ppl:
	@methods="--eval_clamp --eval_clamp_qwt --wgt_nbit=4 --act_nbit=8"; \
	methods="--eval_base --wgt_nbit=4 --act_nbit=8"; \
	models="TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B llama-13b-hf Llama-2-13b-hf Qwen2.5-14B"; \
	models="Qwen2.5-0.5B"; \
	tasks="wikitext"; \
	start=$$(date +%s); \
	for model in $$models; do \
		for task in $$tasks; do \
			echo "CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods"; \
			TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"
mse:
	@methods="--eval_clamp --eval_clamp_qwt --wgt_nbit=4 --act_nbit=8"; \
	methods="--eval_quant_qwt --wgt_nbit=4 --act_nbit=8"; \
	models="TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B llama-13b-hf Llama-2-13b-hf Qwen2.5-14B"; \
	models="Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B"; \
	tasks="wikitext"; \
	start=$$(date +%s); \
	for model in $$models; do \
		for task in $$tasks; do \
			echo "TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods"; \
			TOKENIZERS_PARALLELISM=false python mycode/llm_for_mse.py --model_name=$$model --task=$$task $$methods; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"


eval_clamp_qwt: ppl
	@methods="--eval_clamp --eval_clamp_qwt --wgt_nbit=4 --act_nbit=8"; \
	methods="--eval_clamp_qwt --wgt_nbit=4 --act_nbit=8"; \
	models="TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B llama-13b-hf Llama-2-13b-hf Qwen2.5-14B"; \
	tasks="wikitext c4"; \
	start=$$(date +%s); \
	for model in $$models; do \
		for task in $$tasks; do \
			echo "CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods"; \
			CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"

clamp_block_size:
	@methods="--eval_clamp_qwt --wgt_nbit=4 --act_nbit=8"; \
	models="Qwen2.5-7B"; \
	tasks="wikitext"; \
	clamp_block_sizes="32 64 128"; \
	start=$$(date +%s); \
	for model in $$models; do \
		for task in $$tasks; do \
			for clamp_block_size in $$clamp_block_sizes; do \
				echo "CUDA_VISIBLE_DEVICES=1 TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods --clamp_block_size=$$clamp_block_size"; \
				CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods --clamp_block_size=$$clamp_block_size; \
			done; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"

train:
	@methods="--train_clamp_qwt --wgt_nbit=4 --act_nbit=8"; \
	models="TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B llama-13b-hf Llama-2-13b-hf Qwen2.5-14B"; \
	models="llama-13b-hf Llama-2-13b-hf"; \
	tasks="c4"; \
	num_epochs="1 2" \
	start=$$(date +%s); \
	for num_epoch in $$num_epochs; do \
		for model in $$models; do \
			for task in $$tasks; do \
				echo "CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods --num_epochs=$$num_epoch"; \
				TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods --num_epochs=$$num_epoch; \
			done; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"


mult:
	@methods="--eval_base --wgt_nbit=4 --act_nbit=8 --n_samples=1"; \
	models="TinyLlama-1.1B-Chat-v1.0"; \
	tasks="wikitext"; \
	num_epochs="1" \
	start=$$(date +%s); \
	for num_epoch in $$num_epochs; do \
		for model in $$models; do \
			for task in $$tasks; do \
				echo "python mycode/llm_mult_gpu.py --model_name=$$model --task=$$task $$methods --num_epochs=$$num_epoch"; \
				python mycode/llm_mult_gpu.py --model_name=$$model --task=$$task $$methods --num_epochs=$$num_epoch; \
			done; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"

save_tensor:
	@methods="--eval_quant --n_samples=1 --wgt_nbit=4 --act_nbit=8"; \
	models="Qwen2.5-0.5B TinyLlama-1.1B-Chat-v1.0 Qwen2.5-1.5B Qwen2.5-7B llama-2-7b-hf Meta-Llama-3-8B"; \
	tasks="wikitext c4"; \
	start=$$(date +%s); \
	for model in $$models; do \
		for task in $$tasks; do \
			echo "CUDA_VISIBLE_DEVICES=1 TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods --save_tensor"; \
			CUDA_VISIBLE_DEVICES=1 TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods --save_tensor; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"

save_shape:
	@methods="--eval_base --n_samples=1 --wgt_nbit=4 --act_nbit=8"; \
	models="Qwen2.5-0.5B TinyLlama-1.1B-Chat-v1.0 Qwen2.5-1.5B Qwen2.5-7B llama-2-7b-hf Meta-Llama-3-8B"; \
	tasks="wikitext"; \
	start=$$(date +%s); \
	for model in $$models; do \
		for task in $$tasks; do \
			echo "TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods"; \
			TOKENIZERS_PARALLELISM=false python mycode/llm.py --model_name=$$model --task=$$task $$methods; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"




test:
	python mycode/test.py
gpu:
	python shared_code/use_gpu.py

tar:
	./mycode/tar.sh

echo:
	@for model in $(models); do \
		echo $$model; \
		tail -n 1 log/$$model/no_quant.log; \
	done

spark:
	@methods="--eval_quant --wgt_nbit=4 --act_nbit=8 --n_samples=1"; \
	models="TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B"; \
	models="Qwen2.5-0.5B"; \
	tasks="wikitext c4"; \
	tasks="wikitext"; \
	start=$$(date +%s); \
	for model in $$models; do \
		for task in $$tasks; do \
			echo "CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/spark.py --model_name=$$model --task=$$task $$methods"; \
			CUDA_VISIBLE_DEVICES=0 TOKENIZERS_PARALLELISM=false python mycode/spark.py --model_name=$$model --task=$$task $$methods; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"



