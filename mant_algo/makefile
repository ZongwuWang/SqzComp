models = TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B
methods = --eval_base --eval_quant --eval_clamp --eval_quant_qwt --eval_clamp_qwt

models = TinyLlama-1.1B-Chat-v1.0 llama-2-7b-hf Meta-Llama-3-8B Qwen2.5-0.5B Qwen2.5-1.5B Qwen2.5-7B
methods = --eval_clamp_qwt
tasks = wikitext c4

ppl:
	@models="Qwen2.5-0.5B TinyLlama-1.1B-Chat-v1.0 Qwen2.5-1.5B Qwen2.5-7B llama-2-7b-hf Meta-Llama-3-8B"; \
	models="Meta-Llama-3-8B"; \
	tasks="c4"; \
	quant_modes="int giant"; \
	fixed="--num_fewshot=0 --q_backend=fake --q_group_size=128 --quant_bit_width=w4a8k16v16 --ant_mode=int"; \
	start=$$(date +%s); \
	for task in $$tasks; do \
		for quant_mode in $$quant_modes; do \
			for model in $$models; do \
				echo "CUDA_VISIBLE_DEVICES=0 python -m mant.entry $$fixed --model_name=$$model --tasks=$$task --quant_mode=$$quant_mode"; \
				CUDA_VISIBLE_DEVICES=0 python -m mant.entry $$fixed --model_name=$$model --tasks=$$task --quant_mode=$$quant_mode; \
			done; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"

olive-ppl: olive-ratio
	@models="Qwen2.5-0.5B TinyLlama-1.1B-Chat-v1.0 Qwen2.5-1.5B Qwen2.5-7B llama-2-7b-hf Meta-Llama-3-8B"; \
	models="Qwen2.5-0.5B"; \
	tasks="wikitext c4"; \
	tasks="wikitext"; \
	quant_modes="olive"; \
	fixed="--num_fewshot=0 --q_backend=fake --q_group_size=-1 --quant_bit_width=w4a4k16v16 --ant_mode=int-flint"; \
	start=$$(date +%s); \
	for task in $$tasks; do \
		for quant_mode in $$quant_modes; do \
			for model in $$models; do \
				echo "CUDA_VISIBLE_DEVICES=0 python -m mant.entry $$fixed --model_name=$$model --tasks=$$task --quant_mode=$$quant_mode"; \
				CUDA_VISIBLE_DEVICES=0 python -m mant.entry $$fixed --model_name=$$model --tasks=$$task --quant_mode=$$quant_mode; \
			done; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"
olive-ratio:
	@models="Qwen2.5-0.5B TinyLlama-1.1B-Chat-v1.0 Qwen2.5-1.5B Qwen2.5-7B llama-2-7b-hf Meta-Llama-3-8B"; \
	models="Qwen2.5-0.5B"; \
	tasks="wikitext c4"; \
	tasks="wikitext"; \
	quant_modes="olive"; \
	fixed="--num_fewshot=0 --q_backend=fake --q_group_size=-1 --quant_bit_width=w4a4k16v16 --ant_mode=int-flint --ratio"; \
	start=$$(date +%s); \
	for task in $$tasks; do \
		for quant_mode in $$quant_modes; do \
			for model in $$models; do \
				echo "CUDA_VISIBLE_DEVICES=0 python -m mant.entry $$fixed --model_name=$$model --tasks=$$task --quant_mode=$$quant_mode"; \
				CUDA_VISIBLE_DEVICES=0 python -m mant.entry $$fixed --model_name=$$model --tasks=$$task --quant_mode=$$quant_mode; \
			done; \
		done; \
	done; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"

tmp:
	@model="TinyLlama-1.1B-Chat-v1.0"; \
	task="wikitext"; \
	quant_mode="int"; \
	fixed="--num_fewshot=0 --q_backend=fake --q_group_size=-1 --ant_mode=int --quant_bit_width=w41a8k16v16"; \
	start=$$(date +%s); \
	echo "python -m mant.entry $$fixed --model_name=$$model --tasks=$$task --quant_mode=$$quant_mode"; \
	end=$$(date +%s); \
	delta=$$((end - start)); \
	hours=$$((delta / 3600)); \
	minutes=$$(((delta % 3600) / 60)); \
	echo "\e[36mTime elapsed: $${hours}h-$${minutes}m\e[0m"

test:
	python test.py




