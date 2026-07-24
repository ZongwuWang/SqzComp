# from lm_eval import evaluator
# from lm_eval.models.huggingface import HFLM
# from lm_eval.utils import handle_non_serializable, make_table, simple_parse_args_string
import random
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, AutoModelForSeq2SeqLM
import torch
import argparse
import os, sys
import json
import numpy as np
from accelerate import (
    init_empty_weights,
    infer_auto_device_map,
    dispatch_model,
    load_checkpoint_in_model,
)
from mant.utils.parallel import auto_parallel
from mant.quantize.quantizer import pseudo_quant_output_mse, make_quant_linear,pseudo_quantize_model_weight
# from mant.utils.lm_eval_adaptor import LMEvalAdaptor
from mant.utils.utils import simple_dispatch_model

import re
import tqdm
from torch import nn


from mant.models.opt_giant import OPTForCausalLM_giant
from mant.models.bloom_giant import BloomForCausalLM_giant
from mant.models.llama_giant import LlamaForCausalLM_giant

from transformers import OPTConfig, BloomConfig, LlamaConfig
from mant.quantize.globalVar import get_counter
import time
from datetime import datetime
current_time = datetime.now().strftime("%m/%d/%Y, %H:%M:%S")
start_time = time.time()

def print_time(print_str):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    print(f'{timestamp} - {print_str}')

def get_c4(seqlen, tokenizer, eval=True):
    if eval:
        valdata = load_dataset(
            "json",
            data_files={"validation": args.c4_validation_path},
            split="validation",
        )
    else:
        valdata = load_dataset(
            "json",
            data_files={"train": args.c4_train_path},
            split="train",
        )

    random.seed(0)
    valenc = []
    for _ in range(256):
        while True:
            i = random.randint(0, len(valdata) - 1)
            tmp = tokenizer(valdata[i]["text"], return_tensors="pt")
            if tmp.input_ids.shape[1] >= seqlen:
                break
        if tmp.input_ids.shape[1] == seqlen:
            # rare case, discovered with Yi tokenizer
            valenc.append(tmp.input_ids)
        else:
            i = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            valenc.append(tmp.input_ids[:, i:j])
    valenc = torch.hstack(valenc)
    return valenc  

@torch.no_grad()
def evaluate(model, dataset, n_samples=None):
    model.eval()
    nlls = []
    length = 2048
    n_samples = n_samples if n_samples else dataset.size(1) // length
    for i in tqdm.tqdm(range(n_samples), desc="Evaluating..."):
        batch = dataset[:, (i * length) : ((i + 1) * length)].to(model.device)
        with torch.no_grad():
            lm_logits = model(batch).logits
        shift_logits = lm_logits[:, :-1, :].contiguous().float()
        shift_labels = dataset[:, (i * length) : ((i + 1) * length)][:, 1:].to(model.device)
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        )
        neg_log_likelihood = loss.float() * length
        nlls.append(neg_log_likelihood)


    return torch.exp(torch.stack(nlls).sum() / (n_samples * length))

parser = argparse.ArgumentParser()
parser.add_argument('--model_name', type=str, help='path of the hf model')
parser.add_argument('--model_path', type=str, default=None,
                    help='Exact local Hugging Face model path. Overrides --model_root/--model_name.')
parser.add_argument('--model_root', type=str, default=os.environ.get("SQZACT_MODEL_ROOT", "/localssd/lbxj"),
                    help='Root directory containing model_name subdirectories.')
parser.add_argument('--c4_validation_path', type=str,
                    default=os.environ.get("SQZACT_C4_VALIDATION", "/cephfs/shared/juxin/dataset/c4/en/c4-validation.00000-of-00008.json.gz"),
                    help='Local C4 validation json.gz path.')
parser.add_argument('--c4_train_path', type=str,
                    default=os.environ.get("SQZACT_C4_TRAIN", "/cephfs/shared/juxin/dataset/c4/en/c4-train.00000-of-01024.json.gz"),
                    help='Local C4 train json.gz path.')
parser.add_argument('--batch_size', type=int, default=1, help='batch size')
parser.add_argument("--tasks", default=None, type=str)
parser.add_argument("--output_path", default=None, type=str)
parser.add_argument('--num_fewshot', type=int, default=0)
# model config
parser.add_argument('--parallel', action='store_true',
                    help="enable model parallelism")
parser.add_argument('--auto_parallel', action='store_true',
                    help="automatically set parallel and batch_size")
# quantization config
parser.add_argument('--quant_bit_width', type=str, default='w16a16k16v16')
# parser.add_argument('--w_bit', type=int, default=None)
# parser.add_argument('--a_bit', type=int, default=16)
# parser.add_argument('--k_bit', type=int, default=16)
# parser.add_argument('--v_bit', type=int, default=16)
parser.add_argument('--q_group_size', type=int, default=-1)
parser.add_argument('--no_zero_point', action='store_true',
                    help="disable zero_point")
parser.add_argument('--ratio', action='store_true',
                    help="disable zero_point")
parser.add_argument('--q_backend', type=str,
                    default="fake", choices=["fake", "real"])
# max memory to offload larger models to CPU
parser.add_argument(
    "--max_memory",
    type=str,
    nargs="*",
    help="List of device_id:max_memory pairs to be parsed into a dictionary; "
    + "Example: 0:10GiB 1:10GiB cpu:30GiB; "
    + "mode details here: "
    + "https://huggingface.co/docs/accelerate/usage_guides/big_modeling",
)
parser.add_argument('--quant_mode', type=str, default="compute_encode")
parser.add_argument('--ant_mode', type=str, default="int")
parser.add_argument('--mse_type', type=str, default="weight")
parser.add_argument('--ant_asym', type=int, default=0)
parser.add_argument('--w_low', type=int, default=75)
parser.add_argument('--w_high', type=int, default=150)

parser.add_argument('--outlier_type', type=str, default="none")
parser.add_argument('--outlier_ratio', type=float, default=-1.0)
parser.add_argument('--a_stride', type=int, default=10)

# save/load real quantized weights
parser.add_argument('--dump_quant', type=str, default=None,
                    help='save quantized model')
parser.add_argument('--load_quant', type=str, default=None,
                    help='load quantized model')

parser.add_argument("--max_iter", type=int, default=600,
                    help="kmeans max iterations")
args = parser.parse_args()

args.model_path = args.model_path or os.path.join(args.model_root, args.model_name)  # for compatibility
if args.auto_parallel:
    gpu_list = auto_parallel(args)

# get quantization config (apart from w_bit)
q_config = {
    "zero_point": not args.no_zero_point,  # by default True
    "q_group_size": args.q_group_size,  # whether to use group quantization

}
quant_mode_config = {
    "quant_method": args.quant_mode,
    "quant_kv": False,
}
ant_config = {
    "ant_mode": args.ant_mode,  
    "ant_search_granularity": 1,  
    "w_low": args.w_low,
    "w_high": args.w_high,
    "ant_asym": args.ant_asym,
}

outlier_config = {
    "method": args.outlier_type,  
    "keep_ratio": args.outlier_ratio,  
    "keep_num": 1, 
}

def extract_bitwidths(quantization_string):
    w_bits = int(re.search(r'w(-?\d+)', quantization_string).group(1))
    a_bits = int(re.search(r'a(-?\d+)', quantization_string).group(1))
    k_bits = int(re.search(r'k(-?\d+)', quantization_string).group(1))
    v_bits = int(re.search(r'v(-?\d+)', quantization_string).group(1))
    return w_bits, a_bits, k_bits, v_bits

args.w_bit, args.a_bit, args.k_bit, args.v_bit = extract_bitwidths(args.quant_bit_width)
if args.k_bit < 16 or args.v_bit < 16:
    quant_mode_config['quant_kv'] = True
print("Quantization config:", q_config)
max_memory = [v.split(":") for v in (args.max_memory or [])]
max_memory = {(int(k) if k.isdigit() else k): v for k, v in max_memory}

# build model and tokenizer

def build_model_and_enc(model_path):
    if not os.path.exists(model_path):  # look into ssd
        raise FileNotFoundError(f"{model_path} not found!")
    print(f"* Building model {model_path}")

    # all hf model
    config = AutoConfig.from_pretrained(model_path)
    enc = AutoTokenizer.from_pretrained(model_path, use_fast=False)

    if args.load_quant:  # directly load quantized weights
        print("Loading pre-computed quantized weights...")
        with init_empty_weights():
            

            if quant_mode_config['quant_kv']:
                kwargs = {"device_map": "balanced", "torch_dtype": torch.float16}
                config.a_bit = args.a_bit
                config.w_bit = args.w_bit
                config.k_bit = args.k_bit
                config.v_bit = args.v_bit
                config.group_size = args.q_group_size
                config.quant_kv = quant_mode_config['quant_kv']
                if isinstance(config, OPTConfig):
                    model = OPTForCausalLM_giant.from_pretrained(
                        model_path, config=config, **kwargs)
                elif isinstance(config, BloomConfig):
                    model = BloomForCausalLM_giant.from_pretrained(
                        model_path, config=config, **kwargs)
                elif isinstance(config, LlamaConfig):
                    model = LlamaForCausalLM_giant.from_pretrained(
                        model_path, config=config, **kwargs)
                else:
                    raise NotImplementedError('not support yet')
            else:
                model = AutoModelForCausalLM.from_config(
                        config=config, torch_dtype=torch.float16, trust_remote_code=True
                    )

        model.tie_weights()

        # Infer device map
        max_memory = {0: '38GiB', 1:'38GiB', 2: '38GiB', 3:'38GiB', 'cpu':'30GiB'}
        kwargs = {"max_memory": max_memory} if len(max_memory) else {}
        device_map = infer_auto_device_map(
            model,
            no_split_module_classes=[
                "OPTDecoderLayer",
                "OPTDecoderLayer_giant",
                "LlamaDecoderLayer",
                "LlamaDecoderLayer_giant",
                "BloomBlock",
                "BloomBlock_giant",
                "MPTBlock",
                "DecoderLayer",
            ],
            **kwargs,
        )
        # Load checkpoint in the model
        load_checkpoint_in_model(
            model,
            checkpoint=args.load_quant,
            device_map=device_map,
            offload_state_dict=True,
        )
        # Dispatch model
        model = simple_dispatch_model(model, device_map=device_map)
        # print(model, device_map, max_memory)

        if quant_mode_config['quant_method'] in ['ant', 'olive', 'int', 'mokey', 'giant', 'mxfp']:
            make_quant_linear(
                model, args.w_bit, args.a_bit, q_config, ant_config=ant_config, quant_mode_config=quant_mode_config
            )

        model.eval()
    else:  # fp16 to quantized
        kwargs = {"device_map": "balanced", "torch_dtype": torch.float16}

        # modify the attention layer
        if quant_mode_config['quant_kv']:
            config.a_bit = args.a_bit
            config.w_bit = args.w_bit
            config.k_bit = args.k_bit
            config.v_bit = args.v_bit
            config.group_size = args.q_group_size
            config.quant_kv = quant_mode_config['quant_kv']
            if isinstance(config, OPTConfig):
                model = OPTForCausalLM_giant.from_pretrained(
                    model_path, config=config, **kwargs)
            elif isinstance(config, BloomConfig):
                model = BloomForCausalLM_giant.from_pretrained(
                    model_path, config=config, **kwargs)
            elif isinstance(config, LlamaConfig):
                model = LlamaForCausalLM_giant.from_pretrained(
                    model_path, config=config, **kwargs)
            else:
                raise NotImplementedError('not support yet')
        else:
            model = AutoModelForCausalLM.from_pretrained(
                model_path, config=config, **kwargs)

        # weight quantization
        if args.w_bit and args.w_bit != -1 and args.w_bit < 16:
            if args.q_backend == "fake":
                # assert args.dump_quant is None, \
                #     "Need to use real quantization to dump quantized weights"
                quant_mode = quant_mode_config['quant_method']
                print_time('Start pseudo quantize')

                if quant_mode in ['ant', 'olive', 'mxfp']:
                    make_quant_linear(
                        model, args.w_bit, args.a_bit, q_config, ant_config=ant_config, quant_mode_config=quant_mode_config
                    )
                elif quant_mode =='giant':
                    # weight quantization
                    if args.w_bit == 8:
                        pseudo_quantize_model_weight(model, w_bit=args.w_bit, q_config=q_config)
                    elif args.w_bit == 4:
                        pseudo_quant_output_mse(
                            model, enc, w_bit=args.w_bit, q_config=q_config, ant_config=ant_config, n_samples=512, seqlen=512, max_iter=args.max_iter, a_stride=args.a_stride
                        )
                    else:
                        print('not supported yet')
                        exit(0)
                    make_quant_linear(
                        model, args.w_bit, args.a_bit, q_config, ant_config=ant_config, quant_mode_config=quant_mode_config
                    )
                elif quant_mode == 'int':
                    if quant_mode_config['quant_kv']:
                        print('quant KV Cache')
                    pseudo_quantize_model_weight(model, w_bit=args.w_bit, q_config=q_config)
                    make_quant_linear(
                        model, args.w_bit, args.a_bit, q_config, ant_config=ant_config, quant_mode_config=quant_mode_config
                    )
                elif quant_mode == 'mokey':
                    make_quant_linear(model, 8, args.a_bit, q_config=q_config, quant_mode_config=quant_mode_config, init_only=False)
                else:
                    raise NotImplementedError(f"{args.mse_type} not supported yet!")
                print_time('Finish pseudo quantize')
                if args.dump_quant:
                    model.save_pretrained(f'{args.dump_quant}')
                    enc.save_pretrained(f'{args.dump_quant}')
                    print(f"Saving the quantized model at {args.dump_quant}...")
                    # torch.save(model.cpu().state_dict(), args.dump_quant)
                    exit(0)
            else:
                raise NotImplementedError

    return model, enc


def main():
    if args.output_path is not None and os.path.exists(args.output_path):
        # print(f"Results {args.output_path} already generated. Exit.")
        print(f"Results {args.output_path} already generated. Overwrite.")
        # exit()

    print("\nargs:", args, "\n")
    # a hack here to auto set model group
    model, enc = build_model_and_enc(args.model_path)

    # lm_eval_model = LMEvalAdaptor(args.model_path, model, enc, args.batch_size)
    # lm_eval_model = HFLM(pretrained=model, batch_size=args.batch_size)
    
    if args.tasks is not None:
        '''
        if args.tasks == "mmlu":
            # do evaluation on the Massive Multitask Language Understanding dataset
            task_dict = {"STEM":[], "humanities":[], "social sciences":[], "other (business, health, misc.)":[]}
            with open(os.getcwd() + '/mant/utils/mmlu_data/categories.json', 'r') as f:
                categories = json.loads(f.read())
            with open(os.getcwd() + '/mant/utils/mmlu_data/subcategories.json', 'r') as f:
                subcategories = json.loads(f.read())
            

            for key, value in subcategories.items():
                task_name = "".join(["hendrycksTest-", key])
                task_category = categories[value[0]]
                task_dict[task_category].append(task_name)
                
                
            total_acc_list = []
            total_acc_norm_list = []
            task_num_list = []
            
            docs_num_dict = {
                'STEM': [100, 152, 144, 100, 100, 100, 102, 100, 235, 145, 378, 310, 203, 100, 270, 151, 216, 112], 
                'humanities': [126, 165, 204, 237, 121, 108, 163, 346, 895, 311, 324, 1534, 171], 
                'social sciences': [114, 198, 193, 390, 238, 545, 131, 612, 110, 245, 201, 100], 
                'other (business, health, misc.)': [135, 100, 265, 173, 100, 223, 103, 234, 100, 783, 306, 282, 272, 166]
            }
            task_acc_dict = {
                "STEM":[],
                "humanities":[], 
                "social sciences":[], 
                "other (business, health, misc.)":[]
            }
            task_acc_norm_dict = {
                "STEM":[],
                "humanities":[], 
                "social sciences":[], 
                "other (business, health, misc.)":[]
            }
            print_time('Start a task')
            for key, value in task_dict.items():
                #task_names = ["hendrycksTest-anatomy", "hendrycksTest-astronomy"]
                task_names = value
                if task_names != []:
                    results = evaluator.simple_evaluate(
                        model=lm_eval_model,
                        tasks=task_names,
                        batch_size=args.batch_size,
                        # no_cache=True,
                        num_fewshot=args.num_fewshot,
                    )
                    # print(results)
                    acc_list = []
                    acc_norm_list = []
                    for task in task_names:
                        acc_list.append(results["results"][task]["acc"])
                        acc_norm_list.append(results["results"][task]["acc_norm"])
                    task_acc_dict[key] = acc_list
                    task_acc_norm_dict[key] = acc_norm_list
                    
                    print(evaluator.make_table(results))
                    print("Category " + key +": acc = {}".format(float(sum( np.multiply(docs_num_dict[key], acc_list).astype(int) )) / sum(docs_num_dict[key])))
                    print("Category " + key +": acc_norm = {}".format(float(sum( np.multiply(docs_num_dict[key], acc_norm_list).astype(int) )) / sum(docs_num_dict[key])))
                    total_acc_list.append(sum( np.multiply(docs_num_dict[key], acc_list).astype(int) ))
                    total_acc_norm_list.append(sum( np.multiply(docs_num_dict[key], acc_norm_list).astype(int) ))
                    task_num_list.append(sum(docs_num_dict[key]))                       
                    print(acc_list)
                    print(acc_norm_list)
                print_time('Task finish!')

            print("Category Average: acc = {}\n".format(float(sum(total_acc_list))/sum(task_num_list)))
            print("Category Average: acc_norm = {}\n".format(float(sum(total_acc_norm_list))/sum(task_num_list)))
        '''
        if args.tasks in ['wikitext', 'ptb']:
        # https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/llama.py#L206
            from .utils.dataload_utils import get_loaders
            model.seqlen = 2048
            _, testenc = get_loaders(args.tasks, model=args.model_path, seqlen=model.seqlen)
            
            testenc = testenc.input_ids.to(model.device)
            nsamples = testenc.numel() // model.seqlen
            if args.ratio:
                nsamples = 1
            model = model.eval()
            nlls = []
            for i in tqdm.tqdm(range(1), desc="Data Type Search..."):
                batch = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)].to(
                    model.device
                )
                with torch.no_grad():
                    lm_logits_tmp = model(batch).logits
            for i in tqdm.tqdm(range(nsamples), desc="evaluating..."):
                batch = testenc[:, (i * model.seqlen) : ((i + 1) * model.seqlen)].to(
                    model.device
                )
                with torch.no_grad():
                    lm_logits = model(batch).logits
                shift_logits = lm_logits[:, :-1, :].contiguous().float()
                shift_labels = testenc[
                    :, (i * model.seqlen) : ((i + 1) * model.seqlen)
                ][:, 1:]
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
                )
                neg_log_likelihood = loss.float() * model.seqlen
                nlls.append(neg_log_likelihood)

            ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * model.seqlen))
            print(ppl.item())
        elif args.tasks == 'c4':
            test_data = get_c4(2048, enc)
            if args.ratio:
                ppl = evaluate(model, test_data, n_samples=1)
            else:
                ppl = evaluate(model, test_data)
            print(ppl.item())

        if args.ratio and args.quant_mode == 'olive':
            int8_counter, total_counter = get_counter()
            print(f"INT8 Counter: {int8_counter}, Total Counter: {total_counter}")
            with open(f'log-olive/ratio.txt', 'a') as f:
                f.writelines(f'{args.model_name}: {int8_counter}/{total_counter} {int8_counter/total_counter}\n')
        else:
            os.makedirs(f"log/{args.model_name}", exist_ok=True)
            with open(f"log/{args.model_name}/ppl.txt", "a") as f:
                f.write(f">>> {ppl.item()} <<< {args.tasks} {args.quant_mode} {args.quant_bit_width} {args.q_group_size} ")

                # ----------------------------------------------------------
                end_time = time.time()
                duration = end_time - start_time
                hour = duration // 3600
                minute = (duration % 3600) // 60
                second = duration % 60
                print(f'>>> RUNNING TIME: {int(hour)}h-{int(minute)}m-{int(second)}s\n')
                with open(f'log/{args.model_name}/ppl.txt', 'a') as f:
                    f.writelines(f'RUNNING TIME: {int(hour)}h-{int(minute)}m-{int(second)}s  {current_time}\n\n')

        '''
        else:
            # do other evaluations
            print_time('Start a task')
            task_names = args.tasks.split(",")

            results = evaluator.simple_evaluate(
                model=lm_eval_model,
                tasks=task_names,
                batch_size=args.batch_size,
                # no_cache=True,
                num_fewshot=args.num_fewshot,
                # limit=2,
            )
            print_time('Task finish!')
            # print(evaluator.make_table(results))
            print(make_table(results))
        '''        


if __name__ == '__main__':
    main()
