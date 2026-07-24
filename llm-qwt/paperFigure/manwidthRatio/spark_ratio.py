'''
    -计算int4 int5_6 int7_8的占比
'''
import os
import random
import sys
import numpy as np
from safetensors.torch import load_file
import torch
import math
from safetensors.torch import save_file
from matplotlib import pyplot as plt

import time
start_time = time.time()
# ----------------------------------------------------------
methods = ['quant_wikitext', 'quant_c4']

models = [
            'TinyLlama-1.1B-Chat-v1.0',
            'llama-2-7b-hf',
            'Meta-Llama-3-8B',
            'Qwen2.5-0.5B',
            'Qwen2.5-1.5B',
            'Qwen2.5-7B'
            ]
# models = ['Qwen2.5-0.5B']
# methods = ['quant_wikitext']
for method in methods:
    for model in models:
        print(f'======={model}=======')
        if 'wiki' in method:
            if model == 'TinyLlama-1.1B-Chat-v1.0':
                from saved_tensor.TinyLlama_1_1B_Chat_v1_0_quant_wikitext.activation_key import act_keys
            elif model == 'llama-2-7b-hf':
                from saved_tensor.llama_2_7b_hf_quant_wikitext.activation_key import act_keys
            elif model == 'Meta-Llama-3-8B':
                from saved_tensor.Meta_Llama_3_8B_quant_wikitext.activation_key import act_keys
            elif model == 'Qwen2.5-0.5B':
                from saved_tensor.Qwen2_5_0_5B_quant_wikitext.activation_key import act_keys
            elif model == 'Qwen2.5-1.5B':
                from saved_tensor.Qwen2_5_1_5B_quant_wikitext.activation_key import act_keys
            elif model == 'Qwen2.5-7B':
                from saved_tensor.Qwen2_5_7B_quant_wikitext.activation_key import act_keys
        if 'c4' in method:
            if model == 'TinyLlama-1.1B-Chat-v1.0':
                from saved_tensor.TinyLlama_1_1B_Chat_v1_0_quant_c4.activation_key import act_keys
            elif model == 'llama-2-7b-hf':
                from saved_tensor.llama_2_7b_hf_quant_c4.activation_key import act_keys
            elif model == 'Meta-Llama-3-8B':
                from saved_tensor.Meta_Llama_3_8B_quant_c4.activation_key import act_keys
            elif model == 'Qwen2.5-0.5B':
                from saved_tensor.Qwen2_5_0_5B_quant_c4.activation_key import act_keys
            elif model == 'Qwen2.5-1.5B':
                from saved_tensor.Qwen2_5_1_5B_quant_c4.activation_key import act_keys
            elif model == 'Qwen2.5-7B':
                from saved_tensor.Qwen2_5_7B_quant_c4.activation_key import act_keys

        model_rename = model.replace("-", "_").replace(".", "_")
        safetensors_path_act = f"saved_tensor/{model_rename}_{method}/activation.safetensors"
        state_dict = load_file(safetensors_path_act)
        keys = act_keys

        profile_data = True
        if profile_data:
            int4_counter = int8_counter = 0
            sub_tensor_count = 0    
            with open(f'spark_intRatio_{method}.txt', 'a') as f:
                f.writelines(f'--{model_rename}\n')
                for idx, key in enumerate(keys):
                    w_int8 = state_dict[key].to('cuda').squeeze()
                    int4 = w_int8 <= 15
                    int8 = w_int8 > 15
                    int4_counter += int4.sum()
                    int8_counter += int8.sum()

                    sub_tensor_count += w_int8.numel()
                    assert int4_counter + int8_counter == sub_tensor_count
                int4_ratio = int4_counter/sub_tensor_count
                int8_ratio = int8_counter/sub_tensor_count
                f.writelines(f'int4/int8: {int4_counter:>8}/{int8_counter:>8} ({int4_ratio*100:5.2f}%/{int8_ratio*100:5.2f}%)\n')
    # ----------------------------------------------------------
    with open(f'spark_intRatio_{method}.txt', 'a') as f:
        end_time = time.time()
        duration = end_time - start_time
        hour = duration // 3600
        minute = (duration % 3600) // 60
        second = duration % 60
        f.writelines(f'>>>RUNNING TIME: {int(hour)}h-{int(minute)}m-{int(second)}s\n\n')
                                




