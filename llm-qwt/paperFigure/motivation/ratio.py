import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.patches as patches
from matplotlib.ticker import PercentFormatter
import torch

# 绘图
fig, ax = plt.subplots(figsize=(4, 2), dpi=300)
colors = [(70/255, 120/255, 142/255), (120/255, 183/255, 201/255), (187/255, 151/255, 39/255), (50/255, 184/255, 151/255), (199/255, 109/255, 162/255)]
# 移动底部的spine（x轴），保持x轴在y=0处
# ax.spines['bottom'].set_position(('data', 0))
# 设置x轴刻度标签和旋转角度
# plt.yticks(np.arange(0, 110, 25))


ratio_tensor = torch.tensor([[0.025646, 0.503636, 0.470718], 
                            [0.072891, 0.633725, 0.293383], 
                            [0.181959, 0.596077, 0.221964]]) # Qwen2.5
ratio_tensor = ratio_tensor.T # int4, int6, int8

xticks = torch.arange(ratio_tensor.shape[1])
bar_width = 0.4
ax.barh(xticks, ratio_tensor[0], bar_width, edgecolor='black', color=colors[1], linewidth=0.5, zorder=3, label='INT4')
ax.barh(xticks, ratio_tensor[1], bar_width, edgecolor='black', color=colors[2], linewidth=0.5, zorder=3, label='INT6', hatch='///', left=ratio_tensor[0])
ax.barh(xticks, 1-(ratio_tensor[0]+ratio_tensor[1]), bar_width, edgecolor='black', color=colors[0], linewidth=0.5, left=ratio_tensor[0]+ratio_tensor[1], zorder=3, label='INT8')

ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0, symbol=''))
ax.invert_yaxis() 
# ax.set_yticklabels([])  # 删掉文字，但刻度线还在
ax.set_yticks(xticks)
ax.set_yticklabels(['Qwen2.5-0.5B', 'Qwen2.5-1.5B', 'Qwen2.5-7B'], rotation=0, fontsize=9)
plt.xlabel('Percentage (%)', fontsize=9)
ax.tick_params(axis='x', labelsize=9)
# 或者
ax.tick_params(axis='both', which='major', bottom=False, left=False)
ax.legend(loc='upper right', ncol=1)


plt.tight_layout()
# fig.subplots_adjust(left=0.18, right=0.96, top=0.95, bottom=0.23)
plt.savefig(f'aaa.png')
plt.savefig(f'ratio.pdf')