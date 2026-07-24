import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.patches as patches
from matplotlib.ticker import PercentFormatter
import torch

scale = 200
w4a8_mse = torch.tensor([
    [0.00633, 0.00355, 0.00956, 0.04170, 0.08214, 0.03137, 0.03125, 0.06620, 0.04944, 0.25129],
    [0.28481, 0.07083, 0.25910, 0.60854, 0.38643, 0.74272, 0.90071, 0.35392, 0.59873, 0.67430],
    [0.29603, 0.02461, 0.04861, 0.03437, 0.11316, 0.17400, 0.22700, 0.24992, 0.08383, 0.14047]
])

clamp_mse = torch.tensor([
    [0.02046, 0.01895, 0.03306, 0.05858, 0.13995, 0.04417, 0.04323, 0.08769, 0.14919, 0.40278],
    [0.50920, 0.19383, 0.59399, 0.78560, 0.71271, 0.98046, 1.24329, 0.69184, 0.78632, 1.18271],
    [1.02602, 0.12105, 0.23298, 0.13787, 0.31179, 0.48415, 0.53927, 0.61943, 0.30814, 0.50237]
])

qwt_mse = torch.tensor([
    [0.01307, 0.01598, 0.01695, 0.01816, 0.02003, 0.02199, 0.04214, 0.07353, 0.13625, 0.25384],
    [0.10024, 0.11540, 0.11509, 0.12607, 0.13607, 0.14980, 0.15550, 0.18162, 0.27910, 0.48540],
    [0.03932, 0.04805, 0.05805, 0.06247, 0.07247, 0.08247, 0.09983, 0.12466, 0.22359, 0.34875]
])

# 绘图
fig, ax = plt.subplots(figsize=(4, 4), dpi=300, constrained_layout=True)
colors = [(70/255, 120/255, 142/255), (120/255, 183/255, 201/255), (187/255, 151/255, 39/255), (50/255, 184/255, 151/255), (199/255, 109/255, 162/255)]
# 移动底部的spine（x轴），保持x轴在y=0处
# ax.spines['bottom'].set_position(('data', 0))
# 设置x轴刻度标签和旋转角度
# ax.set_ylabel('Percentage (%)')
# ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0, symbol=''))

xticks = torch.arange(w4a8_mse.size(1))
ax.set_xticks(xticks)
# ax.set_xticklabels([f'{dut}' for dut in ['W4A4', 'W4A8'] * 3], rotation=45, fontsize=8)
# ax.tick_params(axis='y', labelsize=8)

sqz_label = ['Sqz-0.5B', 'Sqz-1.5B', 'Sqz-7B']
sqzComp_label = ['Sqz+Comp-0.5B', 'Sqz+Comp-1.5B', 'Sqz+Comp-7B']
ax.plot(xticks, w4a8_mse[0] / w4a8_mse[0], color='#d43f3b', marker="o", markeredgecolor='black', markersize='6', markeredgewidth=0.2, zorder=1, linewidth=1.5, label='Baseline (INT8)')
for i in [0, 2]:
    ax.plot(xticks, clamp_mse[i] / w4a8_mse[i], color=colors[i], marker="^", markeredgecolor='black', markersize=6, markeredgewidth=0.2, zorder=2, linewidth=1.5, label=sqz_label[i])
    ax.plot(xticks, qwt_mse[i] / w4a8_mse[i], color=colors[i], marker="s", markeredgecolor='black', markersize=6, markeredgewidth=0.2, zorder=2, linewidth=1.5, label=sqzComp_label[i])
# plt.legend(loc='upper center', bbox_to_anchor=(0.71, 1), ncol=2, handlelength=1.2, columnspacing=1, handletextpad=0.3)
plt.legend(loc='best')

ax.set_xticks(xticks)
ax.set_xticklabels([f'{dut}' for dut in np.arange(4, 23, 2)], rotation=0)
ax.set_ylabel('Normalized MSE', labelpad=1)
ax.set_xlabel('Block in Qwen2.5')
ax.set_ylim(0, 6)
plt.yticks(np.arange(0, 7, 2))


# an1 = ax.annotate(' ', xy=(4, clamp_mse[2, 4]/w4a8_mse[2, 4]), xycoords='data',
#                    ha="center", va="center")

an2 = ax.annotate(' ', xy=(4, clamp_mse[2, 4]/w4a8_mse[2, 4]),
                   xytext=(4.15, 0.84), textcoords='data',
                   ha="center", va="center",
                   arrowprops=dict(
                       patchB=None,   # 不再依赖 an1 的 bbox
                       connectionstyle="arc3,rad=-0.4",
                        arrowstyle="->",
                        edgecolor="#d43f3b",   # 线段颜色
                        facecolor="#d43f3b",  # 箭头填充颜色
                        lw=1.8
    ))

an3 = ax.annotate(' ', xy=(4, qwt_mse[2, 4]/w4a8_mse[2, 4]), zorder=1, 
                   xytext=(3.85, clamp_mse[2, 4]/w4a8_mse[2, 4]+0.1), textcoords='data',
                   ha="center", va="center",
                   arrowprops=dict( 
                       patchB=None,   # 不再依赖 an1 的 bbox
                       connectionstyle="arc3,rad=-0.4",
                        arrowstyle="->",
                        edgecolor="#d43f3b",   # 线段颜色
                        facecolor="#d43f3b",  # 箭头填充颜色
                        lw=1.8
    ))
plt.text(3, 2.3, 'Sqz.',
         bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", boxstyle="round,pad=0"))
plt.text(
    2.2, 2, 'Cause Err.', color="black",
    bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", boxstyle="round,pad=0")
)
plt.text(4.7, 2, 'Compensation',)
# plt.text(4.7, 1.6, 'Improved Acc.', fontsize=7)
plt.text(
    4.7, 1.7, 'Improved Acc.', color="black",
    bbox=dict(facecolor="white", alpha=0.6, edgecolor="none", boxstyle="round,pad=0")
)



plt.savefig(f'aaa.png')
plt.savefig(f'mse.pdf')
# plt.savefig(f'mse.svg')