import torch

# 模拟你的自定义函数：每次调用返回一个二维张量
def get_2d_tensor():
    """
    模拟生成二维张量的函数（你可以替换为实际业务逻辑）
    返回示例：shape=(行数, 列数)，比如 (3, 4)
    """
    # 随机生成 3行4列 的二维张量（仅作示例，替换为你的实际逻辑）
    return torch.randn(3, 4)

# 核心逻辑：循环调用n次并拼接为三维张量
def collect_3d_tensor(n):
    """
    循环调用n次get_2d_tensor，将结果拼接为三维张量并保存
    :param n: 循环次数
    :return: 三维张量（shape=(n, 行数, 列数)）
    """
    # 初始化一个列表存储每次的二维张量（列表追加效率高于张量直接拼接）
    tensor_list = []
    
    # 循环调用n次函数
    for i in range(n):
        # 调用函数获取二维张量
        two_d_tensor = get_2d_tensor()
        # 将二维张量添加到列表
        tensor_list.append(two_d_tensor)
        # 可选：打印进度（便于调试）
        print(f"已获取第 {i+1}/{n} 个二维张量，shape: {two_d_tensor.shape}")
    
    # 将列表中的二维张量拼接为三维张量（核心步骤）
    three_d_tensor = torch.stack(tensor_list, dim=0)
    
    # 保存三维张量到文件（支持多种格式）
    # 方式1：保存为 PyTorch 专用格式（推荐，保留张量属性）
    torch.save(three_d_tensor, "3d_tensor.pt")
    # 方式2：保存为 NumPy 格式（跨库兼容）
    three_d_tensor_np = three_d_tensor.numpy()
    import numpy as np
    np.save("3d_tensor.npy", three_d_tensor_np)
    
    return three_d_tensor

# 调用示例：循环5次
if __name__ == "__main__":
    n = 5  # 循环次数
    result = collect_3d_tensor(n)
    print(f"\n最终三维张量 shape: {result.shape}")  # 输出：torch.Size([5, 3, 4])
    print("三维张量已保存为 3d_tensor.pt 和 3d_tensor.npy")