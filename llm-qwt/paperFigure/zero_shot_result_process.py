import torch

W4A8   = torch.tensor([70.08, 43.86, 73.87 , 78.40, 67.32, 73.79])
SMX4   = torch.tensor([26.43, 27.05, 26.13 , 49.40, 49.80, 38.93])
MXFP4  = torch.tensor([66.84, 41.47, 70.49 , 76.61, 64.01, 72.51])
Sqz    = torch.tensor([58.50, 36.60, 66.05 , 72.63, 61.33, 68.50])
SqzAct = torch.tensor([70.08, 42.06, 71.99 , 77.37, 68.27, 71.87])
# print(W4A8.mean().item())
# print(SMX4.mean().item())
# print(MXFP4.mean().item())
# print(Sqz.mean().item())
# print(SqzAct.mean().item())
SqzAct0 = (W4A8 - SqzAct) / W4A8
SMX40 = (W4A8 - SMX4) / W4A8
MXFP40 = (W4A8 - MXFP4) / W4A8
print('==================================')

W4A8   = torch.tensor([74.92, 48.63, 75.42 , 76.39, 70.40, 74.77])
SMX4   = torch.tensor([25.00, 27.13, 26.03 , 50.18, 48.86, 40.67])
MXFP4  = torch.tensor([71.42, 46.08, 73.53 , 77.48, 68.19, 72.84])
Sqz    = torch.tensor([56.57, 36.52, 62.85 , 71.06, 61.64, 68.96])
SqzAct = torch.tensor([72.35, 48.55, 73.84 , 78.40, 71.59, 79.36])
# print(W4A8.mean().item())
# print(SMX4.mean().item())
# print(MXFP4.mean().item())
# print(Sqz.mean().item())
# print(SqzAct.mean().item())
SqzAct1 = (W4A8 - SqzAct) / W4A8
SMX41 = (W4A8 - SMX4) / W4A8
MXFP41 = (W4A8 - MXFP4) / W4A8
print('==================================')

W4A8   = torch.tensor([76.60, 49.40, 79.04 , 81.07, 71.43, 74.01])
SMX4   = torch.tensor([26.39, 27.22, 25.69 , 49.18, 49.33, 40.06])
MXFP4  = torch.tensor([74.03, 46.67, 75.87 , 78.94, 69.06, 73.49])
Sqz    = torch.tensor([68.69, 42.92, 74.05 , 77.26, 68.27, 63.64])
SqzAct = torch.tensor([78.41, 50.26, 79.80 , 80.79, 73.72, 75.02])
# print(W4A8.mean().item())
# print(SMX4.mean().item())
# print(MXFP4.mean().item())
# print(Sqz.mean().item())
# print(SqzAct.mean().item())
SqzAct2 = (W4A8 - SqzAct) / W4A8
SMX42 = (W4A8 - SMX4) / W4A8
MXFP42 = (W4A8 - MXFP4) / W4A8

print('SMX4', (SMX40 + SMX41 + SMX42).mean() / 3)
print('MXFP4', (MXFP40 + MXFP41 + MXFP42).mean() / 3)
print('SqzAct', (SqzAct0 + SqzAct1 + SqzAct2).mean() / 3)
print('SqzAct', (SqzAct0 + SqzAct1 + SqzAct2) / 3)
