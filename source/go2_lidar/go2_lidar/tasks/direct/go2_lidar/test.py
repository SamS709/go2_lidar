import torch

cmd = torch.tensor([[1.0,1.0,1.0], [2.0,2.0,2.0]])
s = torch.tensor([0.1,0.2,0.4])
print(cmd * s)