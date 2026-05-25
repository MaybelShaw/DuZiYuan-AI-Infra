import torch

def solve(A:torch.Tensor,B:torch.Tensor,C:torch.Tensor):
    C.copy_(A+B)