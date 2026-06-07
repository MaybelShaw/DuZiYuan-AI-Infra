import torch


def solve(image: torch.Tensor, width: int, height: int):
    image = image.view(-1, 4)
    image[:, :3] = ~image[:, :3]
