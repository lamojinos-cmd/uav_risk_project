import torch

print("Torch version:", torch.__version__)
x = torch.randn(2, 3)
print("Tensor:", x)
print("CUDA available:", torch.cuda.is_available())
