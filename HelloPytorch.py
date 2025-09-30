import torch

# 1. Crear tensores
x = torch.tensor([1, 2, 3])
print("Tensor 1D:", x)

y = torch.tensor([[1, 2], [3, 4]])
print("\nTensor 2D:\n", y)

# 2. Operaciones
print("\nSuma:", x + 2)
print("Multiplicación:", y * 3)

# 3. Tensores aleatorios
rand_tensor = torch.rand(2, 3)  # 2 filas, 3 columnas
print("\nTensor aleatorio:\n", rand_tensor)

# 4. GPU (si está disponible)
if torch.cuda.is_available():
    x = x.to("cuda")
    print("\nTensor en GPU:", x)
else:
    print("\n⚠️ No tienes GPU, seguimos en CPU.")
