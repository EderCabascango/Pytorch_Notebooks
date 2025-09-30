import torch

# Creamos un tensor con gradientes activados
x = torch.tensor(2.0, requires_grad=True)

# Definimos una función sencilla: y = x^2 + 3x + 1
y = x**2 + 3*x + 1

print("Valor de y:", y.item())

# Calculamos derivada (dy/dx)
y.backward()

print("Gradiente en x:", x.grad.item())
