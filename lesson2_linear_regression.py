import torch
import torch.nn as nn
import torch.optim as optim

# 1. Datos sintéticos
X = torch.tensor([[1.0], [2.0], [3.0], [4.0]])  # Entrada
y = torch.tensor([[3.0], [5.0], [7.0], [9.0]])  # Salida esperada (2x + 1)

# 2. Definir el modelo (y_pred = Wx + b)
class LinearModel(nn.Module):
    def __init__(self):
        super(LinearModel, self).__init__()
        self.linear = nn.Linear(1, 1)  # entrada=1, salida=1

    def forward(self, x):
        return self.linear(x)

model = LinearModel()

# 3. Función de pérdida y optimizador
criterion = nn.MSELoss()  # error cuadrático medio
optimizer = optim.SGD(model.parameters(), lr=0.01)

# 4. Entrenamiento
epochs = 1000
for epoch in range(epochs):
    # Forward pass
    y_pred = model(X)
    loss = criterion(y_pred, y)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Mostrar cada 100 epochs
    if (epoch+1) % 100 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# 5. Probar el modelo
test_input = torch.tensor([[5.0]])
prediction = model(test_input).item()
print(f"\nPredicción para x=5: {prediction:.2f}")
