import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt

# 1. Dataset artificial (dos lunas)
X, y = make_moons(n_samples=200, noise=0.2, random_state=42)
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.long)

# 2. Definir MLP
class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(2, 16),   # entrada 2 -> capa oculta 16
            nn.ReLU(),
            nn.Linear(16, 16),
            nn.ReLU(),
            nn.Linear(16, 2)    # salida 2 clases
        )

    def forward(self, x):
        return self.layers(x)

model = MLP()

# 3. Pérdida y optimizador
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# 4. Entrenamiento
epochs = 1000
for epoch in range(epochs):
    y_pred = model(X)
    loss = criterion(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch+1) % 200 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# 5. Probar el modelo
with torch.no_grad():
    y_pred_class = torch.argmax(model(X), dim=1)
    accuracy = (y_pred_class == y).float().mean()
    print(f"\nPrecisión en entrenamiento: {accuracy:.2f}")

# 6. Visualización de fronteras de decisión
import numpy as np
xx, yy = np.meshgrid(np.linspace(-2, 3, 100), np.linspace(-1.5, 2, 100))
grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
with torch.no_grad():
    Z = torch.argmax(model(grid), dim=1).reshape(xx.shape)

plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdBu)
plt.scatter(X[:,0], X[:,1], c=y, cmap=plt.cm.RdBu, edgecolor="k")
plt.title("Frontera de decisión aprendida por MLP")
plt.show()
