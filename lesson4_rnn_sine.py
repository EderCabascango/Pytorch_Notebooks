import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

# 1. Generar datos (onda seno)
np.random.seed(42)
x = np.linspace(0, 100, 1000)
y = np.sin(x)

# Convertir a tensores
data = torch.tensor(y, dtype=torch.float32).view(-1, 1)

# 2. Crear dataset con ventanas deslizantes
def create_sequences(data, seq_length):
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        x_seq = data[i:i+seq_length]
        y_seq = data[i+seq_length]
        xs.append(x_seq)
        ys.append(y_seq)
    return torch.stack(xs), torch.stack(ys)

seq_length = 50
X, Y = create_sequences(data, seq_length)

# 3. Definir RNN
class RNNModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=32, output_size=1):
        super(RNNModel, self).__init__()
        self.rnn = nn.RNN(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])  # solo última salida
        return out

model = RNNModel()

# 4. Entrenamiento
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

epochs = 20
for epoch in range(epochs):
    for i in range(len(X)):
        x_batch = X[i].unsqueeze(0)                 # (1, seq_len, 1) -> ✅ 3D
        y_batch = Y[i].unsqueeze(0)

        y_pred = model(x_batch)
        loss = criterion(y_pred, y_batch)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# 5. Predicción futura
model.eval()
preds = []
input_seq = X[0].unsqueeze(0)

for _ in range(200):
    with torch.no_grad():
        pred = model(input_seq)
        preds.append(pred.item())
        next_input = pred.unsqueeze(-1)             # (1, 1, 1)
        input_seq  = torch.cat((input_seq[:, 1:, :], next_input), dim=1)

# 6. Visualizar
plt.figure(figsize=(10,5))
plt.plot(y, label="Onda real")
plt.plot(range(seq_length, seq_length+len(preds)), preds, label="Predicción RNN")
plt.legend()
plt.title("Predicción de serie temporal con RNN simple")
plt.show()
