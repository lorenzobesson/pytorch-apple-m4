'''
Ottimizzazione avanzata e sull'ecosistema di calcolo su Apple Silicon (M4).
===========================================================================
Come implementare il Training in Mixed Precision (FP16/BF16) con PyTorch su MPS

L'utilizzo della precisione mista (Mixed Precision) consente di eseguire i calcoli
con formati a virgola mobile ridotta (principalmente Float16 o Bfloat16)
sfruttando le unità vettoriali e i core dedicati,
riducendo drasticamente il consumo di memoria unificata e accelerando il training.

In PyTorch, su dispositivi compatibili come MPS, si utilizza il contesto torch.autocast
'''
print()

import torch
import torch.nn as nn
import torch.optim as optim

# Configurazione dispositivo
device = torch.device("mps")

# Modello e ottimizzatore di esempio
model = nn.Sequential(
    nn.Linear(2048, 4096),
    nn.GELU(),
    nn.Linear(4096, 1000)
).to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# Dati di input e target fittizi
inputs = torch.randn(64, 2048, device=device)
targets = torch.randint(0, 1000, (64,), device=device)

# --- TRAINING STEP IN MIXED PRECISION ---
optimizer.zero_grad()

# Attivazione del contesto autocast specificando il tipo di dtype (float16 o bfloat16)
with torch.autocast(device_type="mps", dtype=torch.float16):
    outputs = model(inputs)
    loss = criterion(outputs, targets)

# Backward pass e step di ottimizzazione
loss.backward()
optimizer.step()

print(f"Step completato con successo in Mixed Precision! Loss: {loss.item():.4f}")

print()