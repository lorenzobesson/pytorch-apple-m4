'''
Come applicare la quantizzazione a 4-bit (INT4) con MLX

La quantizzazione a 4-bit comprime i pesi del modello
convertendo i parametri a virgola mobile (FP16/FP32) in interi a 4-bit.
Su MLX questo processo è nativo e permette di ridurre l'ingombro di memoria di circa il 75%
preservando quasi intatta l'accuratezza del modello.

Ecco come quantizzare un modello esistente (o i suoi layer lineari) direttamente in MLX
'''

print()

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

# 1. Creazione di un modello di esempio con layer lineari
model = nn.Sequential(
    nn.Linear(2048, 4096),
    nn.ReLU(),
    nn.Linear(4096, 1000)
)

# 2. Applicazione della quantizzazione a 4-bit ai layer lineari del modello
# group_size=64 e bits=4 sono i parametri standard per un bilanciamento ottimale tra compressione e precisione
nn.quantize(model, group_size=64, bits=4)

print("Modello quantizzato a 4-bit con successo!")
print(f"Parametri compressi pronti per l'inferenza a ridotto consumo di memoria unificata.")


print()