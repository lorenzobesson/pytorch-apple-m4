'''
Come strutturare un DataLoader personalizzato ed efficiente per il training con MLX

Poiché MLX utilizza la lazy evaluation,
un DataLoader efficiente deve preparare i batch in modo pulito
sfruttando i generatori Python e i tensori MLX senza causare overhead di copia tra CPU e memoria.

Ecco un esempio di DataLoader personalizzato orientato alle performance per MLX:
'''

print()

import mlx.core as mx
import numpy as np

class MLXDataLoader:
    def __init__(self, data, targets, batch_size=32, shuffle=True):
        self.data = mx.array(data)
        self.targets = mx.array(targets)
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_samples = data.shape[0]

    def __iter__(self):
        self.indices = np.arange(self.num_samples)
        if self.shuffle:
            np.random.shuffle(self.indices)
        self.idx = 0
        return self

    def __next__(self):
        if self.idx >= self.num_samples:
            raise StopIteration
        
        batch_indices = self.indices[self.idx : self.idx + self.batch_size]
        self.idx += self.batch_size
        
        # Estrazione dei batch direttamente nello spazio di memoria unificata
        batch_x = self.data[batch_indices]
        batch_y = self.targets[batch_indices]
        
        return batch_x, batch_y

# Esempio d'uso del DataLoader
X_dummy = np.random.randn(1000, 2048).astype(np.float32)
y_dummy = np.random.randint(0, 10, (1000,)).astype(np.int32)

loader = MLXDataLoader(X_dummy, y_dummy, batch_size=64, shuffle=True)

for batch_x, batch_y in loader:
    # I batch sono pronti per essere passati al modello MLX
    # (eseguire mx.eval() o il calcolo del gradiente all'interno del training loop)
    break

print("DataLoader MLX inizializzato e testato con successo!")



print()