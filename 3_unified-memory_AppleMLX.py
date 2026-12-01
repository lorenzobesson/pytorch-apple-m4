'''
Ottimizzazione avanzata e sull'ecosistema di calcolo su Apple Silicon (M4).
===========================================================================
Come ottimizzare l'uso della memoria unificata tramite l'architettura nativa di Apple MLX

Se desideri sfruttare al massimo l'architettura MLX per la gestione dei dati e dei modelli
sul tuo chip M4, ecco una guida pratica su come strutturare il codice
per evitare colli di bottiglia nella memoria unificata

Suggerimento di ottimizzazione:
Quando lavori con MLX su sequenze o grandi dataset,
sfrutta sempre i generatori di iterazione e chiama "mx.eval()"
solo alla fine dei blocchi logici principali o dei batch di aggiornamento
per consentire al motore di ottimizzare la fusione dei kernel hardware.
'''

print()

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

# 1. Definizione di un modello semplice in MLX
class MLXModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        
    def __call__(self, x):
        # In MLX si usa __call__ anziché forward
        x = mx.maximum(self.linear1(x), 0.0) # ReLU
        return self.linear2(x)

# Inizializzazione
input_dim, hidden_dim, output_dim = 2048, 4096, 1000
model = MLXModel(input_dim, hidden_dim, output_dim)

# Generazione dati con MLX (allocati direttamente nello spazio unificato)
inputs = mx.random.normal((64, input_dim))
targets = mx.random.randint(0, output_dim, (64,))

def loss_fn(model, x, y):
    logits = model(x)
    # Calcolo della loss cross-entropy
    return mx.mean(nn.losses.cross_entropy(logits, y))

# 2. Ottimizzazione tramite gradiente e valutazione pigra (Lazy Evaluation)
loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

optimizer = optim.Adam(learning_rate=1e-3)

# Esecuzione dell'aggiornamento
loss_val, grads = loss_and_grad_fn(model, inputs, targets)
optimizer.update(model, grads)

# 3. Forzatura della valutazione del grafo computazionale
mx.eval(model.parameters(), loss_val)

print(f"Step MLX completato. Loss valutata: {loss_val.item():.4f}")

print()