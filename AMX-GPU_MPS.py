'''
Come lo Stack sfrutta AMX e GPU sull'M4 Per PyTorch (MPS)
--------------------------------------------------------
I carichi di lavoro pesanti di deep learning (come il training di reti convoluzionali o transformer)
vengono delegati alla GPU integrata e ai relativi core grafici tramite il framework Metal.

Per quanto riguarda l'AMX (Apple Matrix Coprocessor):
l'esecuzione a livello di CPU (quando non si usa la GPU) beneficia automaticamente
delle ottimizzazioni vettoriali e matriciali implementate da Apple nelle librerie Accelerate
e nei backend di PyTorch compilati per ARM64.

Per MLX:
MLX adotta un approccio basato su unified memory (zero-copy),
il che significa che i dati non devono essere copiati continuamente
tra la RAM di sistema e la VRAM della GPU.
Inoltre, MLX schedula dinamicamente le operazioni tra CPU (sfruttando l'AMX e le istruzioni vettoriali ARMv9)
e GPU a seconda di quale unità offra la latenza minore per quella specifica operazione.
'''

print()

# Verificare che PyTorch riconosca correttamente il dispositivo MPS
# -----------------------------------------------------------------

import torch

# Controlla se il backend MPS è disponibile
if torch.backends.mps.is_available():
    device = torch.device("mps")
    print("PyTorch sta usando il dispositivo GPU: MPS (Metal Performance Shaders)")
else:
    device = torch.device("cpu")
    print("MPS non disponibile, fallback su CPU.")

# Test rapido di creazione tensore su GPU
x = torch.randn(3, 3, device=device)
print("Tensore di test su MPS:\n", x)


# Testare il funzionamento di MLX con un semplice calcolo matriciale
# ------------------------------------------------------------------
print()

import mlx.core as mx

# Esegue un'operazione matriciale gestita dal motore di calcolo ottimizzato Apple
a = mx.random.normal((1000, 1000))
b = mx.random.normal((1000, 1000))
c = mx.matmul(a, b)

# Valuta esplicitamente il grafo computazionale (MLX usa la lazy evaluation)
mx.eval(c)
print("Matrice calcolata con successo tramite MLX. Shape:", c.shape)

print()


