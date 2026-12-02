"""
Monitoraggio avanzato dei grafi computazionali e della memoria in MLX
---------------------------------------------------------------------

A differenza dei framework tradizionali,
la gestione della memoria in MLX è dinamica e sfrutta la lazy evaluation.
Per analizzare con precisione millimetrica l'occupazione di memoria e il tempo di esecuzione di un blocco di calcolo,
si utilizzano le funzioni del modulo mx.metal:
"""

print()

import time

import mlx.core as mx

# 1. Pulisce la cache Metal prima di iniziare
mx.metal.clear_cache()

# 2. Definizione di un'operazione pesante (es. moltiplicazione matriciale massiccia)
a = mx.random.normal((4096, 4096))
b = mx.random.normal((4096, 4096))

start_time = time.perf_counter()

# Esecuzione del calcolo (il grafo viene costruito)
c = mx.matmul(a, b)

# FORZATURA DELLA VALUTAZIONE: fondamentale in MLX per misurare il tempo reale
mx.eval(c)

end_time = time.perf_counter()

# 3. Raccolta metriche di memoria Metal
active_mem_mb = mx.metal.get_active_memory() / (1024 * 1024)
peak_mem_mb = mx.metal.get_peak_memory() / (1024 * 1024)

print(f"⏱️ Tempo di esecuzione (con eval): {(end_time - start_time) * 1000:.2f} ms")
print(f"📊 Memoria Metal Attiva: {active_mem_mb:.2f} MB")
print(f"🚀 Picco di Memoria Metal: {peak_mem_mb:.2f} MB")


print()
