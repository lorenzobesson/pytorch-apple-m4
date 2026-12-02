"""
Come monitorare l'utilizzo della memoria e i tempi di esecuzione dei grafi computazionali in MLX
------------------------------------------------------------------------------------------------

A differenza dei framework tradizionali, la natura asincrona e basata su lazy evaluation di MLX
richiede strumenti specifici per capire quanto tempo impiegano effettivamente i calcoli e quanta memoria unificata viene consumata.

Monitoraggio dei tempi con mx.eval():
Poiché MLX rimanda il calcolo al momento della valutazione esplicita,
per misurare il tempo reale bisogna racchiudere l'esecuzione tra un mx.eval()
e la misurazione del tempo (time.perf_counter()).

Monitoraggio della memoria:
MLX fornisce funzioni dedicate nel modulo mlx.core.metal
per tracciare lo stato della memoria unificata allocata dal motore Metal:
"""

print()

import mlx.core as mx

# Esempio di monitoraggio della memoria attiva in MLX
print(
    f"Memoria attiva (Active Memory): {mx.metal.get_active_memory() / 1024 / 1024:.2f} MB"
)
print(f"Memoria picco (Peak Memory): {mx.metal.get_peak_memory() / 1024 / 1024:.2f} MB")

# Per pulire la cache e rilasciare memoria inutilizzata
mx.metal.clear_cache()


print()
