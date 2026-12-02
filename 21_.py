"""
Monitoraggio e benchmark le prestazioni di generazione in tokens/s utilizzando mlx-lm
=====================================================================================

Monitorare e misurare la velocità di generazione in token al secondo (tok/s) è fondamentale
per valutare l'efficienza dei Large Language Models in esecuzione locale su Apple Silicon (come il MacBook Air M4).
Il pacchetto mlx-lm offre strumenti nativi sia da riga di comando che in Python
per tracciare con precisione sia la fase di prompt processing (prefill) sia la fase di generazione vera e propria (decoding).


1. Benchmark Tramite CLI (Comando Nativo di mlx-lm)
---------------------------------------------------

Il modo più rapido e rigoroso per eseguire un test di velocità standardizzato
è utilizzare lo script di benchmark integrato in mlx-lm.
Questo comando misura automaticamente il tempo di elaborazione del prompt e la velocità di generazione dei token:

Bash
mlx_lm.benchmark \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --prompt "Spiega il funzionamento della memoria unificata in Apple Silicon." \
  --max-tokens 200
  
Cosa restituisce l'output:
    - Prompt Throughput:
      Velocità con cui il modello elabora il prompt iniziale (misurata in token/s).

    - Generation Throughput:
      La velocità effettiva di scrittura della risposta, espressa in token al secondo (tok/s),
      che sul chip M4 risulta particolarmente elevata grazie all'ampiezza della banda di memoria unificata.



2. Monitoraggio in Tempo Reale tramite Python (verbose=True)
------------------------------------------------------------
Se stai eseguendo l'inferenza all'interno di uno script Python personalizzato usando la funzione 'generate',
puoi attivare il parametro verbose=True per stampare in automatico le statistiche dettagliate al termine della generazione:
"""

print()

from mlx_lm import generate, load

# 1. Caricamento del modello e del tokenizer
model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")

# 2. Definizione del prompt
prompt = "Scrivi una breve introduzione all'intelligenza artificiale locale."
formatted_prompt = f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

# 3. Generazione con verbosità attiva per le metriche
response = generate(
    model,
    tokenizer,
    prompt=formatted_prompt,
    max_tokens=150,
    verbose=True,  # Stampa token generati e metriche finali di velocità (tok/s)
)


print()


"""
3. Misurazione Programmatica in Python (Custom Benchmark)
---------------------------------------------------------

Se desideri estrarre le metriche in modo programmatico per salvarle in un log o analizzarle,
puoi calcolare il tempo trascorso e il numero di token generati utilizzando il tokenizer:
"""

print()

import time

from mlx_lm import generate, load

model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")

prompt = "Quali sono i vantaggi di MLX su Apple Silicon?"
input_ids = tokenizer.encode(prompt)

start_time = time.perf_counter()

# Generazione silenziosa (verbose=False)
output = generate(model, tokenizer, prompt=prompt, max_tokens=100, verbose=False)

end_time = time.perf_counter()
elapsed_time = end_time - start_time

# Conteggio dei token generati
output_ids = tokenizer.encode(output)
num_generated_tokens = len(output_ids)

tokens_per_second = num_generated_tokens / elapsed_time

print(f"Token generati: {num_generated_tokens}")
print(f"Tempo impiegato: {elapsed_time:.2f} secondi")
print(f"Velocità di generazione: {tokens_per_second:.2f} tok/s")


print()
