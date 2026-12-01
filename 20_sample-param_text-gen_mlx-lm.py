'''
Configurare i parametri di campionamento e generazione del testo (temperature, repetition_penalty) utilizzando mlx-lm
---------------------------------------------------------------------------------------------------------------------

Quando si esegue l'inferenza di un Large Language Model con il pacchetto mlx-lm
(sia da riga di comando che tramite script Python),
la qualità, la creatività e la coerenza del testo generato
dipendono in modo cruciale dai parametri di campionamento (sampling parameters).

Vedi immagine nell'altro file



1. I Parametri Chiave in mlx-lm
-------------------------------

La funzione generate di mlx-lm accetta diversi argomenti avanzati
per controllare la distribuzione di probabilità dei token predetti:

1. 'temp' in make_sampler(temp=0.2, top_p=0.95) (float):
    Controlla il livello di "creatività" o casualità.
    - Valori bassi (es. 0.1 - 0.3): Appiattiscono e rendono più deterministica la scelta,
      favorendo risposte focalizzate, fattuali e ripetibili (ideali per codice o task tecnici).
    - Valori alti (es. 0.8 - 1.2): Aumentano la diversità e la variabilità lessicale
      (utili per scrittura creativa). Se impostata a 0, il campionamento diventa puramente greedy
      (viene scelto sempre il token con probabilità massima).

2. 'top_p' in make_sampler(temp=0.2, top_p=0.95) o Nucleus Sampling (float):
    Filtra lo spazio dei token candidati considerando solo quelli la cui probabilità cumulata raggiunge la soglia 'p'
    (es. 0.9 considera solo il sottoinsieme di token che copre il 90% della probabilità totale,
    scartando la "coda" di parole improbabili o sconnesse).

3. 'repetition_penalty' (float) in make_logits_processors(repetition_penalty=1.1):
    Penalizza i token che sono già apparsi nel testo generato o nel prompt recente,
    scoraggiando i modelli a cadere in loop monotoni o a ripetersi all'infinito.
    - Valori tipici: Tra 1.0 (nessuna penalità) e 1.2 / 1.3 (penalità moderata).
      Valori troppo alti possono rendere il testo unnaturalmente forzato.

4. 'repetition_context_size' (int):
    Definisce la dimensione della finestra di contesto (numero di token recenti) da analizzare
    per applicare il repetition_penalty.



2. Esempio Pratico in Python con mlx-lm
---------------------------------------
Ecco come configurare questi parametri all'interno di uno script Python
quando si utilizza la funzione generate:
'''

print()

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler, make_logits_processors

# 1. Caricamento del modello e del tokenizer
model_path = "mlx-community/Llama-3.2-1B-Instruct-4bit"
model, tokenizer = load(model_path)

# 2. Definizione del prompt
prompt = "Scrivi una breve funzione in Python per calcolare la serie di Fibonacci."
formatted_prompt = f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

# Configurazione di temperature e top_p tramite make_sampler
sampler = make_sampler(temp=0.2, top_p=0.95)

# Configurazione della repetition_penalty tramite make_logits_processors
logits_processors = make_logits_processors(repetition_penalty=1.1)

# 3. Esecuzione della generazione con parametri personalizzati
print("Generazione in corso con parametri personalizzati...\n")
response = generate(
    model, 
    tokenizer, 
    prompt=formatted_prompt, 
    max_tokens=300,             # Lunghezza massima della risposta
    sampler=sampler,            # Oggetto sampler per temperatura e top_p
    logits_processors=logits_processors, # Gestione della penalità di ripetizione
    verbose=True                # Stampa in tempo reale i token e le statistiche di velocità
)   



print()



'''
3. Configurazione tramite CLI (Riga di Comando)
-----------------------------------------------

Se avvii l'inferenza o il server direttamente da terminale usando i comandi nativi di mlx-lm,
puoi passare i parametri come flag dedicati:

Bash
mlx_lm.generate \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --prompt "Spiega il concetto di memoria unificata." \
  --temp 0.7 \
  --top-p 0.9 \
  --repetition-penalty 1.15 \
  --max-tokens 250
'''
