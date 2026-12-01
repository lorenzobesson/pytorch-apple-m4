'''
Come configurare la KV Cache in mlx-lm per ridurre l'impatto sulla memoria unificata durante lunghe sessioni di chat
====================================================================================================================
Durante lunghe sessioni di chat con un Large Language Model (LLM),
la KV Cache (Key-Value Cache) rappresenta uno dei fattori critici per il consumo della memoria unificata.
La KV Cache memorizza i calcoli intermedi dei token precedenti
per evitare di ricalcolare l'intera storia della conversazione ad ogni nuova parola generata.
Tuttavia, all'aumentare della lunghezza del contesto (es. oltre 4.000 - 8.000 token),
lo spazio occupato dalla cache cresce in modo lineare,
rischiando di saturare la RAM disponibile (specialmente sui sistemi da 16GB).

Il framework mlx-lm offre strumenti nativi per gestire, limitare e quantizzare la KV Cache
in modo estremamente efficiente.



1. Come Funziona la KV Cache in MLX
-----------------------------------

In MLX, la cache viene gestita dinamicamente per ogni layer di attenzione del modello.
Quando la conversazione si allunga, la cache accumula tensori in virgola mobile (solitamente FP16 o BF16).

Per mitigare l'impatto sulla memoria unificata, mlx-lm consente di agire su due leve principali:
    - Bit-width della KV Cache (Quantizzazione):
    Ridurre la precisione dei valori salvati nella cache (es. a 8-bit o 4-bit).
    - Lunghezza Massima del Contesto (Context Window Limiting):
    Impostare un limite rigido ai token storici conservati.



2. Configurazione della KV Cache tramite CLI (Server o Generazione)
-------------------------------------------------------------------

Quando avvii il server API locale o esegui la generazione tramite riga di comando con mlx-lm,
puoi specificare parametri dedicati per la cache:
    - Abilitare la quantizzazione della KV Cache (es. a 8-bit):
    Riduce l'impronta di memoria della cache quasi della metà
    senza perdite sensibili di accuratezza nel contesto conversazionale.

Bash
mlx_lm.server \
  --model mlx-community/Llama-3.1-8B-Instruct-4bit \
  --kv-bits 8
  
Nota: In alcune versioni avanzate o configurazioni di mlx-lm,
è possibile spingersi anche a --kv-bits 4 per un risparmio ancora più aggressivo).



3. Configurazione della KV Cache in Python
------------------------------------------
Se stai sviluppando uno script personalizzato o gestendo una chat in Python utilizzando mlx-lm,
puoi configurare i parametri di generazione e gestione della cache
passando le opzioni al caricamento o alla funzione di generazione.

Ecco un esempio di come inizializzare una sessione di chat
controllando i parametri di cache e contesto:
'''

print()

from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

# 1. Caricamento del modello e del tokenizer
model, tokenizer = load("mlx-community/Llama-3.1-8B-Instruct-4bit")

# 2. Definizione della conversazione con storico esteso
messages = [
    {"role": "system", "content": "Sei un assistente tecnico esperto in Apple Silicon."},
    {"role": "user", "content": "Spiega i dettagli della memoria unificata."},
    # ... supponiamo di avere una lunga cronologia di messaggi qui ...
]

# Formattazione del prompt tramite il tokenizer template
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

# 3. Generazione con gestione ottimizzata
# Durante l'inferenza multi-turno, mlx-lm riutilizza automaticamente la KV cache 
# per i token già elaborati nei turni precedenti (Prefill Caching).
response = generate(
    model,
    tokenizer,
    prompt=prompt,
    max_tokens=300,
    verbose=True
)


print()


'''
4. Best Practice per Gestire la Memoria su 16GB di RAM
------------------------------------------------------
Svuotare periodicamente la cache di sistema:
Se noti che la memoria unificata rimane satura dopo chat molto lunghe,
puoi forzare il rilascio della cache Metal in Python richiamando:

Python
import mlx.core as mx
mx.metal.clear_cache()

Impostare finestre di contesto ragionevoli:
Per i modelli da 8B su 16GB di RAM,
mantenere una finestra di contesto attiva tra i 4.000 e gli 8.000 token
garantisce un margine di sicurezza ottimale contro il paging su SSD.
'''
