"""
Script Python interattivo per gestire una sessione di chat continua con mlx-lm
e monitorare il consumo di memoria unificata.
==============================================================================

Ecco uno script Python interattivo completo e pronto all'uso.
Questo script gestisce una sessione di chat continua multi-turno con un modello quantizzato
(come Llama 3.2 o Llama 3.1) utilizzando il pacchetto mlx-lm,
sfruttando la gestione nativa della cronologia
e monitorando in tempo reale il consumo della memoria unificata (memoria attiva e picco Metal)
ad ogni turno di conversazione.

Caratteristiche Principali dello Script:
- Cronologia Persistente (messages):
  Mantiene lo storico della conversazione ad ogni turno
  e applica automaticamente il template di chat nativo del modello.

- Streaming in Tempo Reale:
  Sfrutta il parametro verbose=True di mlx-lm per mostrare i token sullo schermo
  mentre vengono generati dalla GPU.

- Monitoraggio della Memoria (mx.metal):
  Subito dopo ogni risposta, la funzione print_memory_stats()
  interroga direttamente l'API Metal di Apple Silicon per mostrarti l'occupazione esatta della memoria unificata,
  permettendoti di tenere sotto controllo l'impatto della KV cache e dei turni di chat prolungati.

Aggiungere un comando speciale (come /reset o /clear) all'interno dello script di chat interattiva
permette di azzerare la cronologia della conversazione e di liberare esplicitamente la memoria Metal e la KV cache
senza dover chiudere e riavviare lo script Python.
Basta intercettare l'input dell'utente prima di inviarlo al modello:
se corrisponde al comando di reset, si ripristina la lista dei messaggi al solo system prompt iniziale
e si invoca mx.metal.clear_cache() per rilasciare la memoria allocata dalla GPU.
"""

print()

import time

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler


def print_memory_stats():
    """Stampa lo stato attuale e di picco della memoria unificata Metal."""
    active_mb = mx.metal.get_active_memory() / (1024 * 1024)
    peak_mb = mx.metal.get_peak_memory() / (1024 * 1024)
    print(f"📊 [Memoria Metal] Attiva: {active_mb:.2f} MB | Picco: {peak_mb:.2f} MB")


def main():
    # Modello consigliato per sistemi con 16GB di RAM (es. Llama-3.2-3B o Llama-3.1-8B quantizzato a 4-bit)
    model_path = "mlx-community/Llama-3.2-3B-Instruct-4bit"

    print(f"🔄 Caricamento del modello '{model_path}' in corso...")
    start_load = time.perf_counter()

    # Caricamento del modello e del tokenizer
    model, tokenizer = load(model_path)

    end_load = time.perf_counter()
    print(f"✅ Modello caricato con successo in {end_load - start_load:.2f} secondi!\n")

    # --- CONFIGURAZIONE MODULARE DEI PARAMETRI (NUOVA API MLX) ---
    # 1. Sampler per temperatura e nucleus sampling (top_p)
    sampler = make_sampler(temp=0.7, top_p=0.9)

    # 2. Logits Processors per la penalità di ripetizione e la dimensione del contesto
    logits_processors = make_logits_processors(
        repetition_penalty=1.1, repetition_context_size=20
    )
    # -------------------------------------------------------------

    print_memory_stats()
    print("\n" + "=" * 60)
    print(
        "🤖 CHAT INTERATTIVA MLX-LM (Digita '/reset' per pulire la cache, 'exit' per uscire)"
    )
    print("=" * 60 + "\n")

    # Inizializzazione della cronologia dei messaggi
    messages = [
        {
            "role": "system",
            "content": "Sei un assistente AI utile, conciso e intelligente, in esecuzione locale su Mac Apple Silicon.",
        }
    ]

    while True:
        try:
            # Input utente
            user_input = input("\n👤 Tu: ").strip()

            if user_input.lower() in ["exit", "quit", "esci"]:
                print("\n👋 Chiusura della sessione. A presto!")
                break

            # Comando speciale di reset e pulizia cache
            if user_input.lower() in ["/reset", "/clear", "reset"]:
                messages = [
                    {
                        "role": "system",
                        "content": "Sei un assistente AI utile, conciso e intelligente, in esecuzione locale su Mac Apple Silicon.",
                    }
                ]
                mx.metal.clear_cache()
                print(
                    "\n🧹 [Sistema] Cronologia resettata e KV Cache Metal liberata con successo!"
                )
                print_memory_stats()
                continue

            if not user_input:
                continue

            # Aggiunta del messaggio dell'utente alla cronologia
            messages.append({"role": "user", "content": user_input})

            # Formattazione del prompt con il chat template nativo del modello
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            print("\n🤖 Assistente: ", end="", flush=True)

            # Generazione della risposta passando sampler e logits_processors
            response = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=512,
                sampler=sampler,
                logits_processors=logits_processors,
                verbose=True,
            )

            # Aggiunta della risposta dell'assistente alla cronologia
            messages.append({"role": "assistant", "content": response})

            print("\n")
            print_memory_stats()
            print("-" * 60)

        except KeyboardInterrupt:
            print("\n\n👋 Sessione interrotta dall'utente. Uscita in corso...")
            break
        except (RuntimeError, ValueError, OSError) as e:
            print(f"\n❌ Si è verificato un errore: {e}")
            break


if __name__ == "__main__":
    main()


print()
