import time

import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler


def print_memory_stats():
    """Stampa lo stato attuale e di picco della memoria unificata Metal."""
    active_mb = mx.get_active_memory() / (1024 * 1024)
    peak_mb = mx.get_peak_memory() / (1024 * 1024)
    print(f"📊 [Memoria Metal] Attiva: {active_mb:.2f} MB | Picco: {peak_mb:.2f} MB")


def apply_sliding_window(messages, max_turns=6):
    """Mantiene il system prompt e gli ultimi N turni di chat per non saturare la KV cache."""
    if len(messages) <= 1:
        return messages
    system_message = [m for m in messages if m["role"] == "system"]
    chat_history = [m for m in messages if m["role"] != "system"]
    return system_message + chat_history[-max_turns:]


def main():
    # Modello da 14B parametri quantizzato a 4-bit (limite estremo per 16GB RAM)
    model_path = "mlx-community/Qwen2.5-14B-Instruct-4bit"

    print(f"🔄 Caricamento del modello '{model_path}' in corso...")
    start_load = time.perf_counter()

    model, tokenizer = load(model_path)

    end_load = time.perf_counter()
    print(f"✅ Modello caricato con successo in {end_load - start_load:.2f} secondi!\n")

    # Configurazione del campionamento e dei penalizzatori di ripetizione
    sampler = make_sampler(temp=0.7, top_p=0.9)
    logits_processors = make_logits_processors(
        repetition_penalty=1.1, repetition_context_size=20
    )

    print_memory_stats()
    print("\n" + "=" * 60)
    print(
        "🤖 CHAT INTERATTIVA 14B (Digita '/reset' per pulire la cache, 'exit' per uscire)"
    )
    print("=" * 60 + "\n")

    messages = [
        {
            "role": "system",
            "content": "Sei un assistente AI avanzato in esecuzione locale su Mac Apple Silicon.",
        }
    ]

    while True:
        try:
            user_input = input("\n👤 Tu: ").strip()

            if user_input.lower() in ["exit", "quit", "esci"]:
                print("\n👋 Chiusura della sessione. A presto!")
                break

            if user_input.lower() in ["/reset", "/clear", "reset"]:
                messages = [
                    {
                        "role": "system",
                        "content": "Sei un assistente AI avanzato in esecuzione locale su Mac Apple Silicon.",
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

            messages.append({"role": "user", "content": user_input})
            messages = apply_sliding_window(messages, max_turns=6)

            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            print("\n🤖 Assistente: ", end="", flush=True)

            # Utilizziamo kv_bits=4 per comprimere pesantemente la KV cache e rientrare nei 16GB
            response = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=512,
                sampler=sampler,
                logits_processors=logits_processors,
                kv_bits=4,
                verbose=True,
            )

            messages.append({"role": "assistant", "content": response})

            print("\n")
            print_memory_stats()
            print("-" * 60)

        except KeyboardInterrupt:
            print("\n\n👋 Sessione interrotta dall'utente.")
            break
        except (RuntimeError, ValueError, OSError) as e:
            print(f"\n❌ Errore: {e}")
            break


if __name__ == "__main__":
    main()
