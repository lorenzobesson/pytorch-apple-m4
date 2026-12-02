"""
Esempio di codice Python per caricare ed eseguire l'inferenza di un LLM quantizzato a 4-bit in locale usando mlx-lm
Il pacchetto mlx-lm (progettato dal team MLX di Apple) consente di scaricare, quantizzare al volo ed eseguire modelli linguistici (come Llama, Mistral o Phi) direttamente sul chip Apple Silicon sfruttando la memoria unificata.

Ecco come eseguire l'inferenza con un modello quantizzato:
"""

print()

from mlx_lm import generate, load

# Specifica un modello Hugging Face supportato (es. una versione leggera o instruct)
model_path = "mlx-community/Llama-3.2-1B-Instruct-4bit"

print(f"Caricamento del modello {model_path} in corso...")
# Caricamento automatico del modello già quantizzato a 4-bit e del tokenizer
model, tokenizer = load(model_path)

# Prompt di test per l'inferenza locale
prompt = "Spiega in breve perché la memoria unificata di Apple Silicon è efficiente per l'IA."
formatted_prompt = f"<|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

print(f"\nPrompt: {prompt}\n")
print("Generazione della risposta in corso...")

# Generazione del testo sfruttando l'accelerazione hardware nativa
response = generate(
    model, tokenizer, prompt=formatted_prompt, verbose=True, max_tokens=200
)


print()
