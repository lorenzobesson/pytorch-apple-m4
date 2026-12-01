'''
Come impostare l'addestramento LoRA (Low-Rank Adaptation) per un LLM utilizzando mlx-lm su macOS
------------------------------------------------------------------------------------------------

Se vuoi integrare o controllare l'addestramento LoRA direttamente all'interno di uno script Python
personalizzato utilizzando le librerie di MLX, la procedura prevede la configurazione degli
iperparametri di adattamento (come il rank, l'alpha e i layer target):
'''

from mlx_lm import load, generate
from mlx_lm.tuner.utils import linear_to_lora_layers

# 1. Caricamento del modello base quantizzato o a 16-bit
model, tokenizer = load("mlx-community/Llama-3.2-1B-Instruct-4bit")

# 2. Conversione dei layer lineari standard in layer LoRA
# rank (es. 8 o 16) definisce la dimensione delle matrici di adattamento
# lora_alpha controlla il peso della scala di adattamento
# target_modules specifica su quali layer applicare LoRA (es. self-attention)
model.freeze()  # Congela i pesi originali del modello
linear_to_lora_layers(
    model, 
    num_layers=model.args.num_hidden_layers, 
    config={"rank": 8, "alpha": 16, "dropout": 0.05, "scale": 10.0}
)

print("Modello configurato con successo per il fine-tuning LoRA tramite mlx-lm!")

