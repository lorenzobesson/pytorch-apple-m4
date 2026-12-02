"""
Come configurare e avviare il fine-tuning (LoRA) di un LLM in locale con mlx-lm
-------------------------------------------------------------------------------

Il Fine-Tuning LoRA (Low-Rank Adaptation) è una tecnica che permette di adattare un Large Language Model (LLM)
già esistente a specifici compiti o domini senza dover riaddestrare tutti i miliardi di parametri del modello.

Come funziona su Apple Silicon:
Invece di modificare l'intera rete, LoRA congela i pesi originali del modello
e introduce piccole matrici di adattamento ("rank" ridotto) nei layer di attenzione.
Grazie alla memoria unificata e all'efficienza di mlx-lm,
è possibile effettuare il fine-tuning di modelli da 1B o 8B parametri direttamente sul Mac in tempi ridotti.

Esempio di comando/configurazione:
Di solito mlx-lm mette a disposizione uno script nativo richiamabile via terminale (o script Python)
per avviare l'addestramento fornendo un dataset in formato JSONL:
"""

"""
Bash
# Esempio di comando per avviare il fine-tuning LoRA tramite mlx-lm
mlx_lm.lora \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --train \
  --data ./path_to_your_dataset \
  --batch-size 4 \
  --iters 600 \
  --save-path ./adapters_output
"""
