"""
Come strutturare e formattare un dataset in formato JSONL per il fine-tuning LoRA con mlx-lm
--------------------------------------------------------------------------------------------
Per addestrare o adattare un Large Language Model con mlx-lm,
il dataset deve essere fornito in formato JSONL (JSON Lines),
dove ogni riga rappresenta un singolo esempio di addestramento in formato JSON autonomo.

A seconda del tipo di training (completamento di testo o istruzioni chat),
la struttura tipica richiede i campi text oppure coppie prompt/completion:
"""


# Formato Standard (per completamento di testo):
# ----------------------------------------------

"""
{
    "text": "Utente: Spiega la memoria unificata.\nAssistente: La memoria unificata di Apple Silicon consente a CPU e GPU di condividere lo stesso spazio di indirizzamento senza copie ridondanti."
}
{
    "text": "Utente: Cos'è l'AMX?\nAssistente: L'AMX è il coprocessore matriciale integrato nei core P dell'M4 per accelerare il machine learning."
}
"""
"""

Best practice per la preparazione:
----------------------------------
- Suddividi il dataset in tre file distinti: train.jsonl, valid.jsonl e test.jsonl.
- Inseriscili all'interno di una cartella dedicata (es. ./data_custom/).
- Durante il comando di fine-tuning di mlx_lm.lora,
  basterà puntare alla cartella con l'argomento --data ./data_custom.
"""
