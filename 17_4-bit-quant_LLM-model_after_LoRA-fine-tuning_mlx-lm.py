"""
Come quantizzare e salvare in formato 4-bit un modello LLM dopo il fine-tuning LoRA con mlx-lm
----------------------------------------------------------------------------------------------

Una volta completato il fine-tuning e aver effettuato il merge dei pesi LoRA nel modello base,
puoi comprimere ulteriormente il modello convertendolo in INT4 (4-bit).
Questo riduce drasticamente l'occupazione su disco e velocizza il caricamento in RAM unificata.

Puoi eseguire l'operazione direttamente tramite lo strumento di conversione integrato in mlx-lm da terminale:

Bash
mlx_lm.convert \
  --model ./llama-3.2-1b-fine-tuned-merged \
  --quantize \
  -q-bits 4 \
  --output-dir ./llama-3.2-1b-instruct-4bit-finetuned

Cosa avviene:
- Il comando rilegge il modello unificato
- applica la quantizzazione per blocchi (group-size 64) sui layer lineari
- salva i pesi compressi in formato safetensors, pronti per l'inferenza ultra-efficiente.
"""
