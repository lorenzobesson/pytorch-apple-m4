"""
Come eseguire il merge dei pesi LoRA nel modello base utilizzando mlx-lm
------------------------------------------------------------------------

Una volta completato il fine-tuning LoRA,
il sistema genera dei file di adattamento separati (solitamente chiamati adapters.safetensors).
Per facilitare la distribuzione e l'inferenza senza dover ricaricare ogni volta i layer LoRA a parte,
è possibile fondere (fuse) i pesi adattati direttamente nel modello principale.

Puoi farlo comodamente tramite lo script integrato di mlx-lm da terminale:

Bash
mlx_lm.fuse \
  --model mlx-community/Llama-3.2-1B-Instruct-4bit \
  --adapter-path ./adapters_output \
  --save-path ./llama-3.2-1b-fine-tuned-merged
  
Cosa succede internamente:
- mlx-lm ricarica il modello base
- applica le matrici LoRA addestrate
- calcola la somma algebrica dei pesi (W_final = W_base + (B * A))
- salva un unico modello unificato e pulito,
  pronto per essere caricato ed eseguito istantaneamente.
"""
