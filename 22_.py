"""
Come variano le prestazioni in token/s e l'occupazione della memoria unificata
testando modelli da 1B, 3B e 8B su un Mac con 16GB di RAM.
-------------------------------------------------------------------------------

Testare e far girare modelli linguistici di diverse dimensioni (1B, 3B e 8B)
su un computer equipaggiato con 16GB di RAM unificata (come un MacBook Air M4)
mette in luce il perfetto bilanciamento tra la banda di memoria del chip
e l'efficienza dei formati quantizzati a 4-bit (INT4).


Analisi Approfondita delle Dinamiche Hardware
---------------------------------------------
1. Il collo di bottiglia principale (Memory Bandwidth):
Durante l'inferenza di un LLM, la fase di generazione token-per-token è fortemente memory-bound
(il limite non è la potenza di calcolo della GPU/CPU, ma la velocità con cui i pesi vengono letti dalla RAM).
Sull'M4 base, la banda di 120 GB/s gestisce agilmente tutti e tre i tagli di modello
quando sono compressi in INT4.

2. Occupazione della Memoria e Margine di Sicurezza (16GB):
    - Con un modello da 8B in INT4, occupi circa 5 GB per i pesi, 2-3 GB per la KV Cache (durante conversazioni lunghe)
e circa 3-4 GB sono richiesti stabilmente da macOS e dalle app aperte in background.
    - Totale: ~10.5 GB / 16 GB.
Questo significa che il sistema rimane ampiamente al di sotto del limite critico,
evitando il ricorso alla memoria virtuale su SSD (swap),
che causerebbe crolli drastici delle prestazioni (throttling e stuttering).

3. Scala delle Prestazioni in Token/s:
    - I modelli piccoli (1B) generano testo più velocemente di quanto un essere umano riesca a leggerlo.
    - I modelli da 8B scendono a circa 20-35 tok/s, una velocità comunque fluida,
      paragonabile o superiore a quella dei servizi cloud commerciali,
      ma con il vantaggio di operare offline e con totale privacy.
"""
