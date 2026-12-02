"""
Approfondimento: Sinergia tra Architettura M4 e Sottosistema di Memoria
-----------------------------------------------------------------------

Come evidenziato dall'architettura interna dei SoC Apple M4,
il vantaggio competitivo nell'esecuzione locale di modelli di intelligenza artificiale
non deriva solo dalla potenza bruta della CPU o della GPU,
ma dall'integrazione stretta del fabric interconnect con la Unified Memory Architecture (UMA):

 - Zero-Copy Overhead:
 L'assenza di un bus PCIe esterno e di banchi di VRAM separati
 elimina i colli di bottiglia nel trasferimento dei tensori.

- Scalabilità dei P-Core e AMX:
I carichi di lavoro non lineari o la gestione dei token di contesto
vengono distribuiti dinamicamente tra i core ad alte prestazioni
(dotati di coprocessore AMX per le matrici) e il Neural Engine,
garantendo consumi energetici ridotti anche sotto carichi gravosi di inferenza e fine-tuning.

Vedi immagine nell'altro file
"""
