'''
Script di Benchmark: CPU vs MPS
-------------------------------
Un benchmark accurato tra CPU e MPS (GPU) su Apple Silicon richiede di prestare attenzione
a un dettaglio cruciale: l'esecuzione asincrona.

Sia MPS che CUDA accodano le operazioni sul dispositivo in modo asincrono rispetto al thread Python.
Se misuri il tempo usando semplicemente time.time() attorno all'inferenza senza sincronizzare,
misurerai solo il tempo impiegato per inviare il comando alla GPU, non quello effettivo di calcolo.
Per ovviare a questo, si deve utilizzare torch.mps.synchronize() (l'equivalente di torch.cuda.synchronize()).

Perche la Sincronizzazione è Fondamentale
Gestione Asincrona:
Quando chiami model(x) su un dispositivo accelerato come MPS o CUDA,
PyTorch inserisce l'attività in una coda di esecuzione hardware
e restituisce immediatamente il controllo allo script Python.

Il Rischio di Metriche Errate:
Senza torch.mps.synchronize(), il timer misurerebbe solo il tempo di invio dei tensori
alla coda (spesso pochi microsecondi), restituendo tempi falsamente vicini allo zero
e falsando completamente il confronto con la CPU (che esegue in modo sincrono).

-----

Ecco uno script Python completo che effettua un benchmarking rigoroso
(inclusi i cicli di warm-up per stabilire la cache e compilare i kernel)
confrontando CPU e MPS su un modello profondo con operazioni matriciali pesanti.

Versione aggiornata per tracciare anche l'occupazione massima della memoria unificata (peak memory) su MPS.
Per monitorare l'occupazione della memoria su Apple Silicon con PyTorch,
sfruttiamo le funzioni native del modulo MPS:
torch.mps.current_allocated_memory() (per la memoria attualmente in uso) e
torch.mps.max_memory_allocated() (per il picco massimo registrato durante l'esecuzione).

Metodi di Monitoraggio Memoria in MPS
1. torch.mps.max_memory_allocated():
Restituisce il numero massimo di byte allocati dal pool di memoria MPS
dall'inizio dello script o dall'ultimo reset.

2. torch.mps.reset_peak_memory_stats():
Azzera il contatore del picco, utile per isolare la misurazione della fase di benchmark
escludendo l'inizializzazione del modello e il warm-up.

3. torch.mps.empty_cache():
Libera la memoria non più utilizzata rilasciandola al sistema operativo,
utile tra un'esecuzione e l'altra per evitare frammentazione.

Attenzione:
il modulo torch.mps non implementa funzioni come reset_peak_memory_stats() (presenti invece su CUDA).
Su Apple Silicon, l'allocatore di memoria MPS gestisce le statistiche in modo diverso
e non supporta il reset manuale delle statistiche di picco tramite quella specifica chiamata.

Per risolverlo, basta rimuovere le righe relative a torch.mps.reset_peak_memory_stats()
e calcolare il consumo direttamente tramite torch.mps.current_allocated_memory()
o tracciando il valore corrente durante il ciclo.
'''




print()
import time
import torch
import torch.nn as nn

class BenchmarkModel(nn.Module):
    def __init__(self, input_dim=2048, hidden_dim=4096, output_dim=1000):
        super(BenchmarkModel, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x):
        return self.layers(x)

def benchmark_device(device_str, batch_size=256, input_dim=2048, iterations=50, warmup=10):
    print(f"\n--- Avvio Benchmark su: {device_str.upper()} ---")
    device = torch.device(device_str)
    
    if device_str == "mps":
        torch.mps.empty_cache()
    
    model = BenchmarkModel(input_dim=input_dim).to(device)
    model.eval()
    
    x = torch.randn(batch_size, input_dim, device=device)
    
    # 1. Fase di Warm-up
    print(f"Esecuzione di {warmup} iterazioni di warm-up...")
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
            if device_str == "mps":
                torch.mps.synchronize()
            elif device_str == "cuda":
                torch.cuda.synchronize()

    # 2. Fase di Misurazione effettiva
    print(f"Misurazione in corso su {iterations} iterazioni...")
    start_time = time.perf_counter()
    
    max_mem_observed = 0.0
    with torch.no_grad():
        for _ in range(iterations):
            _ = model(x)
            if device_str == "mps":
                torch.mps.synchronize()
                # Monitoraggio della memoria corrente allocata ad ogni iterazione
                current_mem = torch.mps.current_allocated_memory() / (1024 * 1024)
                if current_mem > max_mem_observed:
                    max_mem_observed = current_mem
            elif device_str == "cuda":
                torch.cuda.synchronize()
                
    end_time = time.perf_counter()
    
    total_time = end_time - start_time
    avg_time_ms = (total_time / iterations) * 1000
    
    print(f"Tempo totale: {total_time:.4f} s")
    print(f"Tempo medio per batch: {avg_time_ms:.2f} ms")
    if device_str == "mps":
        print(f"Memoria unificata massima osservata: {max_mem_observed:.2f} MB")
    
    return avg_time_ms, max_mem_observed

def main():
    if not torch.backends.mps.is_available():
        print("⚠️ Dispositivo MPS non disponibile su questo sistema.")
        return

    print("Disponibilità MPS confermata. Preparazione benchmark...")
    
    cpu_time, _ = benchmark_device("cpu", batch_size=256, input_dim=2048, iterations=50)
    mps_time, mps_peak_mem = benchmark_device("mps", batch_size=256, input_dim=2048, iterations=50)
    
    speedup = cpu_time / mps_time
    print("\n" + "="*50)
    print(f"📊 RISULTATO FINALE DEL BENCHMARK & MEMORIA")
    print(f"="*50)
    print(f"Tempo CPU medio        : {cpu_time:.2f} ms")
    print(f"Tempo MPS medio        : {mps_time:.2f} ms")
    print(f"Memoria Max MPS        : {mps_peak_mem:.2f} MB")
    print(f"🚀 Speedup di MPS vs CPU: {speedup:.2f}x")
    print(f"="*50)

if __name__ == "__main__":
    main()
    print()