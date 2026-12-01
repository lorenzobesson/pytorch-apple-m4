'''
Script Python: Addestramento su MPS con PyTorch

Ecco uno script Python completo e pronto all'uso
che definisce un Multilayer Perceptron (MLP),
sposta sia il modello che i tensori sul dispositivo MPS (Metal Performance Shaders)
per sfruttare la GPU integrata nei chip Apple Silicon (come l'M4),
ed esegue un ciclo completo di addestramento su dati sintetici.
'''

print()


import torch
import torch.nn as nn
import torch.optim as optim

def main():
    # 1. Verifica e configurazione esplicita del dispositivo MPS
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✅ Dispositivo MPS rilevato: l'addestramento verrà eseguito sulla GPU Apple Silicon.")
    else:
        device = torch.device("cpu")
        print("⚠️ MPS non disponibile. Fallback in corso sulla CPU.")

    # 2. Generazione di un dataset sintetico per classificazione binaria
    torch.manual_seed(42)
    n_samples = 2000
    n_features = 32

    # Creazione di feature casuali e etichette, spostandole direttamente sul device MPS
    X = torch.randn(n_samples, n_features, device=device)
    y = torch.randint(0, 2, (n_samples,), device=device).float().unsqueeze(1)

    # Creazione di un set di validazione separato
    X_val = torch.randn(500, n_features, device=device)
    y_val = torch.randint(0, 2, (500,), device=device).float().unsqueeze(1)

    # 3. Definizione dell'architettura della Rete Neurale (MLP)
    class SimpleMLP(nn.Module):
        def __init__(self, input_dim):
            super(SimpleMLP, self).__init__()
            self.network = nn.Sequential(
                nn.Linear(input_dim, 128),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
                nn.Sigmoid()
            )
            
        def forward(self, x):
            return self.network(x)

    # Inizializzazione del modello e trasferimento esplicito su MPS
    model = SimpleMLP(input_dim=n_features).to(device)
    print(f"\nModello inizializzato e spostato su: {next(model.parameters()).device}")

    # 4. Definizione della Loss Function e dell'Ottimizzatore
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 5. Ciclo di Addestramento (Training Loop) con Mini-Batch
    epochs = 40
    batch_size = 64

    print("\n--- Inizio dell'addestramento ---")
    for epoch in range(epochs):
        model.train()
        permutation = torch.randperm(n_samples)
        epoch_loss = 0.0

        for i in range(0, n_samples, batch_size):
            indices = permutation[i:i + batch_size]
            batch_x, batch_y = X[indices], y[indices]

            # Forward pass
            predictions = model(batch_x)
            loss = criterion(predictions, batch_y)

            # Backward pass e ottimizzazione
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * batch_x.size(0)

        # Calcolo della loss media sull'epoca
        train_loss = epoch_loss / n_samples

        # Valutazione periodica
        if (epoch + 1) % 10 == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                val_preds = model(X_val)
                val_loss = criterion(val_preds, y_val).item()
                # Calcolo accuratezza
                val_acc = ((val_preds >= 0.5) == y_val).float().mean().item() * 100
            
            print(f"Epoca [{epoch+1:02d}/{epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

    print("\n🎉 Addestramento completato con successo tramite accelerazione MPS!")




if __name__ == "__main__":
    main()
    print()
    
    
'''
Punti Chiave dello Script:

1. torch.device("mps"):
È il comando chiave di PyTorch per indirizzare i calcoli tensoriali
verso il sottosistema Metal dell'Apple Silicon.

2. Allocazione diretta su Device:
Creare i tensori (X e y) passando l'argomento device=device
evita costosi trasferimenti iniziali da CPU a GPU.

3. Spostamento del Modello:
.to(device) assicura che tutti i pesi e i bias della rete neurale
risiedano nella memoria unificata accessibile dai core grafici e di calcolo.
'''
