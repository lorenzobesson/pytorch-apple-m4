import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# 1. Generazione / Caricamento dei dati
# (In uno scenario reale, caricheresti un CSV locale con: df = pd.read_csv("tuo_dataset.csv"))
np.random.seed(42)
n_samples = 5000

# Simuliamo feature finanziarie e demografiche
age = np.random.randint(18, 80, n_samples)
income = np.random.normal(35000, 12000, n_samples)
credit_score = np.random.normal(650, 80, n_samples)
debt_ratio = np.random.uniform(0.1, 0.9, n_samples)

# Target (0 = Cliente Affidabile / 1 = Cliente a Rischio Insolvenza)
risk_prob = 1 / (
    1
    + np.exp(
        -(
            -5
            + (age * 0.02)
            - (income * 0.00003)
            - (credit_score * 0.005)
            + (debt_ratio * 3)
        )
    )
)
target = (np.random.uniform(0, 1, n_samples) < risk_prob).astype(int)

df = pd.DataFrame(
    {
        "Eta": age,
        "RedditoAnnuo": income,
        "PunteggioCredito": credit_score,
        "RapportoDebito": debt_ratio,
        "Rischioso": target,
    }
)

print("--- PRIME RIGHE DEL DATASET ---")
print(df.head())
print(
    f"\nDistribuzione delle Classi (Target):\n{df['Rischioso'].value_counts(normalize=True)}"
)
print("-" * 50)

# 2. Separazione tra Feature (X) e Target (y)
X = df[["Eta", "RedditoAnnuo", "PunteggioCredito", "RapportoDebito"]]
y = df["Rischioso"]

# 3. Suddivisione in Set di Addestramento (80%) e Test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Inizializzazione e Addestramento del Modello (Random Forest Classifier)
model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
model.fit(X_train, y_train)

# 5. Esecuzione delle predizioni sul Test Set (dati mai visti dal modello)
predictions = model.predict(X_test)

# 6. Valutazione delle Performance
accuracy = accuracy_score(y_test, predictions)
print(f"Accuratezza Globale (Accuracy): {accuracy * 100:.2f}%\n")

print("Report di Classificazione Dettagliato:")
print(classification_report(y_test, predictions))

print("Matrice di Confusione:")
print(confusion_matrix(y_test, predictions))

# --- ESEMPIO DI PREVISIONE SU UN NUOVO RECORD ---
# Supponiamo di voler valutare un nuovo cliente:
# [Età: 34 anni, Reddito: 42.000€, Punteggio Credito: 710, Rapporto Debito: 0.25]
nuovo_cliente = pd.DataFrame(
    [[34, 42000, 710, 0.25]],
    columns=["Eta", "RedditoAnnuo", "PunteggioCredito", "RapportoDebito"],
)
esito_previsto = model.predict(nuovo_cliente)
probabilita = model.predict_proba(nuovo_cliente)

print(
    f"\nPredizione per il nuovo cliente: {'Rischioso (1)' if esito_previsto[0] == 1 else 'Affidabile (0)'}"
)
print(f"Probabilità stimate [Affidabile, Rischioso]: {probabilita[0]}")
