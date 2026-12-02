"""
Esempio di script di rete neurale Python per data analytics,
utilizzando la libreria Keras e il framework TensorFlow.
Questo script è stato scritto per essere utilizzato come punto di partenza
e può essere personalizzato in base alle tue esigenze.
"""

"""
# Importa le librerie necessarie
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

# Configura le dimensioni dell'input e delle uscite
input_dim = 10
output_dim = 1

# Genera some data (stampa di dati)
np.random.seed(0)
X = np.random.rand(100, input_dim)  # Input
y = np.random.rand(100, output_dim)  # Output

# Normalizza i dati
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
y_scaled = scaler.transform(y)

# Dividi i dati in set di training e testing
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)

# Crea il modello di rete neurale
model = Sequential()
model.add(Dense(64, activation='relu', input_shape=(input_dim,)))
model.add(Dropout(0.2))
model.add(Dense(32, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(output_dim, activation='linear'))

# Compila il modello
model.compile(loss='mean_squared_error', optimizer=Adam(lr=0.001))

# Imposta le opzioni di training
early_stopping = EarlyStopping(monitor='loss', patience=10, min_delta=0.001)
model.fit(X_train, y_train, epochs=100, batch_size=32, validation_data=(X_test, y_test), callbacks=[early_stopping])

# Stampa il perdono globale
print("Perdono globale:", model.history.history['loss'][-1])

# Stampa il perdono dei test
print("Perdone dei test:", model.evaluate(X_test, y_test))

# Predizione sulla data di testing
predictions = model.predict(X_test)

# Stampa i primi 10 punti di predizione
"""


"""
Prompt: 2273 tokens, 202.674 tokens-per-sec
Generation: 512 tokens, 20.536 tokens-per-sec
Peak memory: 2.645 GB
"""

"""
📊 [Memoria Metal] Attiva: 1723.72 MB | Picco: 2522.10 MB
------------------------------------------------------------

👤 Tu: come suggerisci di utilizzarla? quali potrebbero essere le applicazioni?

🤖 Assistente: ==========
La rete neurale che ho scritto è un modello di apprendimento automatico (Machine Learning) adattabile, che può essere utilizzato per una vasta gamma di applicazioni. Ecco alcune suggerimenti su come utilizzarla e alcune potenziali applicazioni:

**Come utilizzare:**

1. **Istruzioni**: fornisci alle rete delle istruzioni in forma di dati d'input e dati di output. Ad esempio, se vuoi che la rete preveda il valore di una variabile, fornisci come input i dati storici della variabile e come output il valore preveduto.
2. **Algoritmo di apprendimento**: utilizza un algoritmo di apprendimento automatico come l'algoritmo di backpropagation per adattare la rete alle istruzioni fornite.
3. **Optimizzazioni**: utilizza funzioni di ottimizzazione come l'algoritmo Adam per adattare la rete alle istruzioni fornite.

**Applicazioni:**

1. **Predizioni**: utilizza la rete per prevedere il valore di una variabile, come ad esempio il prezzo di un'azienda o la domanda di un prodotto.
2. **Classificazione**: utilizza la rete per classificare dati in categorie, come ad esempio la classificazione di un'immagine o la classificazione di un testo.
3. **Riconoscimento di immagini**: utilizza la rete per riconoscere immagini, come ad esempio il riconoscimento di un volto o la classificazione di un'immagine.
4. **Riconoscimento di suoni**: utilizza la rete per riconoscere suoni, come ad esempio il riconoscimento di un tono o la classificazione di un suono.
5. **Analisi dei dati**: utilizza la rete per analizzare i dati, come ad esempio l'analisi di un dataset o la identificazione di tendenze nel dati.
6. **Predizioni di mercato**: utilizza la rete per prevedere il trend del mercato, come ad esempio il prezzo di un'azione o la domanda di un prodotto.
7. **Riconoscimento di veicoli
==========
Prompt: 2811 tokens, 192.933 tokens-per-sec
Generation: 512 tokens, 19.418 tokens-per-sec
Peak memory: 2.692 GB


📊 [Memoria Metal] Attiva: 1723.72 MB | Picco: 2567.14 MB
------------------------------------------------------------
"""

"""
👤 Tu: ora riesci a farmi una guida con tutte queste informazioni che ci siamo detti?

🤖 Assistente: ==========
Ecco una guida completa per utilizzare la rete neurale che ho scritto, insieme alle informazioni che ci siamo detti:

**Passo 1: Imposta le dimensioni dell'input e delle uscite**

* Input_dim: 10 (la dimensione del dataset di input)
* Output_dim: 1 (la dimensione del dataset di output)

**Passo 2: Genera dati**

* Utilizza la libreria numpy per generare dati di input e output
* Esempio: `np.random.seed(0); X = np.random.rand(100, input_dim); y = np.random.rand(100, output_dim)`.

**Passo 3: Normalizza i dati**

* Utilizza la libreria sklearn per normalizzare i dati
* Esempio: `scaler = StandardScaler(); X_scaled = scaler.fit_transform(X); y_scaled = scaler.transform(y)`.

**Passo 4: Dividi i dati in set di training e testing**

* Utilizza la libreria sklearn per dividere i dati in set di training e testing
* Esempio: `X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)`.

**Passo 5: Crea il modello di rete neurale**

* Utilizza la libreria Keras per creare il modello di rete neurale
* Esempio: `model = Sequential(); model.add(Dense(64, activation='relu', input_shape=(input_dim,))); model.add(Dropout(0.2)); model.add(Dense(32, activation='relu')); model.add(Dropout(0.2)); model.add(Dense(output_dim, activation='linear'))`.

**Passo 6: Compila il modello di rete neurale**

* Utilizza la libreria Keras per compilare il modello di rete neurale
* Esempio: `model.compile(loss='mean_squared_error', optimizer=Adam(lr=0.001))`.

**Passo 7: Imposta le opzioni di training**

* Utilizza la libreria Keras per impostare le opzioni di training
* Esempio: `early_stopping = EarlyStopping(monitor='loss', patience=10, min_delta=0.001); model.fit(X
==========
Prompt: 3355 tokens, 199.751 tokens-per-sec
Generation: 512 tokens, 18.696 tokens-per-sec
Peak memory: 2.900 GB


📊 [Memoria Metal] Attiva: 1723.72 MB | Picco: 2765.48 MB
------------------------------------------------------------

👤 Tu: puoi metterlo in un file?

🤖 Assistente: ==========
Sì, posso aiutarti a mettere il codice in un file. Ecco un esempio di come potresti strutturare il file:
"""

# **rete_neurale.py**

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

# Configura le dimensioni dell'input e delle uscite
input_dim = 10
output_dim = 1

# Genera dati
"""
np.random.seed(0)
X = np.random.rand(100, input_dim)
y = np.random.rand(100, output_dim)
"""

# Relazione lineare con rumore
np.random.seed(42)
X = np.random.rand(100, input_dim)
# Esempio: y dipende linearmente da alcune feature di X + rumore
y = 3.5 * X[:, 0:1] - 2.0 * X[:, 3:4] + np.random.normal(0, 0.1, size=(100, 1))


def validate_data(X, y):
    # Eventuali controlli sui dati possono essere inseriti qui
    return X, y


X, y = validate_data(X, y)

# Normalizza separatamente X (10 feature) e y (1 feature)
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y)

# Dividi i dati in set di training e testing
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42
)

# Crea il modello di rete neurale
model = Sequential()
model.add(Dense(64, activation="relu", input_shape=(input_dim,)))
model.add(Dropout(0.2))
model.add(Dense(32, activation="relu"))
model.add(Dropout(0.2))
model.add(Dense(output_dim, activation="linear"))

# Compila il modello di rete neurale (nota: in Keras recenti l'argomento si chiama 'learning_rate' invece di 'lr')
model.compile(loss="mean_squared_error", optimizer=Adam(learning_rate=0.001))

# Imposta le opzioni di training
early_stopping = EarlyStopping(monitor="loss", patience=10, min_delta=0.001)
model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping],
)

# Stampa la loss globale
print("Loss globale:", model.history.history["loss"][-1])

# Stampa la loss dei test
print("Loss dei test:", model.evaluate(X_test, y_test))

# Predizione sulla data di testing
predictions = model.predict(X_test)

# Stampa i primi 10 punti di predizione
print(predictions[:10])

print()
"""
Questo codice crea un modello di rete neurale con le dimensioni dell'input
e delle uscite configurate come prima, genera


Esempio delle ultime righe dell'output di questo script:

Epoch 57/100
3/3 ━━━━━━━━━━━━━━━━━━━━ 0s 15ms/step - loss: 0.1166 - val_loss: 0.0505
Epoch 58/100
3/3 ━━━━━━━━━━━━━━━━━━━━ 0s 13ms/step - loss: 0.1187 - val_loss: 0.0493
Epoch 59/100
3/3 ━━━━━━━━━━━━━━━━━━━━ 0s 11ms/step - loss: 0.1508 - val_loss: 0.0474

Loss globale: 0.15080542862415314
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 13ms/step - loss: 0.0474

Loss dei test: 0.047428540885448456
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 31ms/step

[[-0.16044483]
 [ 0.8939027 ]
 [ 1.0169215 ]
 [ 0.05948518]
 [-0.75339353]
 [ 1.1694186 ]
 [ 0.9171575 ]
 [ 0.9400379 ]
 [-1.0785476 ]
 [-0.6685079 ]]

Un'osservazione tecnica molto interessante su questi numeri:
la val_loss (0.0474) è più bassa della loss di training (0.1508).

Perché la Validation Loss è inferiore alla Training Loss?
Questo comportamento non è un errore,
ma un classico effetto collaterale dell'uso del Dropout nel tuo modello:

- Durante il Training:
Il Dropout disattiva casualmente il 20% dei neuroni ad ogni batch.
Questo rende il compito di apprendimento più difficile per la rete,
gonfiando artificiosamente la loss sul training set.

- Durante la Validazione/Test:
Il Dropout viene disattivato automaticamente da Keras.
La rete sfrutta tutta la sua capacità e i pesi ottimizzati,
ottenendo un errore (val_loss) più pulito e spesso inferiore
rispetto alla fase di addestramento.

Inoltre, il training si è fermato in anticipo (intorno all'epoca 59)
grazie all'EarlyStopping,
segno che il modello ha raggiunto rapidamente la convergenza ottimale
senza sprecare epoche o rischiare overfitting eccessivo.
"""
