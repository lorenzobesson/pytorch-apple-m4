"""
Come avviare un server API locale compatibile con OpenAI utilizzando mlx-lm su Apple Silicon
--------------------------------------------------------------------------------------------

mlx-lm include un server HTTP integrato compatibile con le specifiche delle API OpenAI.
Questo ti permette di esporre il tuo modello locale (anche quello appena fine-tunato e quantizzato) tramite endpoint REST,
consentendo a qualsiasi applicazione o interfaccia client
(come chatbot web, estensioni IDE o script Python) di interrogarlo in tempo reale.

Comando per avviare il server:

Bash
mlx_lm.server --model ./llama-3.2-1b-instruct-4bit-finetuned

Come testarlo tramite Python (openai SDK):
Una volta avviato il server (di default in ascolto su http://localhost:8080),
puoi interrogarlo come se stesse girando su cloud:
"""

import openai

client = openai.OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed",  # Nessuna chiave richiesta per il server locale
)

response = client.chat.completions.create(
    model="mlx-community/Llama-3.2-1B-Instruct-4bit",
    messages=[
        {
            "role": "user",
            "content": "Spiega brevemente come sfrutti la memoria unificata del Mac.",
        }
    ],
    max_tokens=150,
)

print(response.choices[0].message.content)
