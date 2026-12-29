# Sentiment di recensioni con addestramento parallelo

Elaborato di *Intelligenza Artificiale Scalabile*. Il sistema classifica le recensioni
di film del dataset IMDB come **positive** o **negative**, con TF-IDF e regressione
logistica. Le configurazioni vengono provate in parallelo da più processi.

- **Fan-out/fan-in**: 4 varianti di TF-IDF e poi 20 modelli, distribuiti fra 4 processi
  worker; alla fine resta il modello con F1 più alto sul validation set.
- **Step memoization**: ogni passo completato viene salvato in `cache/` e non viene rieseguito.

## Installazione

Serve Python 3.12.

```
python -m venv .venv
.venv\Scripts\activate          (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
```

Il dataset viene scaricato da solo al primo avvio.

## Uso

```
python pipeline.py                 esegue tutto (circa un minuto la prima volta)
python pipeline.py --ricalcola     cancella la cache e riparte da zero
python predici.py "A wonderful movie, I loved it"
python confronto_tempi.py          misura i tempi e crea il grafico (circa 5 minuti)
python test_progetto.py            controlli rapidi
```

`predici.py` e `confronto_tempi.py` vanno eseguiti dopo `pipeline.py`.

Eseguendo `pipeline.py` una seconda volta si vede la memoization: tutti i passi
risultano "letto dalla cache". Se si aggiunge un valore a `VALORI_ALPHA` in `config.py`,
vengono addestrati solo i modelli nuovi.

## Struttura

| File | Contenuto |
|---|---|
| `config.py` | tutti i parametri, compreso il seed |
| `dati.py` | caricamento, pulizia, divisione in train, validation e test |
| `caratteristiche.py` | TF-IDF |
| `memoria.py` | step memoization |
| `addestramento.py` | worker, fan-out e fan-in |
| `pipeline.py` | programma principale |
| `predici.py` | uso del modello su una frase |
| `confronto_tempi.py` | misura dei tempi |
| `test_progetto.py` | controlli rapidi |
| `risultati/` | metriche, tempi e grafico |

## Riproducibilità

Il seed (42), la versione del dataset e quelle delle librerie sono fissati.
Il vocabolario TF-IDF si impara solo dal train; il modello si sceglie sul validation set
e il test set serve solo per la valutazione. Se si modifica il codice di un passo, aumentare
`VERSIONE_CODICE` in `config.py`, così i vecchi risultati in cache non vengono riusati.
