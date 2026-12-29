"""Pattern fan-out/fan-in: TF-IDF e addestramento in parallelo, poi scelta del migliore."""

import os
from concurrent.futures import ProcessPoolExecutor

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

import config
from caratteristiche import calcola_tfidf, parametri_tfidf
from dati import parametri_dati
from memoria import esegui_passo, percorso_passo


# --- Elenchi dei compiti ---

def crea_varianti():
    """Compiti del primo fan-out: le varianti di TF-IDF."""
    return [{"ngrammi": n, "min_df": m} for n in config.NGRAMMI for m in config.MIN_DF]


def crea_configurazioni():
    """Compiti del secondo fan-out: ogni variante con ogni valore di alpha."""
    return [{**v, "alpha": a} for v in crea_varianti() for a in config.VALORI_ALPHA]


# --- Funzioni eseguite dai worker ---
# Al worker arriva solo la configurazione: i dati grandi li legge dalla cache su disco.

def lavoro_tfidf(variante):
    """Calcola (o rilegge) le matrici di una variante di TF-IDF."""
    matrici, da_cache = esegui_passo(
        "tfidf", parametri_tfidf(variante),
        lambda: calcola_tfidf(joblib.load(percorso_passo("dati", parametri_dati())), variante))
    return {**variante, "parole": matrici["train"].shape[1],
            "pid": os.getpid(), "da_cache": da_cache}


def addestra(configurazione):
    """Addestra una regressione logistica e la valuta sul validation set."""
    matrici = joblib.load(percorso_passo("tfidf", parametri_tfidf(configurazione)))
    modello = LogisticRegression(alpha=configurazione["alpha"], max_iter=2000,
                                 random_state=config.SEED)
    # Un solo thread per processo: il parallelismo viene solo dai worker
    with threadpool_limits(limits=1):
        modello.fit(matrici["train"], matrici["y_train"])
    f1 = f1_score(matrici["y_val"], modello.predict(matrici["val"]))
    return {**configurazione, "f1_val": float(f1), "modello": modello}


def lavoro_modello(configurazione):
    """Addestra (o rilegge) il modello di una configurazione."""
    parametri = {"tfidf": parametri_tfidf(configurazione), "alpha": configurazione["alpha"]}
    risultato, da_cache = esegui_passo("modello", parametri, lambda: addestra(configurazione))
    return {**risultato, "pid": os.getpid(), "da_cache": da_cache}


# --- Pattern ---

def fan_out(funzione, compiti, gruppo):
    """Distribuisce i compiti fra i processi del gruppo e aspetta tutti i risultati.

    I risultati tornano nello stesso ordine dei compiti. Se un worker fallisce,
    l'errore arriva qui e la pipeline si ferma.
    """
    return list(gruppo.map(funzione, compiti))


def fan_in(risultati):
    """Raccoglie i risultati e sceglie il modello con F1 piu' alto sul validation set."""
    return max(risultati, key=lambda r: r["f1_val"])


def cerca_modelli(worker=config.WORKER):
    """I due fan-out in sequenza: il secondo ha bisogno dei risultati del primo."""
    with ProcessPoolExecutor(max_workers=worker) as gruppo:
        varianti = fan_out(lavoro_tfidf, crea_varianti(), gruppo)
        modelli = fan_out(lavoro_modello, crea_configurazioni(), gruppo)
    return varianti, modelli
