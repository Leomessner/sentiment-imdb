"""Pattern step memoization: un passo gia' completato non viene rieseguito."""

import hashlib
import json
import os

import joblib

import config


def percorso_passo(nome, parametri):
    """Nome del file di cache: dipende dal passo, dai parametri e dalla versione."""
    descrizione = json.dumps([nome, parametri, config.VERSIONE_CODICE], sort_keys=True)
    chiave = hashlib.sha256(descrizione.encode("utf-8")).hexdigest()[:16]
    return os.path.join(config.CACHE, f"{nome}_{chiave}.joblib")


def esegui_passo(nome, parametri, funzione):
    """Restituisce (risultato, da_cache).

    Se il risultato e' gia' su disco lo legge, altrimenti esegue la funzione e lo salva.
    """
    percorso = percorso_passo(nome, parametri)
    if os.path.exists(percorso):
        return joblib.load(percorso), True

    risultato = funzione()
    os.makedirs(config.CACHE, exist_ok=True)
    # Prima un file temporaneo, poi la rinomina: se il programma si interrompe
    # durante la scrittura, in cache non resta un file incompleto.
    temporaneo = f"{percorso}.{os.getpid()}.tmp"
    joblib.dump(risultato, temporaneo)
    os.replace(temporaneo, percorso)
    return risultato, False
