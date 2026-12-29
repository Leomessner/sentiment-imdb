"""Controlli rapidi, senza scaricare i dati.  Uso: python test_progetto.py"""

import os
import tempfile
from concurrent.futures import ProcessPoolExecutor

import config
from addestramento import crea_configurazioni, fan_in, fan_out
from caratteristiche import calcola_tfidf
from dati import pulisci, togli_duplicati
from memoria import esegui_passo


def pid_del_worker(compito):
    return compito, os.getpid()


def test_pulizia():
    assert pulisci("Good<br /><br />MOVIE  !") == "good movie !"


def test_duplicati():
    testi, etichette = togli_duplicati(["a", "b", "a", "c"], [1, 0, 1, 0], vietati=["c"])
    assert testi == ["a", "b"] and etichette == [1, 0]


def test_memoization():
    """Con gli stessi parametri la funzione viene eseguita una sola volta."""
    originale, chiamate = config.CACHE, []
    with tempfile.TemporaryDirectory() as cartella:
        config.CACHE = cartella
        try:
            passo = lambda: chiamate.append(1) or "risultato"
            assert esegui_passo("prova", {"C": 1}, passo) == ("risultato", False)
            assert esegui_passo("prova", {"C": 1}, passo) == ("risultato", True)
            assert len(chiamate) == 1
            assert esegui_passo("prova", {"C": 2}, passo) == ("risultato", False)
            assert len(chiamate) == 2
        finally:
            config.CACHE = originale


def test_fan_out():
    """I compiti girano in altri processi e i risultati mantengono l'ordine."""
    with ProcessPoolExecutor(max_workers=2) as gruppo:
        risultati = fan_out(pid_del_worker, [1, 2, 3, 4], gruppo)
    assert [compito for compito, _ in risultati] == [1, 2, 3, 4]
    assert os.getpid() not in [pid for _, pid in risultati]


def test_fan_in():
    assert fan_in([{"f1_val": 0.7}, {"f1_val": 0.9}, {"f1_val": 0.8}])["f1_val"] == 0.9


def test_configurazioni():
    attese = len(config.NGRAMMI) * len(config.MIN_DF) * len(config.VALORI_ALPHA)
    assert len(crea_configurazioni()) == attese


def test_vocabolario_solo_dal_train():
    """Una parola che compare solo nel test non deve entrare nel vocabolario."""
    dati = {"x_train": ["good film"] * 5, "x_val": ["good"], "x_test": ["segreto"],
            "y_train": [1] * 5, "y_val": [1], "y_test": [0]}
    vocabolario = calcola_tfidf(dati, {"ngrammi": 1, "min_df": 2})["vettorizzatore"].vocabulary_
    assert "good" in vocabolario and "segreto" not in vocabolario


if __name__ == "__main__":
    prove = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    for nome, prova in prove:
        prova()
        print("ok ", nome)
    print(f"Tutti i {len(prove)} test superati")
