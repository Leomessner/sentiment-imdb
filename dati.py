"""Caricamento di IMDB, pulizia dei testi e divisione in train, validation e test."""

import re

from sklearn.model_selection import train_test_split

import config


def parametri_dati():
    """Parametri da cui dipendono i dati preparati (servono per la chiave di cache)."""
    return {"dataset": config.DATASET, "revisione": config.REVISIONE,
            "seed": config.SEED, "validation": config.QUOTA_VALIDATION}


def pulisci(testo):
    """Toglie i tag HTML e gli spazi doppi, e porta tutto in minuscolo."""
    testo = re.sub(r"<[^>]+>", " ", testo)
    return re.sub(r"\s+", " ", testo).strip().lower()


def togli_duplicati(testi, etichette, vietati):
    """Tiene ogni testo una sola volta e scarta quelli presenti in 'vietati'."""
    visti = set(vietati)
    testi_unici, etichette_uniche = [], []
    for testo, etichetta in zip(testi, etichette):
        if testo not in visti:
            visti.add(testo)
            testi_unici.append(testo)
            etichette_uniche.append(etichetta)
    return testi_unici, etichette_uniche


def prepara_dati():
    """Restituisce un dizionario con testi ed etichette di train, validation e test."""
    # Import qui e non in alto: e' lento e i processi worker non ne hanno bisogno
    from datasets import load_dataset

    dataset = load_dataset(config.DATASET, revision=config.REVISIONE)
    x_test = [pulisci(t) for t in dataset["test"]["text"]]
    y_test = list(dataset["test"]["label"])
    x_train = [pulisci(t) for t in dataset["train"]["text"]]
    y_train = list(dataset["train"]["label"])

    # Alcune recensioni compaiono piu' volte, anche sia nel train sia nel test:
    # le tolgo dal train, cosi' il modello non viene valutato su testi gia' visti.
    prima = len(x_train)
    x_train, y_train = togli_duplicati(x_train, y_train, vietati=x_test)

    x_train, x_val, y_train, y_val = train_test_split(
        x_train, y_train, test_size=config.QUOTA_VALIDATION,
        stratify=y_train, random_state=config.SEED)
    return {"x_train": x_train, "y_train": y_train,
            "x_val": x_val, "y_val": y_val,
            "x_test": x_test, "y_test": y_test,
            "duplicati_tolti": prima - len(x_train) - len(x_val)}
