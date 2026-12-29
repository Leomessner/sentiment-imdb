"""Usa il modello finale su una frase in inglese.

Uso:  python predici.py "A wonderful movie, I loved it"
"""

import os
import sys

import joblib

import config
from dati import pulisci


def predici(testo):
    """Restituisce l'etichetta e la probabilita' che la recensione sia positiva."""
    salvato = joblib.load(os.path.join(config.CACHE, "modello_finale.joblib"))
    vettore = salvato["vettorizzatore"].transform([pulisci(testo)])
    probabilita = salvato["modello"].predict_proba(vettore)[0, 1]
    return ("positiva" if probabilita >= 0.5 else "negativa"), probabilita


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit('Uso: python predici.py "testo della recensione"')
    if not os.path.exists(os.path.join(config.CACHE, "modello_finale.joblib")):
        sys.exit("Modello non trovato: eseguire prima python pipeline.py")
    etichetta, probabilita = predici(sys.argv[1])
    print(f"Recensione {etichetta} (probabilita' di essere positiva: {probabilita:.2f})")
