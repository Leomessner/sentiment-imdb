"""Programma principale: esegue tutti i passi, dai dati alla valutazione finale.

Uso:  python pipeline.py               (riusa i passi gia' completati)
      python pipeline.py --ricalcola   (cancella la cache e riparte da zero)
"""

import argparse
import json
import os
import shutil
import time

import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import config
from addestramento import cerca_modelli, fan_in
from caratteristiche import parametri_tfidf
from dati import parametri_dati, prepara_dati
from memoria import esegui_passo, percorso_passo


def stato(risultato):
    return "letto dalla cache" if risultato["da_cache"] else "calcolato"


def esegui(ricalcola=False):
    """Esegue la pipeline e restituisce il riepilogo dei risultati."""
    inizio = time.perf_counter()
    if ricalcola:
        shutil.rmtree(config.CACHE, ignore_errors=True)

    # 1. Dati
    dati, da_cache = esegui_passo("dati", parametri_dati(), prepara_dati)
    print(f"[1] Dati ({stato({'da_cache': da_cache})})")

    # 2 e 3. Fan-out: prima le varianti di TF-IDF, poi tutti i modelli
    varianti, modelli = cerca_modelli()
    for v in varianti:
        print(f"[2] TF-IDF n-grammi {v['ngrammi']}, min_df {v['min_df']}: {v['parole']} parole"
              f"  ({stato(v)}, processo {v['pid']})")
    for r in modelli:
        print(f"[3] n-grammi {r['ngrammi']}, min_df {r['min_df']}, alpha {r['alpha']:<5} "
              f"F1 validation {r['f1_val']:.4f}  ({stato(r)}, processo {r['pid']})")

    # 4. Fan-in: resta solo il modello migliore
    migliore = fan_in(modelli)
    scelta = {k: migliore[k] for k in ("ngrammi", "min_df", "alpha", "f1_val")}
    print(f"[4] Migliore: {scelta}")

    # 5. Il test set si usa solo adesso, con il modello gia' scelto
    matrici = joblib.load(percorso_passo("tfidf", parametri_tfidf(migliore)))
    y_test = matrici["y_test"]
    previsioni = migliore["modello"].predict(matrici["test"])
    riepilogo = {
        "recensioni": {"train": len(dati["y_train"]), "validation": len(dati["y_val"]),
                       "test": len(y_test), "duplicati_tolti": dati["duplicati_tolti"]},
        "varianti": [{k: v[k] for k in ("ngrammi", "min_df", "parole")} for v in varianti],
        "configurazioni": [{k: r[k] for k in ("ngrammi", "min_df", "alpha", "f1_val")}
                           for r in modelli],
        "migliore": scelta,
        "test": {"accuracy": accuracy_score(y_test, previsioni),
                 "f1": f1_score(y_test, previsioni),
                 "matrice_confusione": confusion_matrix(y_test, previsioni).tolist()},
    }
    print(f"[5] Test: accuracy {riepilogo['test']['accuracy']:.4f}, "
          f"F1 {riepilogo['test']['f1']:.4f}")

    # 6. Salvataggio
    os.makedirs(config.RISULTATI, exist_ok=True)
    with open(os.path.join(config.RISULTATI, "risultati.json"), "w", encoding="utf-8") as f:
        json.dump(riepilogo, f, indent=2)
    joblib.dump({"vettorizzatore": matrici["vettorizzatore"], "modello": migliore["modello"]},
                os.path.join(config.CACHE, "modello_finale.joblib"))
    print(f"Tempo totale: {time.perf_counter() - inizio:.1f} s")
    return riepilogo


if __name__ == "__main__":
    argomenti = argparse.ArgumentParser(description="Sentiment di recensioni IMDB")
    argomenti.add_argument("--ricalcola", action="store_true",
                           help="cancella la cache e riesegue tutti i passi")
    esegui(argomenti.parse_args().ricalcola)
