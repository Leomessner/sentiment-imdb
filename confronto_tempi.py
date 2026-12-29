"""Misura quanto tempo fanno risparmiare i due pattern. Eseguire prima pipeline.py.

- fan-out: TF-IDF e addestramento con 1, 2 e 4 worker, ogni volta con la cache vuota
- memoization: gli stessi passi rieseguiti con la cache gia' piena
"""

import json
import os
import shutil
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from addestramento import cerca_modelli
from dati import parametri_dati
from memoria import percorso_passo

NUMERI_WORKER = [1, 2, 4]


def cronometra(worker):
    inizio = time.perf_counter()
    cerca_modelli(worker)
    return time.perf_counter() - inizio


def misura():
    file_dati = percorso_passo("dati", parametri_dati())
    tempi = {"cpu": os.cpu_count(), "worker": {}}
    for n in NUMERI_WORKER:
        with tempfile.TemporaryDirectory() as cartella:
            # Cache nuova che contiene solo i dati; i worker la leggono dall'ambiente
            shutil.copy(file_dati, cartella)
            os.environ["CACHE_SENTIMENT"] = cartella
            tempi["worker"][str(n)] = cronometra(n)
            print(f"{n} worker, cache vuota: {tempi['worker'][str(n)]:.1f} s")
            if n == config.WORKER:
                tempi["con_cache"] = cronometra(n)
                print(f"{n} worker, cache piena: {tempi['con_cache']:.1f} s")
    return tempi


def disegna(tempi):
    """Grafico: F1 delle configurazioni e tempi misurati."""
    with open(os.path.join(config.RISULTATI, "risultati.json"), encoding="utf-8") as f:
        configurazioni = json.load(f)["configurazioni"]
    figura, (sinistra, destra) = plt.subplots(1, 2, figsize=(9, 3))
    for n, nome, colore in [(1, "parole singole", "#C96F2B"), (2, "parole e coppie", "#1F5A92")]:
        for m, linea in [(2, "-"), (5, "--")]:
            righe = [r for r in configurazioni if r["ngrammi"] == n and r["min_df"] == m]
            sinistra.plot([r["alpha"] for r in righe], [r["f1_val"] for r in righe], linea,
                          marker="o", markersize=4, label=f"{nome}, min_df {m}", color=colore)
    sinistra.set(xscale="log", xlabel="alpha (regolarizzazione)", ylabel="F1 (validation)",
                 title="F1 delle 20 configurazioni")
    sinistra.legend(frameon=False, fontsize=8)
    nomi = [f"{n} worker" for n in tempi["worker"]] + [f"{config.WORKER} worker\ncon cache"]
    valori = list(tempi["worker"].values()) + [tempi["con_cache"]]
    barre = destra.bar(nomi, valori, color=["#1F5A92"] * len(tempi["worker"]) + ["#C96F2B"])
    destra.bar_label(barre, fmt="%.0f s")
    destra.set(ylabel="secondi", title="Tempo di TF-IDF e addestramento")
    destra.margins(y=0.15)
    for asse in (sinistra, destra):
        asse.spines[["top", "right"]].set_visible(False)
    figura.tight_layout()
    figura.savefig(os.path.join(config.RISULTATI, "grafici.png"), dpi=200)


if __name__ == "__main__":
    tempi = misura()
    with open(os.path.join(config.RISULTATI, "tempi.json"), "w", encoding="utf-8") as f:
        json.dump(tempi, f, indent=2)
    disegna(tempi)
