"""Tutti i parametri del progetto."""

import os

SEED = 42

# Dati: IMDB da Hugging Face, versione fissata per avere sempre gli stessi file
DATASET = "stanfordnlp/imdb"
REVISIONE = "e6281661ce1c48d982bc483cf8a173c1bbeb5d31"
QUOTA_VALIDATION = 0.2

# Varianti di TF-IDF: ogni coppia (ngrammi, min_df) e' un compito del primo fan-out
NGRAMMI = [1, 2]    # 1 = parole singole, 2 = parole singole e coppie di parole
MIN_DF = [2, 5]     # una parola deve comparire in almeno min_df recensioni

# Ogni terna (ngrammi, min_df, alpha) e' un compito del secondo fan-out
VALORI_ALPHA = [10, 1, 0.1, 0.01, 0.001]  # alpha grande = piu' regolarizzazione

# Numero di processi worker
WORKER = 4

# Da aumentare quando si modifica il codice di un passo: invalida la cache
VERSIONE_CODICE = 1

CARTELLA = os.path.dirname(os.path.abspath(__file__))
# La variabile d'ambiente serve solo a confronto_tempi.py, per usare una cache vuota
CACHE = os.environ.get("CACHE_SENTIMENT", os.path.join(CARTELLA, "cache"))
RISULTATI = os.path.join(CARTELLA, "risultati")
