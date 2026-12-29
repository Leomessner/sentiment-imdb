"""Trasformazione dei testi in numeri con TF-IDF."""

from sklearn.feature_extraction.text import TfidfVectorizer

from dati import parametri_dati


def parametri_tfidf(variante):
    """Parametri da cui dipendono le matrici TF-IDF (compresi quelli dei dati)."""
    return {"dati": parametri_dati(), "ngrammi": variante["ngrammi"],
            "min_df": variante["min_df"]}


def calcola_tfidf(dati, variante):
    """Impara il vocabolario solo dal train e trasforma train, validation e test."""
    vettorizzatore = TfidfVectorizer(ngram_range=(1, variante["ngrammi"]),
                                     min_df=variante["min_df"], sublinear_tf=True)
    return {"train": vettorizzatore.fit_transform(dati["x_train"]),
            "val": vettorizzatore.transform(dati["x_val"]),
            "test": vettorizzatore.transform(dati["x_test"]),
            "y_train": dati["y_train"], "y_val": dati["y_val"], "y_test": dati["y_test"],
            "vettorizzatore": vettorizzatore}
