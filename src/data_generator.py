"""
Modulo: data_generator.py
Scopo: Definizione dell'anagrafica dei 4 articoli di Luigi Lavazza S.p.A., generazione
       riproducibile delle serie storiche mensili della domanda (36 mesi: Gen 2023 - Dic 2025)
       e applicazione delle trasformazioni di scenario (what-if) su variabilità, trend e stagionalità.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


# Anagrafica logistica ed economica dei 4 articoli selezionati.
# L'unità di misura della domanda è il "cartone" (collo logistico) gestito da un
# centro distributivo regionale di Luigi Lavazza S.p.A. (area Nord-Ovest).
ANAGRAFICA_ARTICOLI: Dict[str, Dict] = {
    "ART01": {
        "codice": "ART01",
        "nome": "Lavazza Qualità Rossa (Macinato 2x250 g)",
        "nome_breve": "Qualità Rossa",
        "unita_logistica": "Cartone da 12 confezioni (6 kg)",
        "canale_prevalente": "GDO (Grande Distribuzione Organizzata)",
        "andamento_atteso": "Stazionario",
        "descrizione_domanda": (
            "Prodotto storico e maturo ad alta rotazione: la domanda rimane stabile "
            "nel corso dell'anno intorno a un livello medio costante, con oscillazioni "
            "casuali contenute e senza trend né stagionalità marcata."
        ),
        # Parametri logistici ed economici di base
        "lead_time_giorni": 10,          # Tempo di consegna stabilimento -> deposito (giorni)
        "costo_unitario_eur": 48.0,      # Valore medio di un cartone (€)
        "costo_ordine_eur": 120.0,       # Costo fisso amministrativo/logistico per ordine S (€)
        "tasso_mantenimento": 0.20,      # Costo annuo di mantenimento h (% del valore)
        "livello_servizio": 0.95,        # Livello di servizio target (95%)
    },
    "ART02": {
        "codice": "ART02",
        "nome": "Lavazza Eco Caps A Modo Mio (Capsule 36 pz)",
        "nome_breve": "Eco Caps A Modo Mio",
        "unita_logistica": "Cartone da 8 confezioni",
        "canale_prevalente": "GDO + E-commerce diretto",
        "andamento_atteso": "Trend crescente",
        "descrizione_domanda": (
            "Linea di capsule compostabili in forte espansione, trainata dalla diffusione "
            "domestica dei sistemi a capsula e dall'attenzione alla sostenibilità. "
            "Presenta una crescita costante mese su mese con rumore moderato."
        ),
        "lead_time_giorni": 15,
        "costo_unitario_eur": 72.0,
        "costo_ordine_eur": 150.0,
        "tasso_mantenimento": 0.22,
        "livello_servizio": 0.95,
    },
    "ART03": {
        "codice": "ART03",
        "nome": "Lavazza Cold Brew Ready-to-Drink",
        "nome_breve": "Cold Brew RTD",
        "unita_logistica": "Cartone da 24 lattine (200 ml)",
        "canale_prevalente": "GDO + Bar / Convenience Store",
        "andamento_atteso": "Stagionale (con lieve trend)",
        "descrizione_domanda": (
            "Bevanda fredda al caffè pronta al consumo: la domanda mostra una marcata "
            "stagionalità estiva (picchi tra giugno e agosto) e volumi molto più ridotti "
            "nei mesi invernali, accompagnati da una graduale crescita negli anni."
        ),
        "lead_time_giorni": 14,
        "costo_unitario_eur": 38.0,
        "costo_ordine_eur": 140.0,
        "tasso_mantenimento": 0.24,      # Più alto per vincoli di shelf-life del prodotto RTD
        "livello_servizio": 0.95,
    },
    "ART04": {
        "codice": "ART04",
        "nome": "Lavazza ¡Tierra! Bio-Organic Selezione Bar (Grani 1 kg)",
        "nome_breve": "¡Tierra! Bio Grani",
        "unita_logistica": "Cartone da 6 sacchi da 1 kg",
        "canale_prevalente": "Ho.Re.Ca. (Bar, Hotel, Ristoranti)",
        "andamento_atteso": "Irregolare / Alta variabilità",
        "descrizione_domanda": (
            "Miscela biologica certificata destinata soprattutto al canale Ho.Re.Ca. "
            "e a forniture dedicate: la domanda risente di ordini discontinui, eventi e "
            "campagne promozionali, mostrando un'elevata variabilità casuale."
        ),
        "lead_time_giorni": 21,          # Lead time più lungo per lotti certificati bio
        "costo_unitario_eur": 85.0,
        "costo_ordine_eur": 180.0,
        "tasso_mantenimento": 0.20,
        "livello_servizio": 0.95,
    },
}


def genera_serie_storiche(seed: int = 42) -> pd.DataFrame:
    """
    Genera in modo deterministico e riproducibile le serie storiche mensili
    della domanda per i 4 articoli Lavazza su un orizzonte di 36 mesi
    (da gennaio 2023 a dicembre 2025).

    Parametri:
        seed (int): seme del generatore pseudo-casuale per garantire risultati replicabili.

    Ritorna:
        pd.DataFrame: tabella con colonne ['data', 'periodo', 'anno', 'mese',
                      'codice_articolo', 'nome_articolo', 'domanda'].
    """
    # np.random.default_rng(seed): crea un generatore pseudo-casuale isolato e riproducibile
    rng = np.random.default_rng(seed)

    # pd.date_range(..., freq="MS"): genera 36 date mensili con inizio al primo giorno del mese (Month Start)
    date_mensili = pd.date_range(start="2023-01-01", periods=36, freq="MS")
    t = np.arange(1, 37)  # np.arange: vettore numerico sequenziale da 1 a 36
    mesi = date_mensili.month.to_numpy()  # Estrae il numero del mese (1..12) come array NumPy

    # ------------------------------------------------------------------
    # ART01: Domanda stazionaria (media ~1200 cartoni/mese, lieve persistenza mensile)
    # ------------------------------------------------------------------
    # Prodotto maturo con media costante e lieve inerzia tra mesi consecutivi (AR(1))
    eps_art01 = rng.normal(loc=0.0, scale=28.0, size=36)  # Estrae 36 scostamenti da distribuzione Normale
    scost_art01 = np.zeros(36)
    for i in range(36):
        scost_art01[i] = (0.55 * scost_art01[i - 1] if i > 0 else 0.0) + eps_art01[i]
    # np.round(...).clip(min=50): arrotonda all'intero e impone un valore minimo positivo realistico
    domanda_art01 = np.round(1200.0 + scost_art01).clip(min=50)

    # ------------------------------------------------------------------
    # ART02: Domanda con trend lineare crescente (da ~520 a ~1180 cartoni/mese)
    # ------------------------------------------------------------------
    # Crescita strutturale di +19 cartoni al mese + rumore moderato
    trend_art02 = 500.0 + 19.0 * t
    rumore_art02 = rng.normal(loc=0.0, scale=30.0, size=36)
    domanda_art02 = np.round(trend_art02 + rumore_art02).clip(min=50)

    # ------------------------------------------------------------------
    # ART03: Domanda fortemente stagionale (moltiplicativa) + lieve trend
    # ------------------------------------------------------------------
    # Picco estivo marcato tra giugno e agosto (indici fino a 1.88), minimo in inverno (0.42)
    trend_art03 = 580.0 + 4.5 * t
    stag_art03 = np.array([0.44, 0.46, 0.68, 0.94, 1.28, 1.66, 1.88, 1.78, 1.18, 0.74, 0.50, 0.46])
    # Normalizziamo gli indici affinché la media sia esattamente 1.0
    stag_art03 = stag_art03 / stag_art03.mean()
    rumore_rel_art03 = rng.normal(loc=0.0, scale=0.04, size=36)  # Rumore ±4% proporzionale
    domanda_art03 = np.round(trend_art03 * stag_art03[mesi - 1] * (1.0 + rumore_rel_art03)).clip(min=40)

    # ------------------------------------------------------------------
    # ART04: Domanda irregolare ad alta variabilità casuale (canale Ho.Re.Ca.)
    # ------------------------------------------------------------------
    # Media intorno a 430 cartoni/mese con salto di regime nel terzo anno (nuovi contratti Ho.Re.Ca.),
    # deviazione standard elevata e picchi sporadici legati a eventi e promozioni
    livello_art04 = np.where(t <= 22, 410.0, 505.0)
    rumore_art04 = rng.normal(loc=0.0, scale=86.0, size=36)
    picchi_promo = np.zeros(36)
    indici_picchi = [4, 11, 17, 22, 29, 34]
    valori_picchi = [135, 150, -100, 140, 155, -90]
    for idx, val in zip(indici_picchi, valori_picchi):
        picchi_promo[idx] = val
    domanda_art04 = np.round(livello_art04 + rumore_art04 + picchi_promo).clip(min=120)

    # Assemblaggio in un unico DataFrame in formato lungo ("tidy data")
    serie_map = {
        "ART01": domanda_art01,
        "ART02": domanda_art02,
        "ART03": domanda_art03,
        "ART04": domanda_art04,
    }

    righe: List[Dict] = []
    for codice, valori in serie_map.items():
        nome = ANAGRAFICA_ARTICOLI[codice]["nome"]
        for i in range(36):
            righe.append(
                {
                    "data": date_mensili[i].strftime("%Y-%m-%d"),
                    "periodo": int(t[i]),
                    "anno": int(date_mensili[i].year),
                    "mese": int(date_mensili[i].month),
                    "codice_articolo": codice,
                    "nome_articolo": nome,
                    "domanda": int(valori[i]),
                }
            )

    return pd.DataFrame(righe)


def salva_dataset(cartella_dati: Path, seed: int = 42) -> Tuple[Path, Path]:
    """
    Genera e salva su disco il file CSV delle serie storiche e il file JSON
    con i parametri logistici ed economici dei 4 articoli.
    """
    cartella_dati.mkdir(parents=True, exist_ok=True)
    df = genera_serie_storiche(seed=seed)

    percorso_csv = cartella_dati / "lavazza_domanda.csv"
    percorso_json = cartella_dati / "lavazza_parametri.json"

    df.to_csv(percorso_csv, index=False, encoding="utf-8")
    with open(percorso_json, "w", encoding="utf-8") as f:
        json.dump(ANAGRAFICA_ARTICOLI, f, indent=2, ensure_ascii=False)

    return percorso_csv, percorso_json


def carica_dataset(cartella_dati: Path) -> Tuple[pd.DataFrame, Dict[str, Dict]]:
    """
    Carica il dataset CSV e i parametri JSON dalla cartella dati.
    Se i file non esistono ancora, li genera automaticamente.
    """
    percorso_csv = cartella_dati / "lavazza_domanda.csv"
    percorso_json = cartella_dati / "lavazza_parametri.json"

    if not percorso_csv.exists() or not percorso_json.exists():
        salva_dataset(cartella_dati)

    df = pd.read_csv(percorso_csv, parse_dates=["data"])
    with open(percorso_json, "r", encoding="utf-8") as f:
        parametri = json.load(f)

    return df, parametri


def applica_scenario_domanda(
    df_articolo: pd.DataFrame,
    moltiplicatore_variabilita: float = 1.0,
    variazione_trend_pct: float = 0.0,
    moltiplicatore_stagionalita: float = 1.0,
) -> pd.DataFrame:
    """
    Costruisce una serie storica simulata (analisi what-if) a partire dai dati reali
    dell'articolo, scomponendo la serie in trend lineare, profilo stagionale e componente
    casuale residua, per poi ricombinarli secondo i parametri impostati dall'utente.

    Parametri:
        df_articolo: DataFrame filtrato sul singolo articolo, ordinato per periodo.
        moltiplicatore_variabilita: fattore scala del rumore residuo (1.0 = invariato).
        variazione_trend_pct: variazione della pendenza del trend in punti percentuali
                              annui rispetto al livello medio (0.0 = invariato).
        moltiplicatore_stagionalita: fattore scala dell'ampiezza stagionale
                                     (1.0 = invariato, 0.0 = nessuna stagionalità).

    Ritorna:
        pd.DataFrame: copia del DataFrame con colonna 'domanda' aggiornata allo scenario.
    """
    # .copy().sort_values(...).reset_index(drop=True): crea una copia sicura ordinata per tempo
    # evitando di modificare il DataFrame originale in memoria
    df_sim = df_articolo.copy().sort_values("periodo").reset_index(drop=True)
    y = df_sim["domanda"].to_numpy(dtype=float)  # Converte la colonna Pandas in array numerico NumPy
    t = df_sim["periodo"].to_numpy(dtype=float)
    mesi = df_sim["mese"].to_numpy(dtype=int)

    # np.isclose: confronta numeri decimali con tolleranza, evitando errori di arrotondamento float
    if (
        np.isclose(moltiplicatore_variabilita, 1.0)
        and np.isclose(variazione_trend_pct, 0.0)
        and np.isclose(moltiplicatore_stagionalita, 1.0)
    ):
        return df_sim

    # 1. Stima del trend lineare di base: T(t) = a + b * t
    t_medio = t.mean()
    y_medio = y.mean()
    b_base = np.sum((t - t_medio) * (y - y_medio)) / np.sum((t - t_medio) ** 2)
    a_base = y_medio - b_base * t_medio
    trend_base = np.maximum(a_base + b_base * t, 1.0)

    # 2. Stima degli indici stagionali mensili moltiplicativi (media normalizzata = 1.0)
    rapporti = y / trend_base
    indici_stag = np.ones(12)
    for m in range(1, 13):
        maschera = mesi == m
        if np.any(maschera):
            indici_stag[m - 1] = np.mean(rapporti[maschera])
    indici_stag = indici_stag / np.mean(indici_stag)
    stag_base = indici_stag[mesi - 1]

    # 3. Estrazione della componente casuale (residuo additivo rispetto a trend * stagionalità)
    componente_strutturale = trend_base * stag_base
    residuo_base = y - componente_strutturale

    # 4. Applicazione delle modifiche di scenario:
    #    - Trend: aggiungiamo una pendenza pari a (variazione_trend_pct% annuo della media),
    #      centrata sul periodo medio così da non falsare artificialmente il volume medio storico
    delta_b = (y_medio * (variazione_trend_pct / 100.0)) / 12.0
    b_nuovo = b_base + delta_b
    trend_nuovo = np.maximum(y_medio + b_nuovo * (t - t_medio), 20.0)

    #    - Stagionalità: scaliamo la distanza da 1.0 (es. 0.0 azzera, 2.0 raddoppia l'ampiezza).
    #      Se l'articolo non possiede stagionalità nativa apprezzabile ma l'utente alza lo slider
    #      oltre 1.0, introduciamo un profilo stagionale sinusoidale realistico per consentire la simulazione.
    ampiezza_nativa = float(np.max(np.abs(indici_stag - 1.0)))
    if ampiezza_nativa < 0.10 and moltiplicatore_stagionalita > 1.0:
        onda_simulata = 1.0 + 0.28 * (moltiplicatore_stagionalita - 1.0) * np.sin(
            2.0 * np.pi * (np.arange(12) - 3) / 12.0
        )
        indici_stag_nuovi = onda_simulata
    else:
        indici_stag_nuovi = 1.0 + (indici_stag - 1.0) * moltiplicatore_stagionalita
    indici_stag_nuovi = np.clip(indici_stag_nuovi, 0.15, 3.0)
    indici_stag_nuovi = indici_stag_nuovi / np.mean(indici_stag_nuovi)
    stag_nuova = indici_stag_nuovi[mesi - 1]

    #    - Variabilità: scaliamo la componente casuale residua
    residuo_nuovo = residuo_base * moltiplicatore_variabilita

    # 5. Ricomposizione della serie storica simulata (imponendo domanda minima positiva)
    y_sim = np.round(trend_nuovo * stag_nuova + residuo_nuovo).clip(min=20)
    df_sim["domanda"] = y_sim.astype(int)

    return df_sim


if __name__ == "__main__":
    # Se eseguito direttamente, genera i file nella cartella data/ del progetto
    cartella = Path(__file__).resolve().parent.parent / "data"
    csv_path, json_path = salva_dataset(cartella)
    print(f"Dataset generato correttamente:\n - {csv_path}\n - {json_path}")
