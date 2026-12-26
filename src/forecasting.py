"""
Modulo: forecasting.py
Scopo: Implementazione trasparente e commentata dei 5 metodi previsionali della domanda
       richiesti dalla traccia, valutazione dell'accuratezza tramite indicatori di errore
       (MAE, MSE, RMSE, MAPE, Bias) e selezione automatica del modello più adatto.

Metodi implementati:
  1. Media Mobile Semplice (SMA)
  2. Media Mobile Ponderata (WMA)
  3. Attenuazione Esponenziale Semplice (SES)
  4. Proiezione del Trend mediante Regressione Lineare (RL)
  5. Metodo Moltiplicativo Stagionale (MMS)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class RisultatoModello:
    """
    Contenitore strutturato per i risultati di un singolo metodo previsionale.
    Raccoglie le stime storiche (in-sample/validazione), le previsioni future,
    gli errori calcolati sulla finestra di test e i parametri stimati.
    """
    nome_metodo: str
    codice_metodo: str
    stima_storica: np.ndarray        # Previsioni sul periodo storico (lunghezza N, con NaN iniziali se necessario)
    previsione_futura: np.ndarray    # Previsioni sui prossimi H mesi (default H=12)
    residui_test: np.ndarray         # Errori (y_reale - y_previsto) sugli ultimi 12 mesi di validazione
    mae: float                       # Errore Medio Assoluto
    mse: float                       # Errore Quadratico Medio
    rmse: float                      # Radice dell'Errore Quadratico Medio
    mape: float                      # Errore Percentuale Medio Assoluto (%)
    bias: float                      # Errore Medio con segno (ME)
    std_errore: float                # Deviazione standard dei residui di validazione (usata per scorta di sicurezza)
    dettagli_parametri: str          # Descrizione leggibile dei parametri stimati/impiegati


def calcola_metriche_errore(y_reale: np.ndarray, y_prev: np.ndarray) -> Dict[str, float]:
    """
    Calcola i principali indicatori di accuratezza previsionale confrontando
    i valori osservati con quelli previsti su una finestra di validazione comune.
    """
    residui = y_reale - y_prev
    mae = float(np.mean(np.abs(residui)))   # np.abs + np.mean: media degli scostamenti assoluti
    mse = float(np.mean(residui ** 2))      # Media degli errori elevati al quadrato
    rmse = float(np.sqrt(mse))              # np.sqrt: radice quadrata per tornare nell'unità originale (cartoni)
    # np.where(cond, val_vero, val_falso): sostituisce eventuali zeri con 1.0 per evitare divisioni per zero
    denominatore = np.where(y_reale == 0, 1.0, y_reale)
    mape = float(np.mean(np.abs(residui / denominatore)) * 100.0)
    bias = float(np.mean(residui))
    # np.std(..., ddof=1): deviazione standard campionaria (divisore N - 1) dei residui di validazione
    std_err = float(np.std(residui, ddof=1)) if len(residui) > 1 else rmse

    return {
        "mae": mae,
        "mse": mse,
        "rmse": rmse,
        "mape": mape,
        "bias": bias,
        "std_errore": std_err,
    }


def _media_mobile_semplice(
    y: np.ndarray,
    finestra: int = 3,
    orizzonte: int = 12,
    mesi_test: int = 12,
) -> RisultatoModello:
    """
    1. Media Mobile Semplice (SMA):
       Stima la domanda del periodo t come media aritmetica degli ultimi k periodi.
       Adatta a serie stazionarie con oscillazioni casuali contenute.
    """
    n = len(y)
    stima = np.full(n, np.nan, dtype=float)

    # Previsione 1-step-ahead: per ogni mese t >= finestra usiamo i k mesi precedenti
    for i in range(finestra, n):
        stima[i] = np.mean(y[i - finestra : i])

    # Previsione futura: proiezione costante dell'ultima media mobile disponibile
    valore_futuro = float(np.mean(y[-finestra:]))
    previsione_futura = np.full(orizzonte, max(valore_futuro, 1.0), dtype=float)

    # Valutazione dell'accuratezza sulla finestra di test comune (ultimi 12 mesi)
    y_test = y[-mesi_test:]
    p_test = stima[-mesi_test:]
    metriche = calcola_metriche_errore(y_test, p_test)

    return RisultatoModello(
        nome_metodo="Media Mobile Semplice (SMA)",
        codice_metodo="SMA",
        stima_storica=stima,
        previsione_futura=previsione_futura,
        residui_test=y_test - p_test,
        dettagli_parametri=f"Finestra k = {finestra} mesi",
        **metriche,
    )


def _media_mobile_ponderata(
    y: np.ndarray,
    pesi: Tuple[float, ...] = (0.2, 0.3, 0.5),
    orizzonte: int = 12,
    mesi_test: int = 12,
) -> RisultatoModello:
    """
    2. Media Mobile Ponderata (WMA):
       Assegna un peso maggiore alle osservazioni più recenti rispetto a quelle
       più lontane nel tempo, risultando più reattiva della SMA ai cambiamenti recenti.
    """
    w = np.array(pesi, dtype=float)
    w = w / np.sum(w)  # Normalizzazione di sicurezza affinché la somma dei pesi sia 1
    k = len(w)
    n = len(y)
    stima = np.full(n, np.nan, dtype=float)  # np.full: inizializza il vettore con NaN nei primi k mesi

    for i in range(k, n):
        # np.dot(vettore_domanda, pesi): prodotto scalare che calcola la somma ponderata in una sola riga
        stima[i] = float(np.dot(y[i - k : i], w))

    # Previsione futura basata sugli ultimi k mesi osservati
    valore_futuro = float(np.dot(y[-k:], w))
    previsione_futura = np.full(orizzonte, max(valore_futuro, 1.0), dtype=float)

    y_test = y[-mesi_test:]
    p_test = stima[-mesi_test:]
    metriche = calcola_metriche_errore(y_test, p_test)

    pesi_str = ", ".join(f"{p:.2f}" for p in w)
    return RisultatoModello(
        nome_metodo="Media Mobile Ponderata (WMA)",
        codice_metodo="WMA",
        stima_storica=stima,
        previsione_futura=previsione_futura,
        residui_test=y_test - p_test,
        dettagli_parametri=f"Pesi (dal più vecchio al più recente) = [{pesi_str}]",
        **metriche,
    )


def _attenuazione_esponenziale(
    y: np.ndarray,
    alpha: float = 0.30,
    orizzonte: int = 12,
    mesi_test: int = 12,
) -> RisultatoModello:
    """
    3. Attenuazione Esponenziale Semplice (SES):
       Aggiorna la previsione combinando l'ultima domanda osservata (peso alpha)
       e l'ultima previsione effettuata (peso 1 - alpha):
       F_t = alpha * Y_{t-1} + (1 - alpha) * F_{t-1}
    """
    n = len(y)
    stima = np.zeros(n, dtype=float)
    # Inizializzazione classica: prima stima uguale alla prima osservazione
    stima[0] = y[0]

    for i in range(1, n):
        stima[i] = alpha * y[i - 1] + (1.0 - alpha) * stima[i - 1]

    # Livello finale per la proiezione futura
    livello_finale = alpha * y[-1] + (1.0 - alpha) * stima[-1]
    previsione_futura = np.full(orizzonte, max(float(livello_finale), 1.0), dtype=float)

    y_test = y[-mesi_test:]
    p_test = stima[-mesi_test:]
    metriche = calcola_metriche_errore(y_test, p_test)

    return RisultatoModello(
        nome_metodo="Attenuazione Esponenziale (SES)",
        codice_metodo="SES",
        stima_storica=stima,
        previsione_futura=previsione_futura,
        residui_test=y_test - p_test,
        dettagli_parametri=f"Costante di smorzamento α = {alpha:.2f}",
        **metriche,
    )


def _stima_retta_ols(t: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """
    Funzione ausiliaria per stimare intercetta (a) e pendenza (b) della retta
    di regressione lineare y = a + b * t con il metodo dei minimi quadrati ordinari.
    """
    t_medio = float(np.mean(t))
    y_medio = float(np.mean(y))
    numeratore = float(np.sum((t - t_medio) * (y - y_medio)))
    denominatore = float(np.sum((t - t_medio) ** 2))
    b = numeratore / denominatore if denominatore != 0 else 0.0
    a = y_medio - b * t_medio
    return a, b


def _regressione_lineare(
    y: np.ndarray,
    orizzonte: int = 12,
    mesi_test: int = 12,
) -> RisultatoModello:
    """
    4. Proiezione del Trend mediante Regressione Lineare (RL):
       Modella la serie come funzione lineare del tempo: Y_t = a + b * t.

       Nota metodologica importante:
       - Per valutare l'accuratezza in modo rigoroso (out-of-sample), i parametri
         (a_train, b_train) vengono stimati solo sui primi N - 12 mesi e testati
         sugli ultimi 12 mesi (evitando di "barare" usando dati futuri).
       - Per la previsione dei 12 mesi futuri, i parametri (a_full, b_full) vengono
         poi ricalcolati sull'intera serie storica disponibile.
    """
    n = len(y)
    t = np.arange(1, n + 1, dtype=float)
    n_train = n - mesi_test

    # Fase 1: validazione out-of-sample sugli ultimi 12 mesi
    a_train, b_train = _stima_retta_ols(t[:n_train], y[:n_train])
    stima_validazione = np.maximum(a_train + b_train * t, 1.0)

    y_test = y[-mesi_test:]
    p_test = stima_validazione[-mesi_test:]
    metriche = calcola_metriche_errore(y_test, p_test)

    # Fase 2: stima finale su tutta la serie storica per proiettare i prossimi 12 mesi
    a_full, b_full = _stima_retta_ols(t, y)
    t_futuro = np.arange(n + 1, n + orizzonte + 1, dtype=float)
    previsione_futura = np.maximum(a_full + b_full * t_futuro, 1.0)

    return RisultatoModello(
        nome_metodo="Regressione Lineare (Trend)",
        codice_metodo="RL",
        stima_storica=stima_validazione,
        previsione_futura=previsione_futura,
        residui_test=y_test - p_test,
        dettagli_parametri=f"y = {a_full:.1f} + ({b_full:+.2f}) · t",
        **metriche,
    )


def _calcola_indici_stagionali(
    y: np.ndarray,
    t: np.ndarray,
    mesi: np.ndarray,
) -> Tuple[float, float, np.ndarray]:
    """
    Calcola trend lineare e 12 indici stagionali moltiplicativi normalizzati
    (la cui media è pari a 1.0) su una porzione di serie storica.
    """
    a, b = _stima_retta_ols(t, y)
    trend = np.maximum(a + b * t, 1.0)
    rapporti = y / trend

    indici = np.ones(12, dtype=float)
    for m in range(1, 13):
        maschera = mesi == m
        if np.any(maschera):
            indici[m - 1] = float(np.mean(rapporti[maschera]))

    # Normalizzazione: la somma dei 12 indici mensili deve valere esattamente 12
    indici = indici / np.mean(indici)
    return a, b, indici


def _metodo_moltiplicativo_stagionale(
    y: np.ndarray,
    mesi: np.ndarray,
    orizzonte: int = 12,
    mesi_test: int = 12,
) -> RisultatoModello:
    """
    5. Metodo Moltiplicativo Stagionale (MMS):
       Combina una componente di trend lineare T_t con 12 indici stagionali
       moltiplicativi I_m:  F_t = (a + b * t) * I_{mese(t)}.

       Come per la regressione lineare, la valutazione dell'accuratezza avviene
       in modalità out-of-sample (addestramento sui primi 24 mesi, test sugli ultimi 12),
       mentre la previsione futura sfrutta tutti i 36 mesi storici.
    """
    n = len(y)
    t = np.arange(1, n + 1, dtype=float)
    n_train = n - mesi_test

    # Fase 1: stima su training set (primi 24 mesi) e test sugli ultimi 12 mesi
    a_tr, b_tr, indici_tr = _calcola_indici_stagionali(
        y[:n_train], t[:n_train], mesi[:n_train]
    )
    trend_val = np.maximum(a_tr + b_tr * t, 1.0)
    stima_validazione = np.maximum(trend_val * indici_tr[mesi - 1], 1.0)

    y_test = y[-mesi_test:]
    p_test = stima_validazione[-mesi_test:]
    metriche = calcola_metriche_errore(y_test, p_test)

    # Fase 2: stima su tutta la serie storica (36 mesi) per la previsione futura
    a_full, b_full, indici_full = _calcola_indici_stagionali(y, t, mesi)
    t_futuro = np.arange(n + 1, n + orizzonte + 1, dtype=float)
    # L'operatore modulo (%) fa ripartire il conteggio dei mesi da 1 dopo dicembre (12)
    ultimo_mese = int(mesi[-1])
    mesi_futuri = np.array([((ultimo_mese + h - 1) % 12) + 1 for h in range(1, orizzonte + 1)])
    trend_futuro = np.maximum(a_full + b_full * t_futuro, 1.0)
    # Indicizzazione vettoriale: applica a ciascun mese futuro il corrispondente indice stagionale
    previsione_futura = np.maximum(trend_futuro * indici_full[mesi_futuri - 1], 1.0)

    min_idx = float(np.min(indici_full))
    max_idx = float(np.max(indici_full))
    return RisultatoModello(
        nome_metodo="Metodo Moltiplicativo Stagionale (MMS)",
        codice_metodo="MMS",
        stima_storica=stima_validazione,
        previsione_futura=previsione_futura,
        residui_test=y_test - p_test,
        dettagli_parametri=(
            f"Trend ({b_full:+.2f}/mese), indici stagionali in [{min_idx:.2f}, {max_idx:.2f}]"
        ),
        **metriche,
    )


def esegui_confronto_modelli(
    df_articolo: pd.DataFrame,
    finestra_sma: int = 3,
    alpha_ses: float = 0.30,
    orizzonte: int = 12,
    mesi_test: int = 12,
    criterio_selezione: str = "RMSE",
) -> Tuple[Dict[str, RisultatoModello], pd.DataFrame, str]:
    """
    Applica tutti e 5 i metodi previsionali alla serie storica di un articolo,
    costruisce una tabella comparativa degli indicatori di errore e individua
    automaticamente il metodo migliore secondo il criterio scelto (RMSE o MAPE).

    Ritorna:
        - dizionario {codice_metodo: RisultatoModello}
        - DataFrame riassuntivo ordinato per accuratezza crescente di errore
        - codice_metodo del modello migliore (es. 'SES', 'RL', 'MMS', ...)
    """
    df_ord = df_articolo.sort_values("periodo").reset_index(drop=True)
    y = df_ord["domanda"].to_numpy(dtype=float)
    mesi = df_ord["mese"].to_numpy(dtype=int)

    risultati: Dict[str, RisultatoModello] = {}
    for mod in [
        _media_mobile_semplice(y, finestra=finestra_sma, orizzonte=orizzonte, mesi_test=mesi_test),
        _media_mobile_ponderata(y, pesi=(0.2, 0.3, 0.5), orizzonte=orizzonte, mesi_test=mesi_test),
        _attenuazione_esponenziale(y, alpha=alpha_ses, orizzonte=orizzonte, mesi_test=mesi_test),
        _regressione_lineare(y, orizzonte=orizzonte, mesi_test=mesi_test),
        _metodo_moltiplicativo_stagionale(y, mesi=mesi, orizzonte=orizzonte, mesi_test=mesi_test),
    ]:
        risultati[mod.codice_metodo] = mod

    # Costruzione tabella comparativa leggibile per la dashboard e per il report
    righe = []
    for cod, res in risultati.items():
        righe.append(
            {
                "Codice": cod,
                "Metodo Previsionale": res.nome_metodo,
                "MAE": round(res.mae, 2),
                "MSE": round(res.mse, 2),
                "RMSE": round(res.rmse, 2),
                "MAPE (%)": round(res.mape, 2),
                "Bias (ME)": round(res.bias, 2),
                "Parametri": res.dettagli_parametri,
            }
        )

    colonna_ord = "MAPE (%)" if criterio_selezione.upper() == "MAPE" else "RMSE"
    tabella_errori = (
        pd.DataFrame(righe)
        .sort_values(by=colonna_ord, ascending=True)
        .reset_index(drop=True)
    )
    miglior_codice = str(tabella_errori.loc[0, "Codice"])

    return risultati, tabella_errori, miglior_codice


def genera_date_future(df_articolo: pd.DataFrame, orizzonte: int = 12) -> pd.DatetimeIndex:
    """
    Restituisce le date mensili successive all'ultima osservazione storica
    presente nel DataFrame (es. Gen 2026 - Dic 2026).
    """
    ultima_data = pd.to_datetime(df_articolo["data"]).max()
    prima_data_futura = ultima_data + pd.DateOffset(months=1)
    return pd.date_range(start=prima_data_futura, periods=orizzonte, freq="MS")
