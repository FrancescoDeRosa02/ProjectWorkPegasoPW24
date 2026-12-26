"""
Modulo: inventory.py
Scopo: Stima e analisi delle quattro tipologie di scorte aziendali a partire dalle
       previsioni della domanda e dai parametri di approvvigionamento:
         1. Scorta ciclica (Cycle Stock) tramite Lotto Economico di Riordino (EOQ)
         2. Scorta di sicurezza (Safety Stock) basata sull'errore di previsione e sul lead time
         3. Scorta anticipata (Anticipation / Seasonal Stock) per coprire i picchi stagionali
         4. Scorta pipeline (In-Transit / Pipeline Stock) relativa alla merce in transito
       Calcola inoltre il Punto di Riordino (ROP), i giorni di copertura e i costi stimati.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


# Mappa tra livello di servizio desiderato (probabilità di non andare in stock-out
# durante il lead time) e quantile z della distribuzione Normale standard.
FATTORI_Z_SERVIZIO: Dict[float, float] = {
    0.90: 1.2816,
    0.92: 1.4051,
    0.95: 1.6449,
    0.97: 1.8808,
    0.98: 2.0537,
    0.99: 2.3263,
}


@dataclass
class RiepilogoScorte:
    """
    Contenitore completo delle quattro tipologie di scorte e dei principali
    indicatori gestionali ed economici calcolati per uno scenario.
    """
    # Parametri di input utilizzati
    domanda_annua_prevista: float
    domanda_media_mensile: float
    domanda_media_giornaliera: float
    lead_time_giorni: float
    livello_servizio: float
    fattore_z: float
    sigma_errore_mensile: float

    # Lotto di riordino e frequenza
    lotto_eoq: float
    ordini_annui: float

    # Le 4 tipologie di scorte (espresse in cartoni)
    scorta_ciclica: float
    scorta_sicurezza: float
    scorta_anticipata_media: float
    scorta_anticipata_picco: float
    scorta_pipeline: float

    # Profilo mensile (12 mesi) della scorta anticipata per i grafici
    profilo_scorta_anticipata: np.ndarray

    # Indicatori aggregati di sintesi
    scorta_totale_media: float
    scorta_a_magazzino_media: float   # Ciclica + Sicurezza + Anticipata (esclusa merce in transito)
    punto_di_riordino_rop: float      # Domanda durante il lead time + Scorta di sicurezza
    giorni_copertura: float           # Days of Supply (copertura media in giorni)
    costo_mantenimento_annuo_eur: float
    costo_ordinazione_annuo_eur: float
    valore_scorta_totale_eur: float


def ottieni_fattore_z(livello_servizio: float) -> float:
    """
    Restituisce il fattore di sicurezza z corrispondente al livello di servizio scelto.
    Se il valore esatto non è in tabella, seleziona la chiave più vicina.
    """
    chiave_vicina = min(FATTORI_Z_SERVIZIO.keys(), key=lambda k: abs(k - livello_servizio))
    return FATTORI_Z_SERVIZIO[chiave_vicina]


def _calcola_scorta_anticipata(previsione_12m: np.ndarray) -> tuple[float, float, np.ndarray]:
    """
    Calcola la scorta anticipata (stagionale) necessaria per assorbire i picchi
    di domanda previsti nell'arco dei 12 mesi futuri mantenendo un ritmo di
    produzione/approvvigionamento regolare.

    Criterio adottato:
    Per separare la vera stagionalità dal semplice trend crescente (che in azienda
    si gestisce adeguando gradualmente la capacità produttiva), si stima la retta
    di trend delle 12 previsioni mensili e si calcola lo scostamento mensile tra
    tasso regolare (trend) e domanda prevista:
        delta_m = trend_m - F_m
    L'accumulo cumulato traslato a minimo zero rappresenta la scorta anticipata
    presente mese per mese per garantire l'assenza di rotture nei mesi di picco.
    """
    n = len(previsione_12m)
    t = np.arange(1, n + 1, dtype=float)

    # Stima della linea di capacità regolare (trend lineare sui 12 mesi previsti)
    t_medio = float(np.mean(t))
    f_medio = float(np.mean(previsione_12m))
    b = float(np.sum((t - t_medio) * (previsione_12m - f_medio)) / np.sum((t - t_medio) ** 2))
    a = f_medio - b * t_medio
    capacita_regolare = a + b * t

    # Bilancio mensile: positivo nei mesi di bassa domanda (accumulo), negativo nei picchi (utilizzo)
    delta_mensile = capacita_regolare - previsione_12m
    # np.cumsum: calcola la somma progressiva mese dopo mese dell'accumulo/consumo di stock
    cumulato = np.cumsum(delta_mensile)

    # Traslazione: aggiungiamo il minimo valore necessario affinché lo stock non scenda mai sotto zero
    profilo_anticipata = cumulato - float(np.min(cumulato))

    # Se la serie non ha oscillazioni apprezzabili (es. scarto < 1 cartone), azzeriamo eventuali residui numerici
    if float(np.max(profilo_anticipata)) < 1.0:
        profilo_anticipata = np.zeros(n, dtype=float)

    media_annua = float(np.mean(profilo_anticipata))
    picco_massimo = float(np.max(profilo_anticipata))
    return media_annua, picco_massimo, profilo_anticipata


def calcola_scorte(
    previsione_12m: np.ndarray,
    sigma_errore_mensile: float,
    lead_time_giorni: float,
    costo_unitario_eur: float,
    costo_ordine_eur: float,
    tasso_mantenimento: float,
    livello_servizio: float = 0.95,
) -> RiepilogoScorte:
    """
    Calcola le quattro tipologie di scorte (ciclica, di sicurezza, anticipata e pipeline)
    e i relativi indicatori economici e di servizio per un articolo.

    Parametri:
        previsione_12m: array delle 12 previsioni mensili future (in cartoni).
        sigma_errore_mensile: deviazione standard mensile dell'errore di previsione
                              (calcolata sui residui di validazione del metodo scelto).
        lead_time_giorni: tempo di approvvigionamento in giorni.
        costo_unitario_eur: valore unitario del cartone (€).
        costo_ordine_eur: costo fisso per emissione ordine S (€).
        tasso_mantenimento: percentuale annua di mantenimento a scorta h (es. 0.20 = 20%).
        livello_servizio: probabilità target di copertura della domanda (es. 0.95 = 95%).

    Ritorna:
        RiepilogoScorte: oggetto con tutte le grandezze stimate.
    """
    # Domanda aggregata e tassi medi (convenzione commerciale: 1 mese = 30 giorni, 1 anno = 360 giorni)
    domanda_annua = float(np.sum(previsione_12m))
    domanda_mensile = domanda_annua / 12.0
    domanda_giornaliera = domanda_annua / 360.0
    lead_time_mesi = lead_time_giorni / 30.0

    # Costo unitario annuo di mantenimento a magazzino H = costo_unitario * h
    costo_mant_unitario = costo_unitario_eur * tasso_mantenimento

    # 1. SCORTA CICLICA (Cycle Stock) tramite formula EOQ di Wilson:
    #    Q* = sqrt(2 * D_annua * S / H)  -->  Scorta ciclica media = Q* / 2
    #    max(..., 0.01) protegge da eventuali divisioni per zero in scenari estremi
    lotto_eoq = float(np.sqrt((2.0 * domanda_annua * costo_ordine_eur) / max(costo_mant_unitario, 0.01)))
    scorta_ciclica = lotto_eoq / 2.0
    ordini_annui = domanda_annua / max(lotto_eoq, 1.0)

    # 2. SCORTA DI SICUREZZA (Safety Stock):
    #    SS = z * sigma_errore_mensile * sqrt(L_mesi)
    #    Protegge dall'incertezza della domanda/previsione durante il lead time.
    z = ottieni_fattore_z(livello_servizio)
    scorta_sicurezza = float(z * sigma_errore_mensile * np.sqrt(max(lead_time_mesi, 0.0)))

    # 3. SCORTA ANTICIPATA (Anticipation / Seasonal Stock):
    #    Stock accumulato nei mesi di bassa domanda per fronteggiare i picchi stagionali.
    scorta_ant_media, scorta_ant_picco, profilo_ant = _calcola_scorta_anticipata(previsione_12m)

    # 4. SCORTA PIPELINE (In-Transit Stock):
    #    Quantità mediamente in viaggio tra stabilimento/fornitore e magazzino durante il lead time:
    #    SP = domanda_giornaliera * lead_time_giorni
    scorta_pipeline = float(domanda_giornaliera * lead_time_giorni)

    # Indicatori aggregati e KPI economici
    scorta_a_magazzino = scorta_ciclica + scorta_sicurezza + scorta_ant_media
    scorta_totale = scorta_a_magazzino + scorta_pipeline
    rop = scorta_pipeline + scorta_sicurezza
    giorni_copertura = scorta_totale / max(domanda_giornaliera, 0.01)

    costo_mantenimento_annuo = scorta_totale * costo_mant_unitario
    costo_ordinazione_annuo = ordini_annui * costo_ordine_eur
    valore_scorta_totale = scorta_totale * costo_unitario_eur

    return RiepilogoScorte(
        domanda_annua_prevista=domanda_annua,
        domanda_media_mensile=domanda_mensile,
        domanda_media_giornaliera=domanda_giornaliera,
        lead_time_giorni=lead_time_giorni,
        livello_servizio=livello_servizio,
        fattore_z=z,
        sigma_errore_mensile=sigma_errore_mensile,
        lotto_eoq=lotto_eoq,
        ordini_annui=ordini_annui,
        scorta_ciclica=scorta_ciclica,
        scorta_sicurezza=scorta_sicurezza,
        scorta_anticipata_media=scorta_ant_media,
        scorta_anticipata_picco=scorta_ant_picco,
        scorta_pipeline=scorta_pipeline,
        profilo_scorta_anticipata=profilo_ant,
        scorta_totale_media=scorta_totale,
        scorta_a_magazzino_media=scorta_a_magazzino,
        punto_di_riordino_rop=rop,
        giorni_copertura=giorni_copertura,
        costo_mantenimento_annuo_eur=costo_mantenimento_annuo,
        costo_ordinazione_annuo_eur=costo_ordinazione_annuo,
        valore_scorta_totale_eur=valore_scorta_totale,
    )
