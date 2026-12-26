"""
Applicazione: app.py
Scopo: Mini-dashboard web interattiva realizzata con Streamlit e Plotly per la
       previsione della domanda e la pianificazione delle scorte di Luigi Lavazza S.p.A.

Project Work 24 - CdS Informatica per le Aziende Digitali (L-31) - Università Pegaso.
Avvio locale:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.data_generator import applica_scenario_domanda, carica_dataset
from src.forecasting import (
    RisultatoModello,
    esegui_confronto_modelli,
    genera_date_future,
)
from src.inventory import RiepilogoScorte, calcola_scorte


# ---------------------------------------------------------------------------
# Configurazione generale della pagina Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Lavazza S.p.A. | Previsione Domanda & Scorte",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Palette cromatica coerente con l'identità aziendale Lavazza (blu navy, oro/ambra, rosso, azzurro)
COLORI_SCORTE = {
    "Scorta Ciclica": "#1B365D",
    "Scorta di Sicurezza": "#C8102E",
    "Scorta Anticipata": "#D99B26",
    "Scorta Pipeline": "#3A86A8",
}

COLORI_METODI = {
    "SMA": "#6C757D",
    "WMA": "#2A9D8F",
    "SES": "#E76F51",
    "RL": "#264653",
    "MMS": "#C8102E",
}


# @st.cache_data: decoratore Streamlit che memorizza in cache il risultato della funzione
# evitando di rileggere CSV e JSON dal disco a ogni movimento degli slider.
@st.cache_data
def carica_dati_progetto() -> tuple[pd.DataFrame, Dict[str, Dict]]:
    """
    Carica una sola volta in cache il dataset storico e i parametri logistici
    per mantenere reattiva l'interfaccia durante le simulazioni.
    """
    cartella_dati = Path(__file__).resolve().parent / "data"
    return carica_dataset(cartella_dati)


def costruisci_grafico_domanda(
    df_base: pd.DataFrame,
    df_sim: pd.DataFrame,
    risultati_sim: Dict[str, RisultatoModello],
    risultato_base: RisultatoModello,
    codice_scelto: str,
    mostra_tutti_metodi: bool,
    scenario_modificato: bool,
) -> go.Figure:
    """
    Crea il grafico interattivo dell'andamento storico (36 mesi) e della previsione
    futura (12 mesi), permettendo di confrontare i diversi modelli e lo Scenario Base.
    """
    date_storiche = pd.to_datetime(df_sim["data"])
    date_future = genera_date_future(df_sim, orizzonte=12)
    modello_attivo = risultati_sim[codice_scelto]

    fig = go.Figure()

    # Evidenziamo la finestra di validazione (ultimi 12 mesi storici) e quella di previsione futura
    fig.add_vrect(
        x0=date_storiche.iloc[-12],
        x1=date_storiche.iloc[-1],
        fillcolor="rgba(27, 54, 93, 0.06)",
        line_width=0,
        annotation_text="Finestra di validazione (12 mesi)",
        annotation_position="top left",
        annotation_font_size=11,
    )
    fig.add_vrect(
        x0=date_future[0],
        x1=date_future[-1],
        fillcolor="rgba(217, 155, 38, 0.09)",
        line_width=0,
        annotation_text="Orizzonte di previsione (2026)",
        annotation_position="top left",
        annotation_font_size=11,
    )

    # Se lo scenario è stato modificato, mostriamo anche lo Scenario Base come riferimento tratteggiato
    if scenario_modificato:
        fig.add_trace(
            go.Scatter(
                x=pd.to_datetime(df_base["data"]),
                y=df_base["domanda"],
                mode="lines",
                name="Domanda storica (Scenario Base)",
                line=dict(color="rgba(120, 120, 120, 0.55)", width=1.8, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=date_future,
                y=risultato_base.previsione_futura,
                mode="lines",
                name=f"Previsione Base ({risultato_base.codice_metodo})",
                line=dict(color="rgba(120, 120, 120, 0.8)", width=2, dash="dash"),
            )
        )

    # Serie storica attiva (reale o trasformata dallo scenario)
    fig.add_trace(
        go.Scatter(
            x=date_storiche,
            y=df_sim["domanda"],
            mode="lines+markers",
            name="Domanda storica osservata" if not scenario_modificato else "Domanda storica (Simulata)",
            line=dict(color="#1B365D", width=2.6),
            marker=dict(size=5),
        )
    )

    # Eventuale sovrapposizione delle previsioni di tutti gli altri metodi
    if mostra_tutti_metodi:
        for cod, res in risultati_sim.items():
            if cod == codice_scelto:
                continue
            fig.add_trace(
                go.Scatter(
                    x=date_future,
                    y=res.previsione_futura,
                    mode="lines",
                    name=f"Previsione {cod}",
                    line=dict(color=COLORI_METODI.get(cod, "#999999"), width=1.6, dash="dot"),
                    opacity=0.75,
                )
            )

    # Stima storica del modello attivo (sul periodo di validazione)
    fig.add_trace(
        go.Scatter(
            x=date_storiche.iloc[-12:],
            y=modello_attivo.stima_storica[-12:],
            mode="lines",
            name=f"Validazione {modello_attivo.codice_metodo}",
            line=dict(color="#C8102E", width=2, dash="dash"),
        )
    )

    # Previsione futura del modello attivo (collegata all'ultimo punto storico per continuità visiva)
    x_prev = pd.DatetimeIndex([date_storiche.iloc[-1]]).append(date_future)
    y_prev = np.concatenate([[df_sim["domanda"].iloc[-1]], modello_attivo.previsione_futura])
    fig.add_trace(
        go.Scatter(
            x=x_prev,
            y=y_prev,
            mode="lines+markers",
            name=f"Previsione 2026 ({modello_attivo.codice_metodo})",
            line=dict(color="#C8102E", width=3),
            marker=dict(size=6, symbol="diamond"),
        )
    )

    fig.update_layout(
        title="Andamento storico e previsione della domanda (cartoni / mese)",
        xaxis_title="Mese",
        yaxis_title="Domanda (cartoni)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        height=410,
        margin=dict(l=40, r=20, t=50, b=85),
        template="plotly_white",
    )
    return fig


def costruisci_grafico_errori(tabella_base: pd.DataFrame, tabella_sim: pd.DataFrame, scenario_modificato: bool) -> go.Figure:
    """
    Grafico a barre affiancate per confrontare RMSE e MAPE (%) tra i 5 metodi previsionali.
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("RMSE (cartoni) — più basso è migliore", "MAPE (%) — più basso è migliore"),
    )

    ordine = tabella_sim["Codice"].tolist()
    tab_base_ord = tabella_base.set_index("Codice").loc[ordine].reset_index()

    if scenario_modificato:
        fig.add_trace(
            go.Bar(
                x=tab_base_ord["Codice"],
                y=tab_base_ord["RMSE"],
                name="Scenario Base",
                marker_color="rgba(160, 170, 185, 0.75)",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=tab_base_ord["Codice"],
                y=tab_base_ord["MAPE (%)"],
                name="Scenario Base",
                marker_color="rgba(160, 170, 185, 0.75)",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    colori_barre = ["#C8102E" if i == 0 else "#1B365D" for i in range(len(tabella_sim))]
    etichetta = "Scenario Simulato" if scenario_modificato else "Scenario Base"

    fig.add_trace(
        go.Bar(
            x=tabella_sim["Codice"],
            y=tabella_sim["RMSE"],
            name=etichetta,
            marker_color=colori_barre,
            text=tabella_sim["RMSE"].map(lambda v: f"{v:.1f}"),
            textposition="outside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=tabella_sim["Codice"],
            y=tabella_sim["MAPE (%)"],
            name=etichetta,
            marker_color=colori_barre,
            text=tabella_sim["MAPE (%)"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        barmode="group",
        height=390,
        template="plotly_white",
        margin=dict(l=30, r=20, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def costruisci_grafico_scorte_confronto(
    scorte_base: RiepilogoScorte,
    scorte_sim: RiepilogoScorte,
) -> go.Figure:
    """
    Grafico a barre impilate che confronta la composizione delle 4 tipologie di scorte
    tra lo Scenario Base e lo Scenario Simulato.
    """
    scenari = ["Scenario Base", "Scenario Simulato"]
    componenti = [
        ("Scorta Ciclica", [scorte_base.scorta_ciclica, scorte_sim.scorta_ciclica]),
        ("Scorta di Sicurezza", [scorte_base.scorta_sicurezza, scorte_sim.scorta_sicurezza]),
        ("Scorta Anticipata", [scorte_base.scorta_anticipata_media, scorte_sim.scorta_anticipata_media]),
        ("Scorta Pipeline", [scorte_base.scorta_pipeline, scorte_sim.scorta_pipeline]),
    ]

    fig = go.Figure()
    for nome, valori in componenti:
        fig.add_trace(
            go.Bar(
                name=nome,
                x=scenari,
                y=valori,
                marker_color=COLORI_SCORTE[nome],
                text=[f"{v:.0f}" if v >= 15 else "" for v in valori],
                textposition="inside",
            )
        )

    # Aggiungiamo annotazione del totale sopra ciascuna barra
    totali = [scorte_base.scorta_totale_media, scorte_sim.scorta_totale_media]
    for s, tot in zip(scenari, totali):
        fig.add_annotation(
            x=s,
            y=tot,
            text=f"<b>Totale: {tot:.0f} cartoni</b>",
            showarrow=False,
            yshift=12,
            font=dict(size=12, color="#1B365D"),
        )

    fig.update_layout(
        title=dict(text="Composizione Scorte: Base vs Simulato", font=dict(size=14)),
        barmode="stack",
        yaxis_title="Cartoni medi a scorta",
        height=405,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=40, r=15, t=48, b=85),
    )
    return fig


def costruisci_grafico_scorta_anticipata(
    date_future: pd.DatetimeIndex,
    previsione_12m: np.ndarray,
    scorte_sim: RiepilogoScorte,
) -> go.Figure:
    """
    Mostra l'andamento mensile della scorta anticipata rispetto alla domanda prevista
    nei 12 mesi futuri, rendendo visibile l'accumulo nei mesi di bassa domanda e
    lo smaltimento durante i picchi stagionali.
    """
    mesi_it = ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu", "Lug", "Ago", "Set", "Ott", "Nov", "Dic"]
    etichette_mesi = [mesi_it[d.month - 1] for d in date_future]
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=etichette_mesi,
            y=scorte_sim.profilo_scorta_anticipata,
            name="Scorta Anticipata",
            marker_color="rgba(217, 155, 38, 0.78)",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=etichette_mesi,
            y=previsione_12m,
            mode="lines+markers",
            name="Domanda prevista 2026",
            line=dict(color="#1B365D", width=2.5),
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title=dict(text="Dinamica mensile Scorta Anticipata (2026)", font=dict(size=14)),
        height=405,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
        margin=dict(l=40, r=40, t=48, b=85),
    )
    fig.update_yaxes(title_text="Scorta anticipata (cartoni)", secondary_y=False)
    fig.update_yaxes(title_text="Domanda prevista (cartoni/mese)", secondary_y=True)
    return fig


def genera_commento_gestionale(
    info_art: Dict,
    miglior_modello: RisultatoModello,
    scorte_base: RiepilogoScorte,
    scorte_sim: RiepilogoScorte,
    mult_var: float,
    delta_trend: float,
    mult_stag: float,
    lt_sim: int,
) -> str:
    """
    Produce un breve commento interpretativo in italiano naturale che spiega
    le implicazioni gestionali dello scenario configurato.
    """
    delta_tot = scorte_sim.scorta_totale_media - scorte_base.scorta_totale_media
    delta_pct = (delta_tot / max(scorte_base.scorta_totale_media, 1.0)) * 100.0
    delta_costo = scorte_sim.costo_mantenimento_annuo_eur - scorte_base.costo_mantenimento_annuo_eur

    frasi = [
        f"Per **{info_art['nome_breve']}** ({info_art['andamento_atteso'].lower()}), "
        f"il modello utilizzato è **{miglior_modello.nome_metodo}** "
        f"(RMSE = {miglior_modello.rmse:.1f} cartoni, MAPE = {miglior_modello.mape:.1f}%)."
    ]

    if abs(delta_tot) < 1.0:
        frasi.append(
            "Lo scenario attivo coincide con lo **Scenario Base**: la scorta media totale "
            f"è di **{scorte_sim.scorta_totale_media:.0f} cartoni** "
            f"(copertura media di **{scorte_sim.giorni_copertura:.1f} giorni**), con un Punto di Riordino "
            f"(ROP) pari a **{scorte_sim.punto_di_riordino_rop:.0f} cartoni**."
        )
    else:
        verso = "un aumento" if delta_tot > 0 else "una riduzione"
        frasi.append(
            f"Rispetto allo Scenario Base, le modifiche impostate determinano **{verso} della scorta media totale "
            f"di {abs(delta_tot):.0f} cartoni ({delta_pct:+.1f}%)**, con un impatto stimato sul costo annuo di "
            f"mantenimento pari a **{delta_costo:+,.0f} €**."
        )

    if mult_var > 1.15:
        frasi.append(
            "L'aumento della **variabilità della domanda** fa crescere l'incertezza delle previsioni "
            f"e richiede una **scorta di sicurezza** più elevata ({scorte_sim.scorta_sicurezza:.0f} cartoni "
            f"contro {scorte_base.scorta_sicurezza:.0f} nello Scenario Base) per evitare rotture di stock."
        )
    if mult_stag > 1.15 and scorte_sim.scorta_anticipata_media > scorte_base.scorta_anticipata_media + 5:
        frasi.append(
            "La maggiore **stagionalità** amplifica i picchi mensili e costringe ad accumulare più "
            f"**scorta anticipata** nei mesi di bassa domanda (picco fino a {scorte_sim.scorta_anticipata_picco:.0f} cartoni)."
        )
    if lt_sim != info_art["lead_time_giorni"]:
        direzione_lt = "L'allungamento" if lt_sim > info_art["lead_time_giorni"] else "La riduzione"
        frasi.append(
            f"{direzione_lt} del **lead time** (da {info_art['lead_time_giorni']} a {lt_sim} giorni) "
            f"agisce sia in modo proporzionale sulla **scorta pipeline** ({scorte_sim.scorta_pipeline:.0f} cartoni) "
            f"sia con radice quadrata sulla **scorta di sicurezza**, spostando il Punto di Riordino a "
            f"**{scorte_sim.punto_di_riordino_rop:.0f} cartoni**."
        )
    if abs(delta_trend) >= 10:
        frasi.append(
            f"La variazione del **trend** ({delta_trend:+.0f}% annuo) modifica il volume annuo previsto "
            f"({scorte_sim.domanda_annua_prevista:,.0f} cartoni) e di conseguenza il lotto economico EOQ "
            f"({scorte_sim.lotto_eoq:.0f} cartoni) e la scorta ciclica."
        )

    return " ".join(frasi)


# ---------------------------------------------------------------------------
# Stile CSS personalizzato per un aspetto aziendale ordinato e leggibile
# ---------------------------------------------------------------------------
def applica_stile_custom() -> None:
    """Inietta regole CSS essenziali per banner, card KPI e spaziatura."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2.8rem;
            padding-bottom: 1.5rem;
            max-width: 96% !important;
        }
        .lavazza-banner {
            background: linear-gradient(120deg, #1B365D 0%, #274C77 70%, #3A6EA5 100%);
            color: #FFFFFF;
            padding: 0.95rem 1.35rem;
            border-radius: 10px;
            margin-bottom: 0.85rem;
            border-left: 6px solid #D99B26;
            box-shadow: 0 3px 10px rgba(27, 54, 93, 0.14);
        }
        .lavazza-banner h1 {
            color: #FFFFFF !important;
            font-size: 1.38rem !important;
            margin: 0 0 0.2rem 0 !important;
            padding: 0 !important;
        }
        .lavazza-banner p {
            color: #E2E8F0 !important;
            font-size: 0.86rem !important;
            margin: 0 !important;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #DCE4EE;
            border-left: 4px solid #1B365D;
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.05);
        }
        div[data-testid="stMetric"] label {
            color: #475569 !important;
            font-weight: 600 !important;
            font-size: 0.78rem !important;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.42rem !important;
            font-weight: 700 !important;
            color: #0F172A !important;
        }
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            font-size: 0.90rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Funzione principale di avvio della dashboard Streamlit."""
    applica_stile_custom()
    df_tutti, anagrafica = carica_dati_progetto()

    # Intestazione aziendale in formato banner
    st.markdown(
        """
        <div class="lavazza-banner">
            <h1>Luigi Lavazza S.p.A. — Previsione della Domanda e Pianificazione delle Scorte</h1>
            <p>Project Work 24 • CdS Informatica per le Aziende Digitali (L-31) • Analisi comparativa dei metodi previsionali e simulazione What-If sulle scorte</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # Sidebar: selezione articolo, parametri modelli e controlli what-if
    # -----------------------------------------------------------------------
    st.sidebar.header("Configurazione Scenario")

    codici_articoli = list(anagrafica.keys())
    codice_art = st.sidebar.selectbox(
        "Seleziona l'articolo Lavazza",
        options=codici_articoli,
        format_func=lambda c: f"{c} — {anagrafica[c]['nome_breve']} ({anagrafica[c]['andamento_atteso']})",
    )
    info_art = anagrafica[codice_art]

    # st.session_state: dizionario persistente di Streamlit che conserva i valori degli slider
    # tra un aggiornamento e l'altro della pagina. Qui viene resettato al cambio articolo.
    if "ultimo_articolo" not in st.session_state or st.session_state["ultimo_articolo"] != codice_art:
        st.session_state["ultimo_articolo"] = codice_art
        st.session_state["mult_var"] = 1.0
        st.session_state["delta_trend"] = 0
        st.session_state["mult_stag"] = 1.0
        st.session_state["lead_time"] = int(info_art["lead_time_giorni"])
        st.session_state["livello_servizio"] = float(info_art["livello_servizio"])

    # st.rerun(): forza il ricaricamento immediato dell'interfaccia dopo il reset dei parametri
    if st.sidebar.button("Ripristina Scenario Base", width="stretch"):
        st.session_state["mult_var"] = 1.0
        st.session_state["delta_trend"] = 0
        st.session_state["mult_stag"] = 1.0
        st.session_state["lead_time"] = int(info_art["lead_time_giorni"])
        st.session_state["livello_servizio"] = float(info_art["livello_servizio"])
        st.rerun()

    st.sidebar.subheader("1. Caratteristiche della Domanda (What-If)")
    mult_var = st.sidebar.slider(
        "Variabilità casuale (moltiplicatore)",
        min_value=0.2,
        max_value=2.5,
        step=0.1,
        key="mult_var",
        help="Scala l'intensità della componente casuale della domanda (1.0 = dato storico).",
    )
    delta_trend = st.sidebar.slider(
        "Variazione trend annuo (%)",
        min_value=-50,
        max_value=100,
        step=5,
        key="delta_trend",
        help="Aggiunge o sottrae pendenza al trend della domanda rispetto allo scenario base.",
    )
    mult_stag = st.sidebar.slider(
        "Ampiezza stagionalità (moltiplicatore)",
        min_value=0.0,
        max_value=2.0,
        step=0.1,
        key="mult_stag",
        help="0.0 azzera le oscillazioni stagionali; 2.0 raddoppia l'ampiezza dei picchi.",
    )

    st.sidebar.subheader("2. Approvvigionamento e Servizio")
    lead_time_sim = st.sidebar.slider(
        "Lead time di approvvigionamento (giorni)",
        min_value=3,
        max_value=60,
        step=1,
        key="lead_time",
        help="Tempo intercorrente tra l'emissione dell'ordine e la consegna in deposito.",
    )
    livello_servizio_sim = st.sidebar.select_slider(
        "Livello di servizio target",
        options=[0.90, 0.92, 0.95, 0.97, 0.98, 0.99],
        key="livello_servizio",
        format_func=lambda x: f"{int(x * 100)}%",
    )

    st.sidebar.subheader("3. Parametri Metodi Previsionali")
    modalita_modello = st.sidebar.selectbox(
        "Selezione metodo previsionale",
        options=[
            "Automatico (migliore per RMSE)",
            "Automatico (migliore per MAPE)",
            "SMA — Media Mobile Semplice",
            "WMA — Media Mobile Ponderata",
            "SES — Attenuazione Esponenziale",
            "RL — Regressione Lineare (Trend)",
            "MMS — Metodo Moltiplicativo Stagionale",
        ],
    )
    finestra_sma = st.sidebar.slider("Finestra Media Mobile Semplice (k mesi)", 2, 6, 3)
    alpha_ses = st.sidebar.slider("Costante smorzamento SES (α)", 0.10, 0.90, 0.30, 0.05)

    # -----------------------------------------------------------------------
    # Elaborazione Scenario Base e Scenario Simulato
    # -----------------------------------------------------------------------
    df_art_base = df_tutti[df_tutti["codice_articolo"] == codice_art].copy()
    df_art_sim = applica_scenario_domanda(
        df_art_base,
        moltiplicatore_variabilita=mult_var,
        variazione_trend_pct=float(delta_trend),
        moltiplicatore_stagionalita=mult_stag,
    )

    scenario_domanda_modificato = not (
        np.isclose(mult_var, 1.0) and delta_trend == 0 and np.isclose(mult_stag, 1.0)
    )
    scenario_modificato = scenario_domanda_modificato or (
        lead_time_sim != int(info_art["lead_time_giorni"])
        or not np.isclose(livello_servizio_sim, float(info_art["livello_servizio"]))
    )

    criterio = "MAPE" if "MAPE" in modalita_modello else "RMSE"
    risultati_base, tab_err_base, miglior_base = esegui_confronto_modelli(
        df_art_base, finestra_sma=finestra_sma, alpha_ses=alpha_ses, criterio_selezione=criterio
    )
    risultati_sim, tab_err_sim, miglior_sim = esegui_confronto_modelli(
        df_art_sim, finestra_sma=finestra_sma, alpha_ses=alpha_ses, criterio_selezione=criterio
    )

    if modalita_modello.startswith("Automatico"):
        codice_modello_base = miglior_base
        codice_modello_sim = miglior_sim
    else:
        codice_forzato = modalita_modello.split(" ")[0]
        codice_modello_base = codice_forzato
        codice_modello_sim = codice_forzato

    mod_base = risultati_base[codice_modello_base]
    mod_sim = risultati_sim[codice_modello_sim]

    # Calcolo delle 4 tipologie di scorte per Scenario Base e Scenario Simulato
    scorte_base = calcola_scorte(
        previsione_12m=mod_base.previsione_futura,
        sigma_errore_mensile=mod_base.std_errore,
        lead_time_giorni=float(info_art["lead_time_giorni"]),
        costo_unitario_eur=float(info_art["costo_unitario_eur"]),
        costo_ordine_eur=float(info_art["costo_ordine_eur"]),
        tasso_mantenimento=float(info_art["tasso_mantenimento"]),
        livello_servizio=float(info_art["livello_servizio"]),
    )
    scorte_sim = calcola_scorte(
        previsione_12m=mod_sim.previsione_futura,
        sigma_errore_mensile=mod_sim.std_errore,
        lead_time_giorni=float(lead_time_sim),
        costo_unitario_eur=float(info_art["costo_unitario_eur"]),
        costo_ordine_eur=float(info_art["costo_ordine_eur"]),
        tasso_mantenimento=float(info_art["tasso_mantenimento"]),
        livello_servizio=float(livello_servizio_sim),
    )

    # -----------------------------------------------------------------------
    # Scheda riepilogativa dell'articolo selezionato e KPI principali
    # -----------------------------------------------------------------------
    with st.expander(f"Scheda articolo: {info_art['nome']} ({info_art['andamento_atteso']})", expanded=False):
        c1, c2, c3 = st.columns(3)
        c1.markdown(f"**Unità logistica:** {info_art['unita_logistica']}")
        c2.markdown(f"**Canale prevalente:** {info_art['canale_prevalente']}")
        c3.markdown(
            f"**Parametri base:** LT {info_art['lead_time_giorni']} gg | "
            f"Costo {info_art['costo_unitario_eur']:.0f} €/cartone | "
            f"Ordine {info_art['costo_ordine_eur']:.0f} € | h = {int(info_art['tasso_mantenimento']*100)}%"
        )
        st.write(info_art["descrizione_domanda"])

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Domanda annua 2026",
        f"{scorte_sim.domanda_annua_prevista:,.0f} cart.",
        delta=f"{scorte_sim.domanda_annua_prevista - scorte_base.domanda_annua_prevista:+,.0f}"
        if scenario_modificato
        else None,
    )
    k2.metric("Metodo attivo", mod_sim.codice_metodo, delta=f"Ottimale: {miglior_sim}")
    k3.metric(
        "RMSE (validazione)",
        f"{mod_sim.rmse:.1f} cart.",
        delta=f"{mod_sim.rmse - mod_base.rmse:+.1f}" if scenario_modificato else None,
        delta_color="inverse",
    )
    k4.metric(
        "MAPE (validazione)",
        f"{mod_sim.mape:.1f}%",
        delta=f"{mod_sim.mape - mod_base.mape:+.1f}%" if scenario_modificato else None,
        delta_color="inverse",
    )
    k5.metric(
        "Scorta media totale",
        f"{scorte_sim.scorta_totale_media:,.0f} cart.",
        delta=f"{scorte_sim.scorta_totale_media - scorte_base.scorta_totale_media:+,.0f}"
        if scenario_modificato
        else None,
        delta_color="inverse",
    )

    # -----------------------------------------------------------------------
    # Tab principali della mini-dashboard
    # -----------------------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Previsione della Domanda",
            "Accuratezza Metodi",
            "Composizione Scorte",
            "Panoramica 4 Articoli",
        ]
    )

    # --- TAB 1: Andamento storico e previsto ---
    with tab1:
        mostra_tutti = st.checkbox(
            "Mostra sul grafico anche le previsioni future degli altri 4 metodi", value=False
        )
        fig_domanda = costruisci_grafico_domanda(
            df_base=df_art_base,
            df_sim=df_art_sim,
            risultati_sim=risultati_sim,
            risultato_base=mod_base,
            codice_scelto=codice_modello_sim,
            mostra_tutti_metodi=mostra_tutti,
            scenario_modificato=scenario_domanda_modificato,
        )
        st.plotly_chart(fig_domanda, width="stretch")

        # Tabella delle 12 previsioni mensili 2026
        date_future = genera_date_future(df_art_sim, orizzonte=12)
        df_prev_tab = pd.DataFrame(
            {
                "Mese": [d.strftime("%Y-%m") for d in date_future],
                f"Previsione Base ({mod_base.codice_metodo})": np.round(mod_base.previsione_futura, 1),
                f"Previsione Attiva ({mod_sim.codice_metodo})": np.round(mod_sim.previsione_futura, 1),
                "Variazione (cartoni)": np.round(mod_sim.previsione_futura - mod_base.previsione_futura, 1),
            }
        )
        with st.expander("Visualizza ed esporta tabella mensile delle previsioni 2026"):
            st.dataframe(df_prev_tab, width="stretch", hide_index=True)
            # st.download_button: consente di scaricare la tabella previsioni in formato CSV
            st.download_button(
                label="Scarica previsioni 2026 (CSV)",
                data=df_prev_tab.to_csv(index=False).encode("utf-8"),
                file_name=f"previsioni_2026_{codice_art}.csv",
                mime="text/csv",
            )

    # --- TAB 2: Confronto accuratezza ---
    with tab2:
        st.subheader("Confronto degli indicatori di errore (finestra di validazione: ultimi 12 mesi)")
        st.dataframe(tab_err_sim, width="stretch", hide_index=True)

        fig_err = costruisci_grafico_errori(tab_err_base, tab_err_sim, scenario_domanda_modificato)
        st.plotly_chart(fig_err, width="stretch")

        # Grafico dei residui mensili del modello attivo
        mesi_test = pd.to_datetime(df_art_sim["data"]).iloc[-12:].dt.strftime("%b %Y")
        fig_res = go.Figure(
            go.Bar(
                x=mesi_test,
                y=mod_sim.residui_test,
                marker_color=["#2A9D8F" if r >= 0 else "#C8102E" for r in mod_sim.residui_test],
                text=[f"{r:+.0f}" for r in mod_sim.residui_test],
                textposition="outside",
            )
        )
        fig_res.add_hline(y=0, line_color="#333333", line_width=1)
        fig_res.update_layout(
            title=f"Residui mensili di validazione (Domanda reale − Prevista) — {mod_sim.nome_metodo}",
            yaxis_title="Errore (cartoni)",
            height=330,
            template="plotly_white",
            margin=dict(l=40, r=20, t=50, b=40),
        )
        st.plotly_chart(fig_res, width="stretch")

    # --- TAB 3: Composizione delle 4 tipologie di scorte ---
    with tab3:
        st.info(
            genera_commento_gestionale(
                info_art, mod_sim, scorte_base, scorte_sim,
                mult_var, float(delta_trend), mult_stag, lead_time_sim,
            )
        )

        s1, s2, s3, s4 = st.columns(4)
        s1.metric(
            "Scorta Ciclica (Q*/2)",
            f"{scorte_sim.scorta_ciclica:.0f} cart.",
            delta=f"{scorte_sim.scorta_ciclica - scorte_base.scorta_ciclica:+.0f}" if scenario_modificato else None,
            delta_color="inverse",
        )
        s2.metric(
            "Scorta di Sicurezza",
            f"{scorte_sim.scorta_sicurezza:.0f} cart.",
            delta=f"{scorte_sim.scorta_sicurezza - scorte_base.scorta_sicurezza:+.0f}" if scenario_modificato else None,
            delta_color="inverse",
        )
        s3.metric(
            "Scorta Anticipata (media)",
            f"{scorte_sim.scorta_anticipata_media:.0f} cart.",
            delta=f"{scorte_sim.scorta_anticipata_media - scorte_base.scorta_anticipata_media:+.0f}"
            if scenario_modificato
            else None,
            delta_color="inverse",
        )
        s4.metric(
            "Scorta Pipeline",
            f"{scorte_sim.scorta_pipeline:.0f} cart.",
            delta=f"{scorte_sim.scorta_pipeline - scorte_base.scorta_pipeline:+.0f}" if scenario_modificato else None,
            delta_color="inverse",
        )

        col_sx, col_dx = st.columns([1.15, 1.0])
        with col_sx:
            fig_scorte = costruisci_grafico_scorte_confronto(scorte_base, scorte_sim)
            st.plotly_chart(fig_scorte, width="stretch")
        with col_dx:
            fig_ant = costruisci_grafico_scorta_anticipata(
                genera_date_future(df_art_sim, 12), mod_sim.previsione_futura, scorte_sim
            )
            st.plotly_chart(fig_ant, width="stretch")

        # Tabella comparativa dettagliata degli indicatori logistici ed economici
        tabella_kpi = pd.DataFrame(
            [
                ("Lotto economico EOQ (cartoni)", round(scorte_base.lotto_eoq, 1), round(scorte_sim.lotto_eoq, 1)),
                ("Ordini annui stimati", round(scorte_base.ordini_annui, 1), round(scorte_sim.ordini_annui, 1)),
                ("Scorta Ciclica media (cartoni)", round(scorte_base.scorta_ciclica, 1), round(scorte_sim.scorta_ciclica, 1)),
                ("Scorta di Sicurezza (cartoni)", round(scorte_base.scorta_sicurezza, 1), round(scorte_sim.scorta_sicurezza, 1)),
                ("Scorta Anticipata media (cartoni)", round(scorte_base.scorta_anticipata_media, 1), round(scorte_sim.scorta_anticipata_media, 1)),
                ("Scorta Anticipata picco (cartoni)", round(scorte_base.scorta_anticipata_picco, 1), round(scorte_sim.scorta_anticipata_picco, 1)),
                ("Scorta Pipeline (cartoni)", round(scorte_base.scorta_pipeline, 1), round(scorte_sim.scorta_pipeline, 1)),
                ("Scorta Media Totale (cartoni)", round(scorte_base.scorta_totale_media, 1), round(scorte_sim.scorta_totale_media, 1)),
                ("Punto di Riordino ROP (cartoni)", round(scorte_base.punto_di_riordino_rop, 1), round(scorte_sim.punto_di_riordino_rop, 1)),
                ("Copertura media (giorni)", round(scorte_base.giorni_copertura, 1), round(scorte_sim.giorni_copertura, 1)),
                ("Costo mantenimento annuo (€)", round(scorte_base.costo_mantenimento_annuo_eur, 0), round(scorte_sim.costo_mantenimento_annuo_eur, 0)),
                ("Valore medio scorta totale (€)", round(scorte_base.valore_scorta_totale_eur, 0), round(scorte_sim.valore_scorta_totale_eur, 0)),
            ],
            columns=["Indicatore Gestionale", "Scenario Base", "Scenario Simulato"],
        )
        tabella_kpi["Delta"] = (tabella_kpi["Scenario Simulato"] - tabella_kpi["Scenario Base"]).round(1)
        st.dataframe(tabella_kpi, width="stretch", hide_index=True)
        # Esportazione CSV del confronto scenari sulle scorte
        st.download_button(
            label="Scarica riepilogo scorte (CSV)",
            data=tabella_kpi.to_csv(index=False).encode("utf-8"),
            file_name=f"riepilogo_scorte_{codice_art}.csv",
            mime="text/csv",
        )

    # --- TAB 4: Panoramica simultanea dei 4 articoli ---
    with tab4:
        st.subheader("Riepilogo comparativo di tutti i 4 articoli (Scenario Base)")
        righe_portafoglio = []
        for cod, info in anagrafica.items():
            df_c = df_tutti[df_tutti["codice_articolo"] == cod]
            ris_c, _, best_c = esegui_confronto_modelli(
                df_c, finestra_sma=finestra_sma, alpha_ses=alpha_ses, criterio_selezione=criterio
            )
            m_best = ris_c[best_c]
            sc_c = calcola_scorte(
                previsione_12m=m_best.previsione_futura,
                sigma_errore_mensile=m_best.std_errore,
                lead_time_giorni=float(info["lead_time_giorni"]),
                costo_unitario_eur=float(info["costo_unitario_eur"]),
                costo_ordine_eur=float(info["costo_ordine_eur"]),
                tasso_mantenimento=float(info["tasso_mantenimento"]),
                livello_servizio=float(info["livello_servizio"]),
            )
            righe_portafoglio.append(
                {
                    "Codice": cod,
                    "Articolo": info["nome_breve"],
                    "Andamento": info["andamento_atteso"],
                    "Metodo Ottimale": best_c,
                    "RMSE": round(m_best.rmse, 1),
                    "MAPE (%)": round(m_best.mape, 1),
                    "Domanda 2026": round(sc_c.domanda_annua_prevista, 0),
                    "Ciclica": round(sc_c.scorta_ciclica, 1),
                    "Sicurezza": round(sc_c.scorta_sicurezza, 1),
                    "Anticipata": round(sc_c.scorta_anticipata_media, 1),
                    "Pipeline": round(sc_c.scorta_pipeline, 1),
                    "Totale Scorta": round(sc_c.scorta_totale_media, 1),
                    "ROP": round(sc_c.punto_di_riordino_rop, 1),
                    "Costo Mant. (€)": round(sc_c.costo_mantenimento_annuo_eur, 0),
                }
            )

        df_port = pd.DataFrame(righe_portafoglio)
        st.dataframe(df_port, width="stretch", hide_index=True)

        fig_port = go.Figure()
        for col_nome, label in [
            ("Ciclica", "Scorta Ciclica"),
            ("Sicurezza", "Scorta di Sicurezza"),
            ("Anticipata", "Scorta Anticipata"),
            ("Pipeline", "Scorta Pipeline"),
        ]:
            fig_port.add_trace(
                go.Bar(
                    name=label,
                    x=df_port["Articolo"],
                    y=df_port[col_nome],
                    marker_color=COLORI_SCORTE[label],
                )
            )
        fig_port.update_layout(
            title="Confronto della composizione delle scorte sui 4 articoli Lavazza (Scenario Base)",
            barmode="stack",
            yaxis_title="Cartoni medi",
            height=420,
            template="plotly_white",
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_port, width="stretch")


if __name__ == "__main__":
    main()
