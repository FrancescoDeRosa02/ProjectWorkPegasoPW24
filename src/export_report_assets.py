"""
Modulo: export_report_assets.py
Scopo: Esegue in modalità automatica tutte le analisi sui 4 articoli di Luigi Lavazza S.p.A.,
       salva i risultati numerici in JSON (per garantirne la piena coerenza con l'elaborato)
       e genera grafici ad alta risoluzione (300 DPI) pronti per essere inseriti nel
       documento del Project Work.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

from matplotlib.ticker import FuncFormatter
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_generator import applica_scenario_domanda, carica_dataset
from src.forecasting import esegui_confronto_modelli, genera_date_future
from src.inventory import calcola_scorte


# Impostazioni grafiche pulite e leggibili per la stampa del PDF finale
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 300,
    }
)

MESI_IT = ["Gen", "Feb", "Mar", "Apr", "Mag", "Giu", "Lug", "Ago", "Set", "Ott", "Nov", "Dic"]


def _formatta_mese_anno_it(x, pos=None):
    """Formatta le date sull'asse X con abbreviazioni dei mesi in italiano."""
    dt = mdates.num2date(x)
    return f"{MESI_IT[dt.month - 1]}\n{dt.year}"
COLORI_SCORTE = {
    "Ciclica": "#1B365D",
    "Sicurezza": "#C8102E",
    "Anticipata": "#D99B26",
    "Pipeline": "#3A86A8",
}


def esegui_esportazione() -> Path:
    """
    Genera dataset, tabelle di riepilogo e grafici PNG nella cartella docs_assets/.
    """
    radice = Path(__file__).resolve().parent.parent
    cartella_dati = radice / "data"
    cartella_out = radice / "docs_assets"
    cartella_out.mkdir(parents=True, exist_ok=True)

    df_tutti, anagrafica = carica_dataset(cartella_dati)
    riepilogo_completo: Dict[str, Dict] = {}

    # ------------------------------------------------------------------
    # 0. Diagramma dell'architettura software del progetto
    # ------------------------------------------------------------------
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    blocchi = [
        (0.3, 1.35, 2.25, 1.85, "#EEF3F8", "#1B365D", "1. Livello Dati\n(data/ + data_generator.py)",
         "• lavazza_domanda.csv (36 mesi)\n• lavazza_parametri.json\n• Generazione riproducibile\n• Trasformazione what-if"),
        (3.15, 1.35, 2.45, 1.85, "#FDF3F4", "#C8102E", "2. Motore Previsionale\n(src/forecasting.py)",
         "• 5 metodi: SMA, WMA, SES,\n  RL, MMS\n• Validazione out-of-sample\n• MAE, MSE, RMSE, MAPE, Bias"),
        (6.2, 1.35, 2.35, 1.85, "#FEF9EC", "#B57B14", "3. Modello Scorte\n(src/inventory.py)",
         "• Scorta Ciclica (EOQ)\n• Scorta di Sicurezza (z·σ·√L)\n• Scorta Anticipata (picchi)\n• Scorta Pipeline + ROP"),
        (9.1, 1.35, 2.15, 1.85, "#ECF6FA", "#236480", "4. Mini-Dashboard\n(app.py — Streamlit)",
         "• Controlli what-if live\n• Grafici Plotly interattivi\n• Confronto Base vs Simulato\n• Panoramica 4 articoli"),
    ]

    for x0, y0, w, h, fc, ec, titolo, testo in blocchi:
        box = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                             facecolor=fc, edgecolor=ec, linewidth=1.8)
        ax.add_patch(box)
        ax.text(x0 + w / 2, y0 + h - 0.34, titolo, ha="center", va="top",
                fontsize=9.2, fontweight="bold", color=ec)
        ax.text(x0 + 0.12, y0 + h - 0.88, testo, ha="left", va="top",
                fontsize=8.1, color="#222222", linespacing=1.35)

    # Frecce di flusso tra i moduli
    frecce = [(2.62, 2.27, 3.08, 2.27), (5.67, 2.27, 6.13, 2.27), (8.62, 2.27, 9.03, 2.27)]
    for x1, y1, x2, y2 in frecce:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->,head_width=0.28,head_length=0.28", color="#333333", lw=1.8))

    # Percorso rettangolare inferiore pulito: feedback interattivo dell'utente
    ax.plot([10.18, 10.18, 1.42], [1.26, 0.78, 0.78], color="#1B365D", lw=1.5, ls="--")
    ax.annotate("", xy=(1.42, 1.26), xytext=(1.42, 0.78),
                arrowprops=dict(arrowstyle="->,head_width=0.26,head_length=0.26", color="#1B365D", lw=1.5, ls="--"))
    ax.text(5.75, 0.42, "Ciclo interattivo What-If: modifica di variabilità, trend, stagionalità, lead time e livello di servizio",
            ha="center", va="center", fontsize=8.8, style="italic", color="#1B365D")
    ax.text(5.75, 3.95, "Architettura modulare dell'applicativo Python — Luigi Lavazza S.p.A. (PW 24)",
            ha="center", va="center", fontsize=12, fontweight="bold", color="#1B365D")

    fig.tight_layout()
    fig.savefig(cartella_out / "fig0_architettura_sistema.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 1. Grafico panoramico delle 4 serie storiche + previsione ottimale
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.8), sharex=False)
    axes_flat = axes.flatten()

    for idx, (cod, info) in enumerate(anagrafica.items()):
        df_art = df_tutti[df_tutti["codice_articolo"] == cod].sort_values("periodo")
        risultati, tab_err, miglior_cod = esegui_confronto_modelli(df_art)
        mod_best = risultati[miglior_cod]
        scorte_base = calcola_scorte(
            previsione_12m=mod_best.previsione_futura,
            sigma_errore_mensile=mod_best.std_errore,
            lead_time_giorni=float(info["lead_time_giorni"]),
            costo_unitario_eur=float(info["costo_unitario_eur"]),
            costo_ordine_eur=float(info["costo_ordine_eur"]),
            tasso_mantenimento=float(info["tasso_mantenimento"]),
            livello_servizio=float(info["livello_servizio"]),
        )

        # Calcolo anche di uno scenario di stress rappresentativo per ciascun articolo
        if cod == "ART01":
            cfg_stress = {"descrizione": "Lead time raddoppiato (20 gg) e variabilità +50%", "var": 1.5, "trend": 0.0, "stag": 1.0, "lt": 20}
        elif cod == "ART02":
            cfg_stress = {"descrizione": "Accelerazione trend (+25%) e lead time 25 gg", "var": 1.0, "trend": 25.0, "stag": 1.0, "lt": 25}
        elif cod == "ART03":
            cfg_stress = {"descrizione": "Picco stagionale amplificato (1,4x) e lead time 21 gg", "var": 1.0, "trend": 0.0, "stag": 1.4, "lt": 21}
        else:
            cfg_stress = {"descrizione": "Riduzione variabilità (0,6x) e lead time ridotto a 12 gg", "var": 0.6, "trend": 0.0, "stag": 1.0, "lt": 12}

        df_stress = applica_scenario_domanda(
            df_art,
            moltiplicatore_variabilita=cfg_stress["var"],
            variazione_trend_pct=cfg_stress["trend"],
            moltiplicatore_stagionalita=cfg_stress["stag"],
        )
        ris_st, tab_st, best_st = esegui_confronto_modelli(df_stress)
        mod_st = ris_st[best_st]
        scorte_stress = calcola_scorte(
            previsione_12m=mod_st.previsione_futura,
            sigma_errore_mensile=mod_st.std_errore,
            lead_time_giorni=float(cfg_stress["lt"]),
            costo_unitario_eur=float(info["costo_unitario_eur"]),
            costo_ordine_eur=float(info["costo_ordine_eur"]),
            tasso_mantenimento=float(info["tasso_mantenimento"]),
            livello_servizio=float(info["livello_servizio"]),
        )

        # Salvataggio dati numerici completi nel riepilogo JSON
        y_vals = df_art["domanda"].to_numpy()
        riepilogo_completo[cod] = {
            "info": info,
            "statistiche_storiche": {
                "media": round(float(np.mean(y_vals)), 1),
                "dev_std": round(float(np.std(y_vals, ddof=1)), 1),
                "cv_pct": round(float(np.std(y_vals, ddof=1) / np.mean(y_vals) * 100), 1),
                "min": int(np.min(y_vals)),
                "max": int(np.max(y_vals)),
            },
            "miglior_metodo": miglior_cod,
            "miglior_metodo_nome": mod_best.nome_metodo,
            "parametri_migliore": mod_best.dettagli_parametri,
            "tabella_errori": tab_err.to_dict(orient="records"),
            "scorte_base": {
                "domanda_annua": round(scorte_base.domanda_annua_prevista, 1),
                "eoq": round(scorte_base.lotto_eoq, 1),
                "ordini_annui": round(scorte_base.ordini_annui, 1),
                "ciclica": round(scorte_base.scorta_ciclica, 1),
                "sicurezza": round(scorte_base.scorta_sicurezza, 1),
                "anticipata_media": round(scorte_base.scorta_anticipata_media, 1),
                "anticipata_picco": round(scorte_base.scorta_anticipata_picco, 1),
                "pipeline": round(scorte_base.scorta_pipeline, 1),
                "totale": round(scorte_base.scorta_totale_media, 1),
                "rop": round(scorte_base.punto_di_riordino_rop, 1),
                "giorni_copertura": round(scorte_base.giorni_copertura, 1),
                "costo_mantenimento_eur": round(scorte_base.costo_mantenimento_annuo_eur, 0),
                "valore_scorta_eur": round(scorte_base.valore_scorta_totale_eur, 0),
            },
            "scenario_whatif": {
                "config": cfg_stress,
                "miglior_metodo": best_st,
                "rmse": round(mod_st.rmse, 1),
                "mape": round(mod_st.mape, 1),
                "domanda_annua": round(scorte_stress.domanda_annua_prevista, 1),
                "ciclica": round(scorte_stress.scorta_ciclica, 1),
                "sicurezza": round(scorte_stress.scorta_sicurezza, 1),
                "anticipata_media": round(scorte_stress.scorta_anticipata_media, 1),
                "anticipata_picco": round(scorte_stress.scorta_anticipata_picco, 1),
                "pipeline": round(scorte_stress.scorta_pipeline, 1),
                "totale": round(scorte_stress.scorta_totale_media, 1),
                "rop": round(scorte_stress.punto_di_riordino_rop, 1),
                "giorni_copertura": round(scorte_stress.giorni_copertura, 1),
                "costo_mantenimento_eur": round(scorte_stress.costo_mantenimento_annuo_eur, 0),
            },
        }

        # Disegno del pannello del grafico 1 (domanda storica + validazione + previsione 2026)
        ax = axes_flat[idx]
        date_st = pd.to_datetime(df_art["data"])
        date_fut = genera_date_future(df_art, 12)
        ax.axvspan(date_st.iloc[-12], date_st.iloc[-1], color="#1B365D", alpha=0.06)
        ax.axvspan(date_fut[0], date_fut[-1], color="#D99B26", alpha=0.10)
        ax.plot(date_st, df_art["domanda"], color="#1B365D", linewidth=1.8, marker="o", markersize=3, label="Domanda storica")
        ax.plot(date_st.iloc[-12:], mod_best.stima_storica[-12:], color="#C8102E", linestyle="--", linewidth=1.5, label=f"Validazione ({miglior_cod})")
        x_conn = pd.DatetimeIndex([date_st.iloc[-1]]).append(date_fut)
        y_conn = np.concatenate([[df_art["domanda"].iloc[-1]], mod_best.previsione_futura])
        ax.plot(x_conn, y_conn, color="#C8102E", linewidth=2.2, marker="D", markersize=3.5, label=f"Previsione 2026 ({miglior_cod})")
        ax.set_title(f"{cod} — {info['nome_breve']} ({info['andamento_atteso']})")
        ax.set_ylabel("Cartoni / mese")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.xaxis.set_major_formatter(FuncFormatter(_formatta_mese_anno_it))
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Serie storiche (2023–2025) e previsioni ottimali (2026) — Luigi Lavazza S.p.A.", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(cartella_out / "fig1_serie_e_previsioni.png", dpi=300)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 2. Grafico comparativo dell'accuratezza (MAPE %) tra i 5 metodi
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5.2))
    metodi_cod = ["SMA", "WMA", "SES", "RL", "MMS"]
    nomi_art = [anagrafica[c]["nome_breve"] for c in anagrafica]
    x = np.arange(len(nomi_art))
    larghezza = 0.15
    palette_m = ["#6C757D", "#2A9D8F", "#E76F51", "#1B365D", "#C8102E"]

    for i, m_cod in enumerate(metodi_cod):
        valori_mape = []
        for cod in anagrafica:
            rec = next(r for r in riepilogo_completo[cod]["tabella_errori"] if r["Codice"] == m_cod)
            valori_mape.append(rec["MAPE (%)"])
        barre = ax.bar(x + (i - 2) * larghezza, valori_mape, width=larghezza, label=m_cod, color=palette_m[i])
        for b in barre:
            h = b.get_height()
            ax.annotate(f"{h:.1f}%", xy=(b.get_x() + b.get_width() / 2, h), xytext=(0, 3),
                        textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(nomi_art, fontweight="bold")
    ax.set_ylabel("MAPE (%) — Valore inferiore = maggiore accuratezza")
    ax.set_title("Confronto dell'accuratezza (MAPE %) dei 5 metodi previsionali sui 4 articoli Lavazza")
    ax.legend(title="Metodo", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(cartella_out / "fig2_confronto_accuratezza.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 3. Grafico della composizione delle 4 tipologie di scorte (Scenario Base)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    cic = [riepilogo_completo[c]["scorte_base"]["ciclica"] for c in anagrafica]
    sic = [riepilogo_completo[c]["scorte_base"]["sicurezza"] for c in anagrafica]
    ant = [riepilogo_completo[c]["scorte_base"]["anticipata_media"] for c in anagrafica]
    pip = [riepilogo_completo[c]["scorte_base"]["pipeline"] for c in anagrafica]

    b1 = np.array(cic)
    b2 = b1 + np.array(sic)
    b3 = b2 + np.array(ant)

    ax.bar(nomi_art, cic, label="Scorta Ciclica", color=COLORI_SCORTE["Ciclica"], width=0.52)
    ax.bar(nomi_art, sic, bottom=b1, label="Scorta di Sicurezza", color=COLORI_SCORTE["Sicurezza"], width=0.52)
    ax.bar(nomi_art, ant, bottom=b2, label="Scorta Anticipata (media)", color=COLORI_SCORTE["Anticipata"], width=0.52)
    ax.bar(nomi_art, pip, bottom=b3, label="Scorta Pipeline (in transito)", color=COLORI_SCORTE["Pipeline"], width=0.52)

    totali = b3 + np.array(pip)
    for i, tot in enumerate(totali):
        ax.text(i, tot + 25, f"Totale: {tot:.0f} cart.", ha="center", va="bottom", fontweight="bold", fontsize=9.5, color="#1B365D")

    ax.set_ylabel("Cartoni medi a scorta")
    ax.set_title("Composizione delle 4 tipologie di scorte per articolo — Scenario Base (2026)")
    ax.set_ylim(0, max(totali) * 1.16)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(cartella_out / "fig3_composizione_scorte_base.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 4. Grafico Confronto Scenari What-If (Base vs Simulato sui 4 articoli)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.8), sharey=False)
    for idx, (cod, info) in enumerate(anagrafica.items()):
        ax = axes[idx]
        sb = riepilogo_completo[cod]["scorte_base"]
        ss = riepilogo_completo[cod]["scenario_whatif"]
        etichette = ["Base", "What-If"]
        c_v = [sb["ciclica"], ss["ciclica"]]
        s_v = [sb["sicurezza"], ss["sicurezza"]]
        a_v = [sb["anticipata_media"], ss["anticipata_media"]]
        p_v = [sb["pipeline"], ss["pipeline"]]

        ax.bar(etichette, c_v, color=COLORI_SCORTE["Ciclica"], width=0.5, label="Ciclica" if idx == 0 else "")
        ax.bar(etichette, s_v, bottom=c_v, color=COLORI_SCORTE["Sicurezza"], width=0.5, label="Sicurezza" if idx == 0 else "")
        ax.bar(etichette, a_v, bottom=np.add(c_v, s_v), color=COLORI_SCORTE["Anticipata"], width=0.5, label="Anticipata" if idx == 0 else "")
        ax.bar(etichette, p_v, bottom=np.add(np.add(c_v, s_v), a_v), color=COLORI_SCORTE["Pipeline"], width=0.5, label="Pipeline" if idx == 0 else "")

        toti = [sb["totale"], ss["totale"]]
        for j, t_val in enumerate(toti):
            ax.text(j, t_val + max(toti) * 0.025, f"{t_val:.0f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
        ax.set_ylim(0, max(toti) * 1.18)
        ax.set_title(f"{cod}: {info['nome_breve']}", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Scorta media totale (cartoni)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Impatto degli scenari what-if sulla composizione delle scorte", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    fig.savefig(cartella_out / "fig4_confronto_scenari_whatif.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # 5. Grafico dinamica mensile Scorta Anticipata per ART03 (Cold Brew)
    # ------------------------------------------------------------------
    df_art3 = df_tutti[df_tutti["codice_articolo"] == "ART03"].sort_values("periodo")
    ris3, _, best3 = esegui_confronto_modelli(df_art3)
    mod3 = ris3[best3]
    sc3 = calcola_scorte(
        previsione_12m=mod3.previsione_futura,
        sigma_errore_mensile=mod3.std_errore,
        lead_time_giorni=float(anagrafica["ART03"]["lead_time_giorni"]),
        costo_unitario_eur=float(anagrafica["ART03"]["costo_unitario_eur"]),
        costo_ordine_eur=float(anagrafica["ART03"]["costo_ordine_eur"]),
        tasso_mantenimento=float(anagrafica["ART03"]["tasso_mantenimento"]),
        livello_servizio=float(anagrafica["ART03"]["livello_servizio"]),
    )
    mesi_2026 = [MESI_IT[d.month - 1] for d in genera_date_future(df_art3, 12)]
    fig, ax1 = plt.subplots(figsize=(10.2, 4.8))
    ax1.bar(mesi_2026, sc3.profilo_scorta_anticipata, color="#D99B26", alpha=0.75, label="Scorta Anticipata accumulata (cartoni)")
    ax1.set_ylabel("Scorta Anticipata (cartoni)", color="#8C6209", fontweight="bold")
    ax1.set_ylim(0, float(np.max(sc3.profilo_scorta_anticipata)) * 1.25)
    ax2 = ax1.twinx()
    ax2.plot(mesi_2026, mod3.previsione_futura, color="#1B365D", linewidth=2.4, marker="o", label="Domanda prevista 2026 (MMS)")
    ax2.set_ylabel("Domanda prevista (cartoni / mese)", color="#1B365D", fontweight="bold")
    ax2.set_ylim(0, float(np.max(mod3.previsione_futura)) * 1.18)
    ax1.set_title("ART03 (Cold Brew RTD): accumulo primaverile e smaltimento estivo della Scorta Anticipata")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor="white", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(cartella_out / "fig5_scorta_anticipata_coldbrew.png", dpi=300)
    plt.close(fig)

    # Salvataggio del riepilogo numerico completo in JSON
    percorso_riepilogo = cartella_out / "riepilogo_risultati.json"
    with open(percorso_riepilogo, "w", encoding="utf-8") as f:
        json.dump(riepilogo_completo, f, indent=2, ensure_ascii=False)

    print(f"Esportazione completata in: {cartella_out}")
    return percorso_riepilogo


if __name__ == "__main__":
    esegui_esportazione()
