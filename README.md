# Mini-Dashboard Python per la Previsione della Domanda e la Pianificazione delle Scorte (Luigi Lavazza S.p.A.)

Progetto realizzato da **Francesco Antonio De Rosa** (Matricola: `0312400531`) per il **Project Work 24** (*Tema n. 1: La digitalizzazione dell'impresa*) del Corso di Studio in **Informatica per le Aziende Digitali (L-31)**, Università Telematica Pegaso.

## Obiettivo del progetto
L'applicativo simula il supporto decisionale di un centro distributivo regionale di **Luigi Lavazza S.p.A.** su quattro articoli con profili di domanda distinti:
1. **`ART01` - Lavazza Qualità Rossa (Macinato 2x250 g)**: domanda stazionaria.
2. **`ART02` - Lavazza Eco Caps A Modo Mio (Capsule 36 pz)**: domanda con trend crescente.
3. **`ART03` - Lavazza Cold Brew Ready-to-Drink**: domanda fortemente stagionale con lieve trend.
4. **`ART04` - Lavazza ¡Tierra! Bio-Organic Selezione Bar (Grani 1 kg)**: domanda irregolare ad alta variabilità casuale.

Il sistema applica e confronta **cinque metodi previsionali** (Media Mobile Semplice, Media Mobile Ponderata, Attenuazione Esponenziale Semplice, Regressione Lineare per il Trend e Metodo Moltiplicativo Stagionale), valuta l'accuratezza tramite **MAE, MSE, RMSE, MAPE e Bias** su una finestra comune di validazione di 12 mesi e stima le **quattro tipologie di scorte**:
- **Scorta Ciclica** (tramite Lotto Economico di Riordino EOQ);
- **Scorta di Sicurezza** (basata sulla deviazione standard dei residui, sul livello di servizio e sul lead time);
- **Scorta Anticipata** (accumulo nei mesi di bassa domanda per assorbire i picchi stagionali);
- **Scorta Pipeline** (merce in transito durante il lead time).

## Struttura della repository
```text
pw24-lavazza-dashboard/
├── app.py                        # Mini-dashboard interattiva (Streamlit + Plotly)
├── requirements.txt              # Dipendenze Python
├── README.md                     # Documentazione di progetto
├── data/
│   ├── lavazza_domanda.csv       # Serie storiche mensili (36 mesi: Gen 2023 – Dic 2025)
│   └── lavazza_parametri.json    # Parametri logistici ed economici di base
├── src/
│   ├── __init__.py
│   ├── data_generator.py         # Generazione riproducibile dei dati e trasformazioni what-if
│   ├── forecasting.py            # 5 metodi previsionali, indicatori di errore e selezione ottimale
│   ├── inventory.py              # Stima delle 4 tipologie di scorte, ROP e costi
│   └── export_report_assets.py   # Generazione grafici PNG (300 DPI) e tabelle riepilogative
└── docs_assets/                  # Grafici e risultati esportati per l'elaborato finale
```

## Requisiti e avvio rapido
Assicurati di avere **Python 3.10+** installato. Dalla cartella radice del progetto esegui:

```bash
# 1. (Consigliato) Crea e attiva un ambiente virtuale
python -m venv .venv
# Su Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Su macOS / Linux:
# source .venv/bin/activate

# 2. Installa le dipendenze
python -m pip install -r requirements.txt

# 3. (Opzionale) Rigenera il dataset e i grafici di analisi
python -m src.data_generator
python -m src.export_report_assets

# 4. Avvia la mini-dashboard interattiva
streamlit run app.py
```

La dashboard si aprirà automaticamente nel browser all'indirizzo `http://localhost:8501`.
