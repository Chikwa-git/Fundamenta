# Fundamenta

**End-to-end Machine Learning pipeline that scores the financial health of Brazilian listed companies (B3) from quarterly statements.**

> Independent project built after Harvard's CS50AI, applying its Machine Learning weeks to real data from the Brazilian stock market.

---

## The Problem

Beginner investors have access to more information than ever, but too much information without context is just noise. Balance sheets, income statements and dozens of indicators are intimidating for anyone starting out.

Fundamenta turns a company's latest quarterly statements into one simple health label (Healthy, Watch or Risk) and shows which indicators weighed most in that result.

---

## How It Works

```
B3 tickers → quarterly statements (yfinance) → feature engineering → rule-based label → Random Forest → Flask dashboard
```

1. `buscar_empresas_b3.py` builds the list of active B3 tickers
2. `coletar_historico.py` collects quarterly balance sheets and income statements via **yfinance**
3. `preparar_dados.py` cleans the data, engineers features (margins, leverage, quarter-over-quarter variations, profit consistency) and creates the label
4. `treinar_modelo.py` trains a **Random Forest** (scikit-learn) and saves it to `modelo/`
5. `app.py` serves a dashboard: the user types a ticker (e.g. `PETR4`, `WEGE3`) and sees the label, the probability of each class and the indicators that most influenced the result

The dataset covers 153 non-financial companies and about 760 quarters.

---

## How the Label Is Defined

There is no public "ground truth" for a company's financial health, so the label is created by an **expert-style scoring rule** in `preparar_dados.py` (`classificar_saude`). It adds points or penalties for:

| Signal | Points | Penalties |
|--------|--------|-----------|
| Current net income | profit | loss |
| Profitable quarters in the last 3 | 3 of 3, or 2 of 3 | 0 of 3 |
| Leverage | below 1.5 | above 8 |
| Net margin | above 10% | below -5% |
| Cash variation | above +10% | below -40% |

The final score is mapped to **Healthy**, **Watch** or **Risk**.

---

## What This Model Can and Cannot Claim

The same indicators used to build the label are also model inputs. This means the Random Forest **learns to reproduce the scoring rule**, so its accuracy measures how well it copies the rule, not how well it predicts what happens to a company. For that reason, this README does not report accuracy as a result.

What the project does demonstrate:

- Collecting and cleaning real, messy financial data from a public source
- Feature engineering on financial statements (margins, leverage, variations, consistency windows)
- A complete pipeline from raw data to a trained model served in a web app
- Explaining a prediction through feature importances

**Next step:** replace the rule-based label with a forward-looking target (for example, "did the company report a loss in the next quarter?" or future stock return), using only current-quarter data as input and validating with a split by company (`GroupKFold`), so no company appears in both training and test sets.

---

## Stack

| Layer | Technology |
|-------|-----------|
| Web interface | Flask |
| ML model | scikit-learn (Random Forest) |
| Financial data | yfinance |
| Data processing | pandas, NumPy |
| Frontend | HTML / CSS / Vanilla JS |

---

## Project Structure

```
Fundamenta/
├── app.py                    # Flask server + prediction logic
├── buscar_empresas_b3.py     # Step 0: fetch active B3 tickers
├── coletar_historico.py      # Step 1: historical data collection
├── preparar_dados.py         # Step 2: cleaning, features, label
├── treinar_modelo.py         # Step 3: training and evaluation
├── dados/
│   ├── dataset_preparado.csv
│   ├── empresas_b3.csv
│   └── empresas_b3.json
├── modelo/
│   ├── modelo_saude.pkl
│   ├── features.pkl
│   └── medianas.pkl
└── templates/
    └── index.html
```

---

## Running Locally

**Requirements:** Python 3.10+, pip

```bash
git clone https://github.com/Chikwa-git/Fundamenta.git
cd Fundamenta

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt

python3 app.py
```

Open `http://localhost:5000` in your browser.

> The trained model is already saved under `modelo/`, so you do not need to run the collection or training scripts to use the app.

---

## Retraining the Model

```bash
python3 buscar_empresas_b3.py   # 0. update company list
python3 coletar_historico.py    # 1. collect historical data
python3 preparar_dados.py       # 2. prepare dataset and label
python3 treinar_modelo.py       # 3. retrain
```

---

## Known Limitations

- **Not investment advice.** The label is a scoring rule over historical fundamentals; it does not predict price movements.
- **Rule-based label.** See "What This Model Can and Cannot Claim" above.
- **Financial sector** companies (banks, insurers) are not supported. Banking accounting has a different structure and needs a separate model.
- **Short history.** yfinance returns about 7 quarters per company. For a longer history, Brazil's CVM publishes standardized financial statements since 2010 at dados.cvm.gov.br.
- **External factors** (macroeconomics, politics, sector events) are not captured.

---

## Related Projects

- [Radar Político](https://github.com/Chikwa-git/political-tracker): Brazilian federal deputies voting analysis with Django + Groq
- [DataComex](https://github.com/Chikwa-git/DataComex): Brazilian foreign trade analysis with Flask + ComexStat API

---

## Author

**Lincoln Okoti Neves**, junior backend developer (Python) focused on automation and AI. Studying Analysis and Systems Development at UniAmérica/Descomplica, São Paulo, Brazil.

[GitHub](https://github.com/Chikwa-git) · [LinkedIn](https://www.linkedin.com/in/lincoln-okoti)
