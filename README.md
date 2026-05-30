# Experimental Python Trading Systems

A collection of experimental Python projects for quantitative finance: market simulation, order-flow analytics, volatility research, financial NLP, and cross-asset intelligence.

Built for research, education, and prototyping—not production trading or investment advice.

---

## Dashboard preview

The **Neural Order Flow Prediction Engine** ships with a cinematic Streamlit dashboard — live-style order book heatmap, OFI timeline, ML direction signal, and confidence gauge.

![Neural Order Flow Prediction Engine dashboard](./docs/dashboard-preview.png)

Run it locally:

```bash
cd Neural-Order-Flow-Prediction-Engine
pip install -r requirements.txt
streamlit run app/app.py
```

Then open **http://localhost:8501** in your browser.

---

## Author

**Prince Maurya** ([@alwaysprince05](https://github.com/alwaysprince05))

---

## Projects

| # | Project | Focus |
|---|---------|--------|
| 1 | [Neural Order Flow Prediction Engine](./Neural-Order-Flow-Prediction-Engine/) | Order flow imbalance, bid/ask dynamics, short-horizon ML signals |
| 2 | [Synthetic Market Generator](./Synthetic-Market-Generator/) | Synthetic OHLCV, regimes, flash crashes, volatility switching |
| 3 | [Volatility Shock Detection System](./Volatility-Shock-Detection-System/) | Rolling vol, z-score shocks, ATR, stress regimes |
| 4 | [Cross-Asset Correlation Engine](./Cross-Asset-Correlation-Engine/) | Rolling correlations, heatmaps, clustering, network graphs |
| 5 | [AI Market Narrative Tracker](./AI-Market-Narrative-Tracker/) | News/sentiment NLP, topics, narrative momentum |

Each subdirectory has its own `README.md` and `requirements.txt`.

---

## Quick start

Use Python 3.10+ and a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

Install dependencies for the project you want to run:

```bash
cd Neural-Order-Flow-Prediction-Engine
pip install -r requirements.txt
python main.py
```

Repeat with the other project folder names as needed.

---

## Repository layout

```
Experimental-Python-Trading-Systems/
├── AI-Market-Narrative-Tracker/
├── Cross-Asset-Correlation-Engine/
├── Neural-Order-Flow-Prediction-Engine/
├── Synthetic-Market-Generator/
├── Volatility-Shock-Detection-System/
├── docs/
│   └── dashboard-preview.png
├── LICENSE
└── README.md
```

---

## Tech stack

- **Core:** Python, NumPy, Pandas
- **Viz:** Plotly, Streamlit
- **ML / stats:** Scikit-learn, SciPy, Transformers, NLTK
- **Markets:** yfinance (where live data is used)
- **Graphs:** NetworkX (correlation engine)

---

## License

This project is licensed under the [MIT License](./LICENSE).

---

## Disclaimer

These tools are for **research and educational use only**. They do not constitute financial advice. Past simulated or historical behavior does not guarantee future results. Use at your own risk.
