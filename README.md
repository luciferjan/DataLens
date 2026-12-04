# DataLens — Interactive Data Analysis & Machine Learning Platform

Upload a CSV/Excel file, profile it, clean it, explore it, train models and export a PDF report — no code required.
Built with Streamlit, Pandas, NumPy, Scikit-learn, Plotly, Matplotlib and ReportLab. No external APIs, no database.

## Run
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Tests: `python -m pytest -q tests`

## Workflow
Overview → Dataset Explorer → Data Cleaning → Exploratory Analysis → ML Studio → Model Comparison → Reports

- **Cleaning**: every operation shows a before/after preview and is applied only on click; undo and reset-to-original are available. The original frame is never mutated.
- **ML**: regression (Linear, Polynomial, Decision Tree), classification (Logistic, Decision Tree, KNN), clustering (K-Means, Hierarchical, DBSCAN), Isolation Forest anomaly detection. Preprocessing runs inside Scikit-learn pipelines fitted on the training split only (no leakage).
- **Reports**: PDF with tables, charts, page numbers and only the sections you actually performed; CSV/Excel/model/cluster/anomaly exports.

## Structure
`app.py` (shell, nav, footer) · `pages/` (7 pages) · `modules/` (loader, profiler, cleaner, visualization, correlation, ml_engine, model_evaluator, report_generator, session_manager) · `components/` (sidebar, metric cards, charts, upload, footer) · `styles/main.css` · `tests/`

## Privacy
Data lives in memory for the current session only; nothing is written to disk or logged. "Clear dataset" resets all state. Only the elbow analysis result is cached (in memory, keyed by data content).

## Limits & notes
- 50 MB / 500,000 rows / 500 columns. Hierarchical clustering is capped at 5,000 rows (O(n²) memory); datasets above 100,000 rows trigger a confirmation before training.
- Polynomial regression refuses configurations that would create more than 3,000 terms.
- PDF charts are rendered with Matplotlib (Plotly image export needs a Chromium install); PDF text uses the built-in Helvetica/Courier fonts. Web fonts (Montserrat, Inter, IBM Plex Mono) load from Google Fonts with system fallbacks, so the UI needs internet for exact typography.
- Models are evaluated on one hold-out split; scores vary with the seed.
- The UI has been verified with Streamlit's headless AppTest and unit tests, not in a real browser: please check styling in yours (custom CSS targets Streamlit's `data-testid` attributes, which can change between versions).

## Copyright
The footer on every page and every PDF page is generated at run time, so the year updates automatically:
`© <current year> ALANKAR JANAWALEKAR. All rights reserved.` — see `components/footer.py`.
MIT licensed (`LICENSE`).
