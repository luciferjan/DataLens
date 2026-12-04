# DataLens
### Interactive Data Analysis & Machine Learning Platform
https://datalens-by-alankar.streamlit.app
**Turn raw data into meaningful insights — without writing a single line of code.**

DataLens is an interactive, all-in-one data analysis and machine learning platform built with Python and Streamlit. It allows users to upload datasets, understand their structure, clean and visualize data, build machine learning models, compare performance and generate comprehensive PDF reports — all through a simple, intuitive interface.

No coding required. No external APIs. No database.

---

## Overview

DataLens brings the complete data analysis workflow into one platform, making data exploration and machine learning more accessible, organized and efficient.

From raw CSV and Excel files to trained models and downloadable reports, DataLens provides the tools needed to work with data in a single environment.

## Key Features

### 1. Dataset Explorer
- Upload CSV and Excel datasets.
- Preview rows, columns and data types.
- Explore dataset dimensions and statistical summaries.
- Identify missing values, duplicates and potential data quality issues.

### 2. Data Cleaning
- Handle missing values.
- Remove duplicate records.
- Apply cleaning operations with before-and-after previews.
- Undo individual operations.
- Reset the dataset to its original state.

All cleaning operations are applied only when confirmed. The original dataset is never mutated.

### 3. Exploratory Data Analysis (EDA)
- Generate interactive data visualizations.
- Explore distributions and relationships between variables.
- Analyze correlations.
- Identify patterns and trends through graphical representations.

### 4. Machine Learning Studio

Build and evaluate machine learning models across multiple learning categories.

| Category | Available Algorithms |
|---|---|
| Regression | Linear Regression, Polynomial Regression, Decision Tree |
| Classification | Logistic Regression, Decision Tree, K-Nearest Neighbors |
| Clustering | K-Means, Hierarchical Clustering, DBSCAN |
| Anomaly Detection | Isolation Forest |

**Reliable preprocessing:** Data preprocessing is implemented using Scikit-learn pipelines. Pipelines are fitted on the training split only to prevent data leakage.

### 5. Model Comparison
- Compare trained machine learning models.
- Evaluate model performance using relevant metrics.
- Analyze differences between model results.
- Understand which models perform better on the selected dataset.

### 6. Automated PDF Reports
Generate downloadable PDF reports containing:
- Dataset summaries and statistics.
- Data cleaning information.
- Exploratory analysis and visualizations.
- Model evaluation results.
- Tables, charts and page numbers.

Reports include only the sections and analyses actually performed.

### 7. Data & Model Exports
Export your work in multiple formats:
- Cleaned datasets in CSV and Excel.
- Machine learning models.
- Clustering results.
- Anomaly detection results.
- Comprehensive PDF reports.

---

## Application Workflow

The platform follows a structured seven-stage workflow:

**Overview → Dataset Explorer → Data Cleaning → Exploratory Analysis → ML Studio → Model Comparison → Reports**

Each stage builds on the previous one, allowing users to move from raw datasets to actionable insights and machine learning results.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and processing |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning and preprocessing |
| Plotly | Interactive visualizations |
| Matplotlib | Statistical charts and PDF visualizations |
| ReportLab | PDF report generation |
| Pytest | Automated testing |

---

## Project Structure

```text
DataLens/
│
├── .streamlit/          # Streamlit configuration
├── assets/              # Application assets
├── components/          # Reusable UI components
├── modules/             # Core processing and ML logic
├── pages/               # Application pages
├── styles/              # Custom CSS styling
├── tests/               # Automated test suite
│
├── app.py               # Main application entry point
├── requirements.txt     # Python dependencies
├── README.md            # Project documentation
├── LICENSE              # MIT License
└── .gitignore
```

### Core Modules

- `data_loader.py` — Dataset loading and validation.
- `data_profiler.py` — Dataset profiling and statistics.
- `data_cleaner.py` — Data cleaning operations.
- `visualization.py` — Data visualization.
- `correlation.py` — Correlation analysis.
- `ml_engine.py` — Machine learning model training.
- `model_evaluator.py` — Model evaluation and comparison.
- `report_generator.py` — PDF report generation.
- `session_manager.py` — Session and application state management.

---

## Installation & Setup

Follow these steps to run DataLens locally.

### Prerequisites
- Python 3.10 or newer.
- Git.
- VS Code or another Python-compatible editor (optional).

### 1. Clone the Repository

```bash
git clone https://github.com/luciferjan/DataLens.git
cd DataLens
```

### 2. Create a Virtual Environment

```bash
python3 -m venv .venv
```

Activate the environment:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch DataLens

```bash
streamlit run app.py
```

The application will be available at:

`http://localhost:8501`

---

## Running Tests

DataLens includes automated tests covering core application functionality.

Run the test suite using:

```bash
python -m pytest -q tests
```

Tests cover:
- Data loading.
- Data cleaning.
- Machine learning functionality.
- PDF report generation.
- Footer components.

---

## Privacy & Data Handling

DataLens is designed with a session-based data handling approach.

- Uploaded datasets remain in memory during the current session.
- No database is required.
- No external APIs are used.
- Dataset contents are not intentionally written to disk or logged.
- Clearing the dataset resets the application state.
- Only the elbow analysis result is cached in memory, keyed by data content.

Your data is processed within the application session rather than being stored in a persistent database.

---

## Performance Limits & Technical Notes

| Parameter | Limit |
|---|---|
| Maximum file size | 50 MB |
| Maximum rows | 500,000 |
| Maximum columns | 500 |
| Hierarchical clustering | 5,000 rows |
| Large dataset training confirmation | Above 100,000 rows |
| Polynomial regression | Maximum 3,000 generated terms |

**Additional considerations:**

- Hierarchical clustering is capped at 5,000 rows due to its O(n²) memory complexity.
- Polynomial regression configurations exceeding 3,000 terms are rejected.
- Large datasets require confirmation before model training.
- Models are evaluated using a single hold-out split, so scores can vary with the random seed.
- PDF charts use Matplotlib. Plotly image export is not required.
- PDF typography uses built-in Helvetica and Courier fonts.
- Montserrat, Inter and IBM Plex Mono are loaded through Google Fonts, with system fallbacks. Internet access is required for the exact web typography.
- Custom CSS targets Streamlit `data-testid` attributes, which may change between versions.

### Testing & Compatibility

The application has been verified using Streamlit's headless AppTest and unit tests. Real-browser styling should also be checked after deployment.

---

## Future Scope

Potential areas for further development include:

- Additional machine learning algorithms.
- More advanced statistical analysis.
- Expanded visualization capabilities.
- Enhanced model evaluation techniques.
- Additional dataset export and reporting options.

---

## License

This project is licensed under the **MIT License**.

See the [LICENSE](LICENSE) file for details.

---

## Author

**Alankar Janawalekar**

DataLens is developed as a project focused on making data analysis, visualization and machine learning accessible through a unified, user-friendly platform.

---

<p align="center">
  <b>DataLens — From Raw Data to Real Insights.</b>
  <br/>
  <sub>© ALANKAR JAWANALEKAR. All rights reserved.</sub>
</p>
