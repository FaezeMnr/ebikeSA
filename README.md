# Bicycle and E-Bike Injury Severity Modeling

This project investigates factors associated with injury severity using data from the National Electronic Injury Surveillance System (NEISS) and the Consumer Product Safety Risk Management System (CPSRMS).

The framework integrates structured data, large language model (LLM)-based narrative information extraction, and econometric modeling to examine demographic, behavioral, environmental, and equipment-related risk factors.

## Research Framework

<p align="center">
  <img src="assets/framework.png" alt="LLM-assisted e-bike injury surveillance framework" width="850">
</p>

*Research framework integrating LLM-based incident classification, information extraction, contributing-factor detection, and injury severity modeling.*

## Data

The final e-bike injury severity estimation sample consists of:

- **NEISS:** 1,181 observations
- **CPSRMS:** 278 observations

Injury severity outcomes are harmonized into three ordered, source-specific severity levels.

## Methodology

- Data preprocessing and injury severity harmonization
- LLM-based narrative information extraction
- Descriptive and comparative data analysis
- Separate and joint ordered logit modeling
- Cross-source scale heterogeneity and likelihood-ratio testing

## Technologies and Methods

| Area | Tools and methods |
| --- | --- |
| Programming and data analysis | Python, pandas, NumPy |
| Artificial intelligence | Large language models, narrative information extraction |
| Statistical modeling | Ordered logit, joint scaled models, maximum likelihood estimation |
| Model evaluation | Likelihood-ratio tests, AIC, BIC |

## Installation

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Documentation

- [Data requirements](Data/README.md)
- [Model comparison table](final_models/manuscript_tables/four_model_comparison_table.tex)

## Data Availability

Private source workbooks, curated incident-level datasets, and generated analysis outputs are not tracked in this repository.
