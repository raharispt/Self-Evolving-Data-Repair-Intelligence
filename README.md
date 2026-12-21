# Self-Evolving Data Repair Intelligence

### Intelligent Dataset Damage Simulation, Automated Data Repair and Machine Learning Evaluation

## Overview

Self-Evolving Data Repair Intelligence is a web-based application developed to analyze, simulate, and repair data-quality issues in structured datasets. The platform provides a centralized environment for uploading CSV and Excel files, identifying data defects, simulating dataset damage, applying multiple repair strategies, and comparing repair effectiveness.

The system includes an intelligent rule-based recommendation engine that evaluates dataset quality and suggests suitable repair strategies. It also integrates Random Forest-based machine learning evaluation to assess the impact of different repair techniques on predictive performance.

The main goal is to improve dataset quality, simplify data-cleaning processes, and evaluate how different repair strategies influence machine learning results.

## Key Features

- **Dataset Upload:** Upload and process CSV and Excel datasets.
- **Dataset Quality Analysis:** Identify missing values, duplicate records, and potential outliers.
- **Damage Simulation:** Introduce controlled missing values, numerical noise, categorical noise, and duplicate records.
- **Automated Data Repair:** Apply mean, median, mode, IQR-based outlier treatment, and duplicate removal.
- **Repair Strategy Comparison:** Compare multiple repair techniques based on dataset-quality metrics.
- **Intelligent Recommendation:** Recommend suitable repair strategies using predefined rules and quality scoring.
- **Independent ML Evaluation:** Evaluate original and repaired datasets using Random Forest.
- **Repeated ML Evaluation:** Perform repeated randomized holdout testing to compare model performance across different data splits.
- **Evaluation Reports:** View and download machine learning evaluation results.
- **Performance Analysis:** Compare evaluation metrics, including precision, recall, and F1-score.

## Intelligent Recommendation System

The application includes a rule-based recommendation engine that analyzes dataset-quality issues and identifies suitable repair strategies.

The implementation includes:

- Dataset-quality assessment.
- Missing-value and duplicate analysis.
- Outlier-related quality assessment.
- Predefined repair strategy evaluation.
- Rule-based scoring and recommendation generation.
- Selection of the highest-scoring repair strategy.

The recommendation engine helps users identify appropriate data-cleaning techniques without requiring a separately trained recommendation model.

## Machine Learning Evaluation

The system uses a Random Forest model to evaluate the effect of data repair on predictive performance.

The implementation includes:

- Dataset preprocessing and feature preparation.
- Training and testing data separation.
- Random Forest model training.
- Independent holdout evaluation.
- Repeated randomized holdout evaluation.
- Comparison of original and repaired dataset performance.
- Performance measurement using classification metrics such as precision, recall, and weighted F1-score.

This evaluation helps determine whether different data-repair strategies improve predictive performance.

## Technology Stack

| **Category** | **Technologies** |
|---|---|
| Programming Language | Python |
| Web Framework | Django |
| Database | SQLite, PostgreSQL |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| ML Algorithm | Random Forest |
| Data Repair | Mean, Median, Mode, IQR |
| File Processing | CSV, Excel, OpenPyXL |
| Report Generation | ReportLab |
| Frontend | HTML, CSS, JavaScript |
| Deployment | Render |
| Version Control | Git, GitHub |

## Project Objectives

- Develop a centralized platform for dataset-quality analysis and repair.
- Identify common data-quality problems in structured datasets.
- Simulate different types of dataset damage for testing.
- Implement and compare multiple data-repair strategies.
- Recommend suitable repair techniques using rule-based intelligence.
- Evaluate the impact of data cleaning on machine learning performance.
- Simplify dataset preprocessing through a web-based application.

## Future Scope

- Advanced machine-learning-based repair recommendations.
- Integration of deep learning techniques for complex data-error detection.
- Advanced noisy-data and incorrect-label correction.
- Automated repair strategy optimization.
- Integration of explainable AI for repair decisions.
- Support for larger and more complex datasets.
- Continuous learning and adaptive repair strategy selection.

## Developer

Raharis PT
B.Tech – Artificial Intelligence and Data Science

[LinkedIn](https://www.linkedin.com/in/raharispt/)

**Live Application:** https://self-evolving-data-repair-intelligence.onrender.com/

**GitHub Repository:** https://github.com/raharispt/Self-Evolving-Data-Repair-Intelligence

---

**Building intelligent solutions for automated data quality improvement and reliable machine learning.**
