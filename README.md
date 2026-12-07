# US Highway-Rail Grade Crossing Accidents

Analysis and classification modelling of highway-rail crossing accidents in the United States. Team project.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=flat-square&logo=plotly&logoColor=white)

## Data

[Railroad accident and incident data on Kaggle](https://www.kaggle.com/datasets/chrico03/railroad-accident-and-incident-data). The original 239,487 rows and 141 columns were reduced to 120,365 rows and 46 columns by removing redundant fields.

## Approach

1. Preprocessing and removal of duplicated information (`preprocess.py`)
2. Exploratory analysis of location, vehicle, train and environmental factors
3. Decision tree and random forest classifiers, including one-vs-rest
4. SMOTE to address class imbalance (`Project_Main_Final.py`)

## Run

```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn imbalanced-learn
python preprocess.py
python Project_Main_Final.py
```

The scripts expect the Kaggle CSV in the working directory.

---

By [Vishal Fulsundar](https://github.com/vishalgwu) · [Portfolio](https://vishalgwu.github.io/vishal-portfolio/) · [LinkedIn](https://www.linkedin.com/in/vishalfulsundar/)
