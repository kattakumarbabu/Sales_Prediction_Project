# 📈 Advertising Sales Prediction Model

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-orange?style=flat-square&logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red?style=flat-square&logo=streamlit)

## 📌 Project Overview
This project applies machine learning to optimize marketing budgets. By analyzing historical advertising spend across TV, Radio, and Newspaper channels, this **Multiple Linear Regression** model predicts future sales outcomes. 

It also includes a fully interactive web application deployed via Streamlit, allowing non-technical marketing teams to adjust budget sliders and see instant sales predictions.

## 🎯 Key Business Insights Discovered
* **Radio Yields Highest ROI:** For every unit of money spent on Radio, sales increase by ~0.189 units.
* **TV is the Baseline:** TV provides a consistent return of ~0.045 units per unit spent and is highly reliable.
* **Newspaper is Inefficient:** Newspaper advertising showed almost zero correlation with increased sales (~0.002 units), prompting a recommendation to reallocate those funds.
* **Model Accuracy:** The model achieved an **89.94% R-squared score**, proving that sales are highly predictable based on these ad channels.

## 🗂️ Project Structure
```text
Sales_Prediction_Project/
│
├── data/
│   └── Advertising.csv        # The raw dataset
│
├── src/
│   └── train_model.py         # ML training script and analysis
│
├── app.py                     # Streamlit web application
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation