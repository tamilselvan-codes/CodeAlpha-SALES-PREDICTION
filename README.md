# Sales Prediction using Machine Learning

A Machine Learning project that predicts product sales based on advertising expenditure across different media channels. Using **Multiple Linear Regression**, the model analyzes the influence of TV, Radio, and Newspaper advertising and provides data-driven insights to support effective marketing decisions.

---

## Overview

Marketing plays a vital role in business growth, and understanding the effectiveness of different advertising channels is essential. This project leverages historical advertising data to:

* Predict future sales based on advertising budgets.
* Measure the impact of TV, Radio, and Newspaper advertisements.
* Identify the most effective marketing channel.
* Help businesses optimize their advertising investments.

---

## Dataset

The project uses an **advertising.csv** dataset containing the following features:

| Feature       | Description                              |
| ------------- | ---------------------------------------- |
| **TV**        | Amount spent on TV advertisements        |
| **Radio**     | Amount spent on Radio advertisements     |
| **Newspaper** | Amount spent on Newspaper advertisements |
| **Sales**     | Total sales generated (Target Variable)  |

> Any unnecessary index columns are automatically removed during preprocessing.

---

## Technologies Used

* **Python**
* **Pandas** & **NumPy** – Data manipulation and numerical operations
* **Scikit-Learn** – Model building and evaluation
* **Matplotlib** & **Seaborn** – Data visualization

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/your-username/sales-prediction.git
cd sales-prediction
```

### Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Run the Project

Place the `advertising.csv` dataset in the project directory and execute:

```bash
python sales_prediction.py
```

---

## Machine Learning Model

This project uses **Multiple Linear Regression**, which is highly interpretable and suitable for understanding the relationship between advertising expenditure and sales.

### Model Workflow

1. Data preprocessing and cleaning.
2. Splitting the dataset into training and testing sets.
3. Training the Multiple Linear Regression model.
4. Predicting sales on unseen data.
5. Evaluating model performance.

---

## Performance Evaluation

The model is assessed using:

* **R² Score** – Measures prediction accuracy.
* **Root Mean Squared Error (RMSE)** – Evaluates prediction error.

---

## Insights Generated

* Determines the contribution of each advertising channel to sales.
* Identifies the channel with the highest return on investment (ROI).
* Forecasts future sales based on planned marketing budgets.
* Provides actionable insights for improving advertising strategies.

---

## Visualization

The project generates an **Actual vs Predicted Sales** scatter plot, enabling users to visually assess the accuracy of the model and understand prediction performance.

---

## Key Features

✔️ Sales forecasting using Machine Learning
✔️ Multiple Linear Regression model
✔️ Performance evaluation with R² and RMSE
✔️ Advertising channel impact analysis
✔️ Data visualization for better insights
✔️ Easy-to-understand and reusable code

---

## Contributing

Contributions, suggestions, and feature requests are always welcome. Feel free to fork the repository and submit a pull request.

---

## License

This project is intended for educational and learning purposes. Feel free to modify and use it for your own projects.

---

if you found this project useful, consider giving it a star on GitHub!
