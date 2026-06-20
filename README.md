#Sales Prediction using Machine Learning

A Python-based Machine Learning project that predicts future sales based on TV, Radio, and Newspaper advertising spend. Using Multiple Linear Regression, this project evaluates channel ROI, forecasts revenue, and delivers actionable, data-driven insights to help businesses optimize their marketing budgets.

#Project Overview

In the modern business landscape, optimizing marketing budgets is crucial. This project analyzes historical advertising data to answer key business questions:

How much does a $1 investment in TV advertising impact total sales?

Which marketing channel provides the highest Return on Investment (ROI)?

Can we accurately predict future sales based on a planned advertising budget?

#Dataset

The project uses an advertising.csv dataset containing the following features:

TV: Advertising budget spent on TV broadcasts.

Radio: Advertising budget spent on Radio broadcasts.

Newspaper: Advertising budget spent on Newspaper print.

Sales: The target variable representing the total sales achieved.

(Note: The dataset is cleaned automatically within the script by dropping non-predictive index columns).

#Tech Stack

This project is built using Python and relies on the following core libraries:

Pandas / NumPy: Data manipulation and numerical calculations.

Scikit-Learn: Machine learning modeling (LinearRegression), data splitting, and evaluation metrics.

Matplotlib / Seaborn: Data visualization.

#Installation & Usage

Clone the repository:

git clone [https://github.com/your-username/sales-prediction.git](https://github.com/your-username/sales-prediction.git)
cd sales-prediction


Install the required dependencies:
Ensure you have Python installed, then run:

pip install pandas numpy scikit-learn matplotlib seaborn


Run the script:
Place your advertising.csv file in the same directory as the script, then execute:

python sales_prediction.py


#Model Performance & Insights

The script trains a Multiple Linear Regression model, chosen specifically for its interpretability in business contexts.

Performance Metrics: Evaluated using Root Mean Squared Error (RMSE) and R-squared (Accuracy) to ensure reliable predictions.

Feature Coefficients: The model extracts the mathematical weight of each advertising channel, allowing marketing teams to see exactly which platform drives the most sales per unit spent.

Visualizations: Generates an Actual vs. Predicted Sales scatter plot to visually demonstrate the model's accuracy.

#Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.
