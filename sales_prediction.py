import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 1. GENERATE MOCK DATA (Replace with your CSV)
# ==========================================
np.random.seed(42)
n_samples = 1000

# Features
ad_spend = np.random.uniform(1000, 10000, n_samples)
platforms = np.random.choice(['Social Media', 'TV', 'Search Engine', 'Email'], n_samples)
segments = np.random.choice(['Gen Z', 'Millennials', 'Gen X', 'Boomers'], n_samples)

# Create a realistic target variable (Sales) with some noise
# Formula: Base Sales + (Ad Spend * ROI multiplier) + Platform effect + Segment effect + noise
sales = (
    5000 + 
    (ad_spend * 2.5) + 
    np.where(platforms == 'TV', 3000, 0) +
    np.where(platforms == 'Search Engine', 5000, 0) +
    np.where(segments == 'Millennials', 4000, 0) +
    np.random.normal(0, 2000, n_samples) # Random noise
)

# Create DataFrame
df = pd.DataFrame({
    'advertising_spend': ad_spend,
    'platform': platforms,
    'target_segment': segments,
    'sales': sales
})

# Example of loading your own data instead:
# df = pd.read_csv('your_marketing_data.csv')

print("Data Preview:")
print(df.head(), "\n")

# ==========================================
# 2. DATA PREPARATION & FEATURE ENGINEERING
# ==========================================
# Handle missing values (if any existed in a real dataset)
df = df.dropna() 

X = df[['advertising_spend', 'platform', 'target_segment']]
y = df['sales']

# Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Define preprocessing steps
# We use OneHotEncoder for categorical variables to convert them into numbers
categorical_features = ['platform', 'target_segment']
categorical_transformer = OneHotEncoder(drop='first') # drop='first' avoids multicollinearity

# Combine preprocessing steps
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', categorical_transformer, categorical_features)
    ],
    remainder='passthrough' # Keep 'advertising_spend' as is so we can interpret its direct dollar impact
)

# ==========================================
# 3. BUILD AND TRAIN THE MODEL
# ==========================================
# We use Linear Regression because it allows for excellent interpretability of marketing impact
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Train the model
model_pipeline.fit(X_train, y_train)

# ==========================================
# 4. FORECASTING & EVALUATION
# ==========================================
# Predict on the test set
y_pred = model_pipeline.predict(X_test)

# Calculate performance metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("--- Model Performance ---")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
print(f"R-squared (Accuracy): {r2 * 100:.2f}%\n")

# ==========================================
# 5. DELIVER ACTIONABLE INSIGHTS
# ==========================================
# Extract feature names and coefficients to understand the impact of each variable
regressor = model_pipeline.named_steps['regressor']
encoder = model_pipeline.named_steps['preprocessor'].named_transformers_['cat']

# Get categorical feature names after One-Hot Encoding
encoded_cat_features = encoder.get_feature_names_out(categorical_features)
all_features = list(encoded_cat_features) + ['advertising_spend']

# Map coefficients to feature names
coefficients = pd.DataFrame({
    'Feature': all_features,
    'Impact on Sales ($)': regressor.coef_
}).sort_values(by='Impact on Sales ($)', ascending=False)

print("--- Marketing Impact Analysis ---")
print(coefficients.to_string(index=False), "\n")

# Isolate Advertising Spend Impact
ad_spend_impact = coefficients[coefficients['Feature'] == 'advertising_spend']['Impact on Sales ($)'].values[0]
print("--- Actionable Business Insight ---")
print(f"For every additional $1 spent on advertising, sales are expected to increase by ${ad_spend_impact:.2f}, holding all other factors constant.")

# ==========================================
# 6. VISUALIZATION
# ==========================================
# Plot Actual vs. Predicted Sales
plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, color='blue')
plt.plot([y.min(), y.max()], [y.min(), y.max()], color='red', linestyle='--') # Perfect prediction line
plt.title('Actual vs. Predicted Sales')
plt.xlabel('Actual Sales ($)')
plt.ylabel('Predicted Sales ($)')
plt.grid(True)
plt.show()