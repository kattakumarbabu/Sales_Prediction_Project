# 1. IMPORTING LIBRARIES
import pandas as pd # Used for reading and manipulating data tables
import matplotlib.pyplot as plt # Used for creating graphs
from sklearn.model_selection import train_test_split # Used to split our data
from sklearn.linear_model import LinearRegression # Our Machine Learning Algorithm
from sklearn.metrics import r2_score # Used to grade our model's accuracy

print("Starting the Machine Learning process...\n")

# 2. LOADING AND CLEANING THE DATA
# We load the CSV file into a "DataFrame" (think of it like an Excel sheet in Python)
df = pd.read_csv("../data/Advertising.csv")

# The first column is just row numbers, which is useless for prediction. We drop it.
df = df.drop(df.columns[0], axis=1) 

# 3. SEPARATING FEATURES AND TARGET
# Features (X): What we use to make predictions (Ad spending)
X = df[['TV', 'Radio', 'Newspaper']]
# Target (y): What we want to predict (Sales)
y = df['Sales']

# 4. SPLITTING THE DATA
# We hide 20% of our data to "test" the model later, like a final exam.
# The model will train on the other 80%.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5. TRAINING THE MODEL
# We initialize our Linear Regression model and tell it to find the patterns in the training data
model = LinearRegression()
model.fit(X_train, y_train)

# 6. TESTING THE MODEL
# We ask the model to predict sales for the 20% of data it has never seen
y_pred = model.predict(X_test)

# We grade the model's performance out of 100%
accuracy = r2_score(y_test, y_pred) * 100
print(f"Model Accuracy (R-squared): {accuracy:.2f}%\n")

# 7. ANALYZING BUSINESS IMPACT
print("--- Actionable Business Insights ---")
print("How much does 1 unit of spend increase sales by?")
for platform, impact in zip(X.columns, model.coef_):
    print(f"- {platform}: {impact:.4f} extra units sold")