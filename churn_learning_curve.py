import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import learning_curve, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, make_scorer

df = pd.read_csv('data/telecom_churn.csv')

X = df.drop(columns=['customer_id', 'churned'])
y = df['churned']

numeric_features = ['tenure', 'monthly_charges', 'total_charges', 'num_support_calls']
categorical_features = ['gender', 'senior_citizen', 'contract_type', 'internet_service', 
                        'payment_method', 'has_partner', 'has_dependents']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)
    ])

model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

train_sizes, train_scores, test_scores = learning_curve(
    model_pipeline, X, y, 
    train_sizes=np.linspace(0.1, 1.0, 5), 
    cv=5, # Stratified cross-validation بشكل تلقائي في sklearn للمصنفات
    scoring='f1', 
    n_jobs=-1
)

train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

plt.figure(figsize=(10, 6))
plt.plot(train_sizes, train_mean, 'o-', color="r", label="Training score")
plt.plot(train_sizes, test_mean, 'o-', color="g", label="Cross-validation score")

plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="r")
plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color="g")

plt.title("Learning Curve (Logistic Regression)")
plt.xlabel("Training Set Size")
plt.ylabel("F1 Score")
plt.legend(loc="best")
plt.grid(True)
plt.savefig("learning_curve_plot.png")
plt.show()