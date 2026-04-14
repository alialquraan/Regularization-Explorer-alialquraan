import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(filepath):
    df = pd.read_csv(filepath)
    
    df['total_charges'] = pd.to_numeric(df['total_charges'], errors='coerce').fillna(0)
    
    categorical_cols = ['gender', 'contract_type', 'internet_service', 
                        'payment_method', 'has_partner', 'has_dependents']
    
    X = pd.get_dummies(df.drop('customer_id', axis=1), columns=categorical_cols, drop_first=True)
    y = X.pop('churned')
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    return X_scaled, y, X.columns

def train_regularization_paths(X, y, c_values):
    l1_coefs = []
    l2_coefs = []
    
    for c in c_values:
        m1 = LogisticRegression(penalty='l1', C=c, solver='saga', max_iter=5000, random_state=42)
        m1.fit(X, y)
        l1_coefs.append(m1.coef_[0])
        
        m2 = LogisticRegression(penalty='l2', C=c, solver='saga', max_iter=5000, random_state=42)
        m2.fit(X, y)
        l2_coefs.append(m2.coef_[0])
        
    return np.array(l1_coefs), np.array(l2_coefs)

def plot_coefficients(c_values, l1_coefs, l2_coefs, feature_names):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    
    for i in range(len(feature_names)):
        ax1.plot(c_values, l1_coefs[:, i], label=feature_names[i])
    ax1.set_xscale('log')
    ax1.set_title('L1 Regularization Path (Lasso) - Feature Elimination')
    ax1.set_ylabel('Coefficients')
    ax1.grid(True, alpha=0.3)
    
    for i in range(len(feature_names)):
        ax2.plot(c_values, l2_coefs[:, i])
    ax2.set_xscale('log')
    ax2.set_title('L2 Regularization Path (Ridge) - Coefficient Shrinkage')
    ax2.set_xlabel('C (Log Scale)')
    ax2.set_ylabel('Coefficients')
    ax2.grid(True, alpha=0.3)
    
    ax1.legend(loc='center left', bbox_to_anchor=(1, 0), fontsize='x-small', ncol=1)
    
    plt.tight_layout()
    plt.savefig('regularization_plot.png')
    plt.show()

def main():
    FILE_PATH = 'data/telecom_churn.csv'
    C_VALUES = np.logspace(-3, 2, 20)
    
    print("1. Loading and preprocessing data...")
    X_scaled, y, feature_names = load_and_preprocess_data(FILE_PATH)
    
    print("2. Training models (this may take a moment)...")
    l1_res, l2_res = train_regularization_paths(X_scaled, y, C_VALUES)
    
    print("3. Generating plots...")
    plot_coefficients(C_VALUES, l1_res, l2_res, feature_names)
    print("Done! Plot saved as 'regularization_plot.png'")

if __name__ == "__main__":
    main()