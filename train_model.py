import pandas as pd
import numpy as np
import joblib 

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# --Load dataset-- 
loan_df = pd.read_csv("loan_approval_data.csv")

# --Handle Missing values--

categorical_cols = loan_df.select_dtypes(include=['object']).columns
numerical_cols = loan_df.select_dtypes(include=['number']).columns

num_impute = SimpleImputer(strategy='mean')
loan_df[numerical_cols] = num_impute.fit_transform(loan_df[numerical_cols])

cat_impute = SimpleImputer(strategy='most_frequent')
loan_df[categorical_cols] = cat_impute.fit_transform(loan_df[categorical_cols])

# --Feature Encoding-- 

# label encoding
le = LabelEncoder()  
loan_df['Loan_Approved'] = le.fit_transform(loan_df['Loan_Approved'])

# One-hot-encoding 
onehot_cols = ['Marital_Status', 'Employment_Status', 'Loan_Purpose', 'Education_Level', 'Gender', 'Employer_Category', 'Property_Area']

# Remember raw category options (for building the Streamlit dropdowns)
raw_categories = {c: sorted(pd.read_csv("loan_approval_data.csv")[c].dropna().unique().tolist())
                  for c in onehot_cols}

onehot_encoder = OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')
encoded = onehot_encoder.fit_transform(loan_df[onehot_cols])

# Create DataFrame 
encoded_df = pd.DataFrame(
    encoded, columns=onehot_encoder.get_feature_names_out(onehot_cols), index=loan_df.index
)

# merge data 
loan_df = pd.concat([loan_df.drop(columns=onehot_cols), encoded_df], axis=1)


# --Feature Engineering--

# Total income 
loan_df['Total_Income'] = loan_df['Applicant_Income'] + loan_df['Coapplicant_Income'] 

# Montly Installment 
loan_df['Monthly_Installment'] = loan_df['Loan_Amount'] / loan_df['Loan_Term']  

# Is loan fully backed by assets or not 
loan_df['Collateral_Loan_Ratio'] = loan_df['Collateral_Value'] / loan_df['Loan_Amount']

# input & ouput features
X = loan_df.drop(['Loan_Approved', 'Applicant_ID'], axis =1)
y = loan_df['Loan_Approved']

feature_columns = X.columns.tolist()

# --Train test split--
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size = 0.2, random_state = 42
)

# --Scaling-- 

scaler = StandardScaler()
X_train_scaler = scaler.fit_transform(X_train)
X_test_scaler = scaler.transform(X_test) 

# --Best Model Performs is 'Decision Tree'-- 

model = DecisionTreeClassifier(
    max_depth = 12,
    min_samples_leaf = 6,
    random_state = 42
)

model.fit(X_train_scaler, y_train)

y_pred = model.predict(X_test_scaler)

# --Evalution Metrics--

metrics = {
    'accuracy' :accuracy_score(y_test, y_pred),
    'precision' :precision_score(y_test, y_pred),
    'recall': recall_score(y_test, y_pred),
    'f1_score' :f1_score(y_test, y_pred)
}

print("Model performance on held-out test set:-") # show this is website.
for k, v in metrics.items():
    print(f"{k} : {v}")

# -- Save the model for building a app-- 

raw_df = pd.read_csv('loan_approval_data.csv')

numeric_raw_cols = ["Applicant_Income", "Coapplicant_Income", "Age", "Dependents",
                     "Credit_Score", "Existing_Loans", "DTI_Ratio", "Savings",
                     "Collateral_Value", "Loan_Amount", "Loan_Term"]

numeric_ranges = {
    c: {
        'min' : float(raw_df[c].min()),
        'max' : float(raw_df[c].max()),
        'median': float(raw_df[c].median()),
    }
    for c in numeric_raw_cols
}

artifacts = {
    'model' : model, 
    'scaler' : scaler,
    'le' : le,
    'onehot_cols' : onehot_cols,
    'onehot_encoder' : onehot_encoder,
    'feature_columns' : feature_columns,
    'metrics' : metrics,
    'numeric_raw_cols' : numeric_raw_cols,
    'raw_categories' : raw_categories,
    'numeric_ranges' : numeric_ranges,
    
}

# Joblib is a python library used for saving and loading python object to/from disk.
joblib.dump(artifacts, "model_artifacts.pkl")
print("\n Saved model_artifacts.pkl") # save the file. 


