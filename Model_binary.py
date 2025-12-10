import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
# from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

# Classification for Jump, Entry, Recovery (USED below)
activity_13_labels = {
    1: 'Intermediate', 2: 'Intermediate', 3: 'Intermediate', 5: 'Intermediate', 
    6: 'Intermediate', 7: 'Beginner', 8: 'Intermediate', 9: 'Beginner', 
    10: 'Intermediate', 11: 'Advanced', 12: 'Intermediate', 13: 'Beginner', 
    14: 'Beginner', 15: 'Intermediate', 16: 'Beginner', 17: 'Beginner', 
    18: 'Intermediate', 20: 'Advanced', 21: 'Beginner', 22: 'Beginner', 
    23: 'Intermediate', 25: 'Intermediate', 26: 'Intermediate', 28: 'Beginner', 
    29: 'Intermediate', 31: 'Intermediate', 33: 'Intermediate', 34: 'Beginner', 
    35: 'Intermediate', 36: 'Beginner', 37: 'Intermediate', 38: 'Intermediate', 
    39: 'Advanced', 40: 'Beginner', 41: 'Advanced', 42: 'Advanced', 
    43: 'Intermediate', 44: 'Beginner'
}

# Main classification for all participants (NOT used)
activity_13_labels_all = {
    1: 'Intermediate', 2: 'Intermediate', 3: 'Intermediate', 4: 'Beginner', 5: 'Intermediate',6: 'Advanced',
    7: 'Intermediate', 8: 'Advanced', 9: 'Intermediate', 10: 'Intermediate', 11: 'Advanced', 12: 'Advanced',
    13: 'Intermediate', 14: 'Intermediate', 15: 'Beginner', 16: 'Intermediate', 17: 'Intermediate',
    18: 'Intermediate', 19: 'Advanced', 20: 'Advanced', 21: 'Intermediate', 22: 'Intermediate',
    23: 'Advanced', 24: 'Advanced', 25: 'Intermediate', 26: 'Beginner', 27: 'Intermediate',
    28: 'Intermediate', 29: 'Intermediate', 30: 'Intermediate', 31: 'Beginner',
    32: 'Intermediate', 33: 'Beginner', 34: 'Intermediate', 35: 'Intermediate',
    36: 'Intermediate', 37: 'Beginner', 38: 'Beginner', 39: 'Intermediate', 40: 'Intermediate', 
    41: 'Intermediate', 42: 'Intermediate', 43: 'Intermediate', 44: 'Intermediate',
}

df_3sec = pd.read_csv("Datasets/Total_Wrist_3sec_Feature_Data.csv")
df_2sec = pd.read_csv("Datasets/Total_Wrist_2sec_Feature_Data copy.csv")


# Replace df_3sec with df_2sec to test 2-sec dataset
df_model = df_3sec[df_3sec["Activity_Label"] == 13].copy()
df_model["Skill_Level"] = df_model["Participant"].map(activity_13_labels)

# Drop participants that doesn't perform activity label 13
df_model.dropna(subset = ["Skill_Level"], inplace = True)

# Define X, Y, groups
groups = df_model["Participant"]

ranked_features_3sec = pd.read_csv("wrist_3sec_features_ranking_updated.csv")
ranked_features_2sec = pd.read_csv("wrist_2sec_features_ranking_updated.csv")

# List of top 10 features
# replace ranked_features_3sec with ranked_features_2sec to test 2-sec dataset
top_10_features_ranked = ranked_features_3sec["Feature"].tolist()[:10]

# X is training set, Y is the classification to predict
X = df_model[top_10_features_ranked].copy()
X.replace([-np.inf, np.inf], np.nan, inplace = True)
X.dropna(how = 'all', axis= 1, inplace = True)
X.fillna(X.mean(), inplace = True)
Y_raw = df_model["Skill_Level"]

# Encode Beginner, Intermediate, Advanced as 0, 1, 2
le = LabelEncoder()
Y = le.fit_transform(Y_raw)

# Collapse label from Intermediate and Advanced to Nonbeginner  (BINARY classification)
def simplify_label(label):
    if label == "Beginner":
        return "Beginner"
    else:
        return "Nonbeginner"
    
# Y_bin = Y_binary 
Y_bin_raw = df_model["Skill_Level"].apply(simplify_label)
le_bin = LabelEncoder()
Y_bin = le_bin.fit_transform(Y_bin_raw)

# Initialize LOGO
logo = LeaveOneGroupOut()

# Dictionary to store results
results = {
    "XGBoost": {"true": [], "pred": []},
    "RandomForest": {"true": [], "pred": []},
    "SVM": {"true": [], "pred": []}
}

# Best parameters after tuning
best_params_rf = {'n_estimators': 300, 'min_samples_split': 5, 'min_samples_leaf': 2, 'max_features': 'sqrt', 'max_depth': 15}
best_params_svm = {'kernel': 'rbf', 'gamma': 'scale', 'C': 10} 
best_params_xgb = {'subsample': 0.6, 'reg_lambda': 1, 'reg_alpha': 0, 'n_estimators': 100, 'min_child_weight': 1, 'max_depth': 3, 'learning_rate': 0.05, 'colsample_bytree': 0.8}

# Performs LOGO
# logo.split splits into train and test indices
for train_index, test_index in logo.split(X, Y_bin, groups=groups):

    # Slice data
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    Y_train, Y_test = Y_bin[train_index], Y_bin[test_index]
    # print(X_train.shape, X_test.shape)
   
    # Scales data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # XGBoost
    model_xgb = XGBClassifier(
        objective = 'binary:logistic',
        eval_metric = 'logloss',  
        use_label_encoder = False,
        **best_params_xgb)
    
    # Fits the model with both X and Y train
    model_xgb.fit(X_train_scaled, Y_train)
    preds_xgb = model_xgb.predict(X_test_scaled)

    # Stores the results of actual vs. predicted results from XGB model
    results["XGBoost"]["true"].extend(Y_test)
    results["XGBoost"]["pred"].extend(preds_xgb)

    # Random Forest
    model_rf = RandomForestClassifier(
        class_weight = 'balanced',
        **best_params_rf)
    
    model_rf.fit(X_train_scaled, Y_train)
    preds_rf = model_rf.predict(X_test_scaled)

    # Stores the results of actual vs. predicted results from RF model
    results["RandomForest"]["true"].extend(Y_test)
    results["RandomForest"]["pred"].extend(preds_rf)

    model_SVM = SVC(
        class_weight = 'balanced',
        **best_params_svm)
    
    model_SVM.fit(X_train_scaled, Y_train)
    preds_SVM = model_SVM.predict(X_test_scaled)

    # Stores the results of actual vs. predicted results from SVM
    results["SVM"]["true"].extend(Y_test)
    results["SVM"]["pred"].extend(preds_SVM)

# Results report
for algorithm, data in results.items():
    print(f"=== {algorithm} (Beginner vs Nonbeginner) Results ===")
    print(classification_report(
        data["true"],
        data["pred"],
        target_names=le_bin.classes_
    ))
    acc = accuracy_score(data["true"], data["pred"])
    print(f"Overall accuracy: {acc:.4f}")

    # Confusion matrix
    cm = confusion_matrix(data["true"], data["pred"])
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)
    print()