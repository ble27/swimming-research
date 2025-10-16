import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 1. Data cleaning
num_labels_to_remove = [5, 6, 10, 11, 21]
df = pd.read_csv("Total_LB_3sec_Feature_Data.csv")
df = df[~df["Activity_Label"].isin(num_labels_to_remove)]
df_clean = df[np.isfinite(df).all(axis=1)]
df_clean = df_clean.dropna(axis=0)
df_clean = df_clean.dropna(axis=1)
df_clean = df_clean.drop_duplicates()
df_clean = df_clean.fillna(df_clean.mean())
feature_names = df_clean.columns.tolist()  # Use cleaned columns

# 2. Data Splitting & Training
X = df_clean.drop("Activity_Label", axis=1).values
Y = df_clean["Activity_Label"].values
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=50)

# 3. Scale Training Features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Fixed typo here

# 4. PCA
pca = PCA(n_components=0.95)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

cumsum = np.cumsum(pca.explained_variance_ratio_)
num_comp = np.argmax(cumsum >= 0.95) + 1
print(f"Total components for 95% variance is {num_comp}")

# Analyze most impactful features in first principal component
loadings_pc1 = np.abs(pca.components_[0])
top_features_pc1 = np.argsort(loadings_pc1)[::-1]
print([feature_names[i] for i in top_features_pc1[:5]])

# Determine the number of variance in the first two PCA
print(pca.explained_variance_ratio_[:2].sum())
plt.plot(np.cumsum(pca.explained_variance_ratio_))
plt.xlabel('Number of components')
plt.ylabel('Cumulative Explained Variance')
# plt.show()

plt.scatter(X_train_pca[:,0], X_train_pca[:, 1])
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.title('First Two Principal Components')
# plt.show()

# 5. Logistic Regression with PCA
lr = LogisticRegression()
lr.fit(X_train_pca, Y_train)
Y_pred = lr.predict(X_test_pca)
print("Accuracy for Logistic Regression (PCA): ", accuracy_score(Y_test, Y_pred))
print("Confusion matrix: ", confusion_matrix(Y_test, Y_pred))

# 6. Random Forest Classifier -- Uses Scaled X data -- Not very accurate
rfc = RandomForestClassifier()
rfc.fit(X_train_scaled, Y_train)
Y_pred_rfc = rfc.predict(X_test_scaled)
print("Accuracy for RFC (non-PCA): ", accuracy_score(Y_test, Y_pred_rfc))

# 7. Gradient Boosting Classifier
GBC = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    random_state=99,
    max_features='sqrt'
)
GBC.fit(X_train_scaled, Y_train)
Y_pred_GBC = GBC.predict(X_test_scaled)
print(f"Gradient Boosting Classifier accuracy: {accuracy_score(Y_test, Y_pred_GBC):.2f}")
print("Confusion Matrix:\n", confusion_matrix(Y_test, Y_pred_GBC))

# Cross Validation with RFC
from sklearn.model_selection import cross_val_score
cv_scores = cross_val_score(RandomForestClassifier(), X, Y, cv=5)
print("Random Forest 5-fold CV mean accuracy:", cv_scores.mean())