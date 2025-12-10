import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Wrists 3-sec and 2-sec files
df_3sec = pd.read_csv("Total_Wrist_3sec_Feature_Data.csv")
df_2sec = pd.read_csv("Total_Wrist_2sec_Feature_Data.csv")

activity_to_track = [13]
def get_top_features (raw_df, label_name):
    df_filtered = raw_df[raw_df["Activity_Label"].isin(activity_to_track)].copy()

    # Drop non-features columns
    df_features = df_filtered.drop(["Participant", "Activity_Label"], axis = 1)

    # Clean and replace df with NaNs
    df_features.replace([-np.inf, np.inf], np.nan, inplace = True)
    df_features.dropna(axis = 1, how = 'all', inplace = True)
    df_features.fillna(df_features.mean(), inplace = True)

    # Select numeric columns only
    feature_names = df_features.select_dtypes(include = [np.number]).columns.tolist()

    # Scales data and creates a scaled df
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df_features[feature_names])
    df_scaled = pd.DataFrame(scaled_data, columns = feature_names)

    # PCA, fits the scaled df
    pca_model = PCA(n_components = 2)
    pca_model.fit(df_scaled)
    
    # Rank features
    importance_scores = np.abs(pca_model.components_).mean(axis=0)
    importance_df = pd.DataFrame({
        'Feature': feature_names, 
        'Importance': importance_scores}).sort_values(by = 'Importance', ascending = False)
    
    return importance_df


# Run for 3 sec
top_wrist_3_sec = get_top_features(df_3sec, "Wrist_3sec")
