import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import warnings

warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
st.set_page_config(page_title="SMOTE From Scratch", layout="wide")

# --- 1. CUSTOM SMOTE IMPLEMENTATION ---
def apply_custom_smote(X, y, k=5):
    """
    Implements Synthetic Minority Oversampling Technique (SMOTE) manually.
    
    Logic:
    1. Identify the minority and majority classes.
    2. Calculate how many synthetic samples we need to balance the dataset.
    3. For each needed sample:
       a. Pick a random minority point.
       b. Find its 'k' nearest neighbors using Euclidean distance.
       c. Pick one of those neighbors randomly.
       d. Create a synthetic point on the line segment between the point and the neighbor.
    4. Append the synthetic samples to the original dataset.
    """
    
    # Identify minority and majority classes
    class_counts = y.value_counts()
    minority_class = class_counts.idxmin()
    majority_class = class_counts.idxmax()
    
    # How many new samples do we need?
    n_majority = class_counts[majority_class]
    n_minority = class_counts[minority_class]
    n_synthetic_needed = n_majority - n_minority
    
    if n_synthetic_needed <= 0:
        return X, y # Already balanced
        
    # Isolate minority class features
    minority_X = X[y == minority_class].values
    synthetic_samples = []
    
    for _ in range(n_synthetic_needed):
        # Pick a random minority sample
        random_idx = np.random.randint(0, len(minority_X))
        sample = minority_X[random_idx]
        
        # Calculate Euclidean distances to all other minority samples
        # np.linalg.norm computes the straight-line distance
        distances = np.linalg.norm(minority_X - sample, axis=1)
        
        # Sort distances and get indices of k nearest neighbors
        # [1:k+1] ignores the 0th index which is the sample itself (distance = 0)
        nearest_indices = np.argsort(distances)[1:k+1]
        
        # Pick a random neighbor from the k nearest neighbors
        neighbor_idx = np.random.choice(nearest_indices)
        neighbor = minority_X[neighbor_idx]
        
        # Create synthetic sample: sample + random_gap * (neighbor - sample)
        random_gap = np.random.random() # Random number between 0 and 1
        synthetic_sample = sample + random_gap * (neighbor - sample)
        
        synthetic_samples.append(synthetic_sample)
        
    # Convert synthetic samples to DataFrame and Series
    synthetic_X = pd.DataFrame(synthetic_samples, columns=X.columns)
    synthetic_y = pd.Series([minority_class] * len(synthetic_samples), name=y.name)
    
    # Combine original data with new synthetic data
    new_X = pd.concat([X, synthetic_X], ignore_index=True)
    new_y = pd.concat([y, synthetic_y], ignore_index=True)
    
    return new_X, new_y

# --- 2. HELPER FUNCTIONS ---
def plot_class_distribution(y, title):
    """Plots a simple bar chart showing the count of each class."""
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(x=y, ax=ax, palette='viridis')
    ax.set_title(title)
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    st.pyplot(fig)

def train_and_evaluate(X, y):
    """Trains a Logistic Regression model and returns accuracy and confusion matrix."""
    # Split the dataset into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize and train the model
    model = LogisticRegression(max_iter=5000)
    model.fit(X_train, y_train)
    
    # Make predictions
    predictions = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, predictions)
    cm = confusion_matrix(y_test, predictions)
    
    return accuracy, cm

# --- 3. STREAMLIT UI ---
st.title("🚀 SMOTE From Scratch for Handling Imbalanced Datasets")
st.markdown("""
This beginner-friendly project demonstrates how to handle **Class Imbalance** in Machine Learning datasets. 
Instead of using libraries, we have built the **SMOTE** (Synthetic Minority Oversampling Technique) algorithm completely from scratch!
""")

# Load the dataset
try:
    df = pd.read_csv('dataset.csv')
    
    # Ensure there is a 'target' column. If not, pick the last column as target.
    if 'target' not in df.columns:
        target_col = df.columns[-1]
        df.rename(columns={target_col: 'target'}, inplace=True)
        
except FileNotFoundError:
    st.error("Error: 'dataset.csv' not found. Please place the dataset in the same folder as app.py")
    st.stop()

# Basic dataset info
st.subheader("1. Dataset Preview")
st.dataframe(df.head())

# Separate Features (X) and Target (y)
X = df.drop('target', axis=1)
y = df['target']

col1, col2 = st.columns(2)

with col1:
    st.subheader("2. Before SMOTE (Imbalanced)")
    st.write(f"Total Samples: {len(X)}")
    st.write("Class Counts:", y.value_counts().to_dict())
    plot_class_distribution(y, "Class Distribution (Before SMOTE)")
    
    # Train model before SMOTE
    acc_before, cm_before = train_and_evaluate(X, y)
    st.success(f"**Accuracy (Imbalanced):** {acc_before * 100:.2f}%")
    st.write("**Confusion Matrix:**")
    st.write(cm_before)

# SMOTE Configuration Slider (Bonus feature)
st.sidebar.header("SMOTE Settings")
k_neighbors = st.sidebar.slider("Number of Neighbors (k)", min_value=1, max_value=10, value=5)

# Apply custom SMOTE
with st.spinner("Applying Custom SMOTE algorithm..."):
    X_balanced, y_balanced = apply_custom_smote(X, y, k=k_neighbors)

with col2:
    st.subheader("3. After SMOTE (Balanced)")
    st.write(f"Total Samples: {len(X_balanced)}")
    st.write("Class Counts:", y_balanced.value_counts().to_dict())
    plot_class_distribution(y_balanced, "Class Distribution (After SMOTE)")
    
    # Train model after SMOTE
    acc_after, cm_after = train_and_evaluate(X_balanced, y_balanced)
    st.success(f"**Accuracy (Balanced):** {acc_after * 100:.2f}%")
    st.write("**Confusion Matrix:**")
    st.write(cm_after)

# --- 4. SIMPLE EXPLANATION SECTION ---
st.divider()
st.subheader("🧠 How Does Our Custom SMOTE Work?")
st.markdown("""
1. **Identify the Minority Class**: We find which class has fewer samples (e.g., fraudulent transactions or malignant tumors).
2. **Find Nearest Neighbors**: For a data point in the minority class, we look at its features and find its `k` closest neighbors using straight-line (Euclidean) distance.
3. **Pick a Neighbor**: We randomly select one of those closest neighbors.
4. **Create Synthetic Data**: We draw an imaginary line between our data point and the selected neighbor, and create a brand new, fake data point somewhere on that line!
5. **Repeat**: We keep doing this until the minority class has the same number of samples as the majority class.

**Why do we do this?** 
If a dataset is imbalanced (e.g., 90% dogs, 10% cats), a machine learning model might just guess "dog" every time and still get 90% accuracy. SMOTE helps the model learn about the "cats" by creating synthetic cat examples.
""")
