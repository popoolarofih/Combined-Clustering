import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.datasets import make_blobs
import os

# Create models directory if it doesn't exist
MODEL_DIR = 'models'
os.makedirs(MODEL_DIR, exist_ok=True)

print("="*60)
print("TRAINING CLUSTERING MODELS")
print("="*60)

# Generate realistic sample student data
def generate_student_data(n_samples=500):
    """Generate sample student data with realistic patterns"""
    np.random.seed(42)
    
    # Create 3 distinct groups of students
    # Group 1: High achievers (30%)
    n_high = int(n_samples * 0.3)
    high_achievers = {
        'attendance_rate': np.random.uniform(0.85, 1.0, n_high),
        'engagement_score': np.random.uniform(75, 100, n_high),
        'assignment_completion': np.random.uniform(0.85, 1.0, n_high),
        'test_scores': np.random.uniform(75, 100, n_high),
        'gpa': np.random.uniform(3.3, 4.0, n_high)
    }
    
    # Group 2: Average students (50%)
    n_avg = int(n_samples * 0.5)
    average_students = {
        'attendance_rate': np.random.uniform(0.65, 0.85, n_avg),
        'engagement_score': np.random.uniform(50, 75, n_avg),
        'assignment_completion': np.random.uniform(0.65, 0.85, n_avg),
        'test_scores': np.random.uniform(60, 75, n_avg),
        'gpa': np.random.uniform(2.5, 3.3, n_avg)
    }
    
    # Group 3: At-risk students (20%)
    n_risk = n_samples - n_high - n_avg
    at_risk = {
        'attendance_rate': np.random.uniform(0.4, 0.65, n_risk),
        'engagement_score': np.random.uniform(20, 50, n_risk),
        'assignment_completion': np.random.uniform(0.4, 0.65, n_risk),
        'test_scores': np.random.uniform(40, 60, n_risk),
        'gpa': np.random.uniform(1.5, 2.5, n_risk)
    }
    
    # Combine all groups
    data = {}
    for key in high_achievers.keys():
        data[key] = np.concatenate([
            high_achievers[key],
            average_students[key],
            at_risk[key]
        ])
    
    return pd.DataFrame(data)

# Generate or load data
try:
    df = pd.read_csv('student_data.csv')
    print(f"\n✓ Loaded existing training data: {len(df)} samples")
except FileNotFoundError:
    df = generate_student_data(500)
    df.to_csv('sample_student_data.csv', index=False)
    print(f"\n✓ Generated sample training data: {len(df)} samples")
    print("  Saved to: sample_student_data.csv")

# Display data summary
print(f"\nData Summary:")
print(f"  Samples: {len(df)}")
print(f"  Features: {list(df.columns)}")
print(f"\nFeature Statistics:")
print(df.describe())

# Extract features
feature_columns = ['attendance_rate', 'engagement_score', 
                   'assignment_completion', 'test_scores', 'gpa']
X = df[feature_columns].values

print(f"\n{'='*60}")
print("TRAINING MODELS")
print(f"{'='*60}")

# 1. Train StandardScaler
print("\n[1/4] Training StandardScaler...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"      ✓ Scaler saved to models/scaler.pkl")
print(f"      Mean: {scaler.mean_}")
print(f"      Std: {scaler.scale_}")

# 2. Train PCA
print("\n[2/4] Training PCA...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
with open(os.path.join(MODEL_DIR, 'pca.pkl'), 'wb') as f:
    pickle.dump(pca, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"      ✓ PCA saved to models/pca.pkl")
print(f"      Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"      Total variance explained: {pca.explained_variance_ratio_.sum():.2%}")

# 3. Train KMeans
print("\n[3/4] Training KMeans...")
kmeans = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
kmeans_labels = kmeans.fit_predict(X_scaled)
with open(os.path.join(MODEL_DIR, 'kmeans.pkl'), 'wb') as f:
    pickle.dump(kmeans, f, protocol=pickle.HIGHEST_PROTOCOL)
print(f"      ✓ KMeans saved to models/kmeans.pkl")
print(f"      Number of clusters: 3")
print(f"      Inertia: {kmeans.inertia_:.2f}")
print(f"      Cluster distribution: {np.bincount(kmeans_labels)}")

# 4. Train DBSCAN
print("\n[4/4] Training DBSCAN...")
dbscan = DBSCAN(eps=0.5, min_samples=5)
dbscan_labels = dbscan.fit_predict(X_scaled)
with open(os.path.join(MODEL_DIR, 'dbscan.pkl'), 'wb') as f:
    pickle.dump(dbscan, f, protocol=pickle.HIGHEST_PROTOCOL)

n_clusters = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
n_noise = list(dbscan_labels).count(-1)
print(f"      ✓ DBSCAN saved to models/dbscan.pkl")
print(f"      Number of clusters: {n_clusters}")
print(f"      Noise points: {n_noise}")

# Verification
print(f"\n{'='*60}")
print("VERIFYING MODELS")
print(f"{'='*60}")

try:
    print("\nLoading models for verification...")
    
    with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'rb') as f:
        test_scaler = pickle.load(f)
    print("  ✓ Scaler loaded successfully")
    
    with open(os.path.join(MODEL_DIR, 'pca.pkl'), 'rb') as f:
        test_pca = pickle.load(f)
    print("  ✓ PCA loaded successfully")
    
    with open(os.path.join(MODEL_DIR, 'kmeans.pkl'), 'rb') as f:
        test_kmeans = pickle.load(f)
    print("  ✓ KMeans loaded successfully")
    
    with open(os.path.join(MODEL_DIR, 'dbscan.pkl'), 'rb') as f:
        test_dbscan = pickle.load(f)
    print("  ✓ DBSCAN loaded successfully")
    
    # Test prediction on a sample
    print("\nTesting prediction on sample data...")
    test_sample = X[:1]
    test_sample_scaled = test_scaler.transform(test_sample)
    kmeans_pred = test_kmeans.predict(test_sample_scaled)
    print(f"  ✓ KMeans prediction: Cluster {kmeans_pred[0]}")
    
    print(f"\n{'='*60}")
    print("✓ ALL MODELS TRAINED AND VERIFIED SUCCESSFULLY!")
    print(f"{'='*60}")
    
except Exception as e:
    print(f"\n✗ Error during verification: {e}")
    print("  Please check the models directory and try again.")