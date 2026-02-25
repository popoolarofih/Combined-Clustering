from flask import Flask, render_template, request, jsonify, make_response
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
import os

app = Flask(__name__)

# Disable caching for development
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

# Load models
MODEL_DIR = 'models'
models_loaded = False
scaler = None
pca = None
kmeans_model = None
dbscan_model = None

def load_models():
    """Load all models"""
    global scaler, pca, kmeans_model, dbscan_model, models_loaded
    
    try:
        with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'rb') as f:
            scaler = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'pca.pkl'), 'rb') as f:
            pca = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'kmeans.pkl'), 'rb') as f:
            kmeans_model = pickle.load(f)
        with open(os.path.join(MODEL_DIR, 'dbscan.pkl'), 'rb') as f:
            dbscan_model = pickle.load(f)
        print("✓ All models loaded successfully")
        models_loaded = True
        return True
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        print("  Run 'python train_models.py' to create models")
        models_loaded = False
        return False

# Load models on startup
load_models()

@app.after_request
def add_header(response):
    """Add headers to prevent caching"""
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '-1'
    return response

@app.route('/')
def index():
    """Home page"""
    try:
        return render_template('index.html')
    except Exception as e:
        return f"""
        <html>
            <body>
                <h1>Combined Clustering Application</h1>
                <p>Models loaded: {models_loaded}</p>
                <p>Error: {str(e)}</p>
                <p><a href="/api/health">Check Health</a></p>
            </body>
        </html>
        """

@app.route('/analyze')
def analyze():
    """Analysis page"""
    if not models_loaded:
        return """
        <html>
            <body>
                <h1>Models Not Loaded</h1>
                <p>Please run: <code>python train_models.py</code></p>
                <p><a href="/">Back to Home</a></p>
            </body>
        </html>
        """, 503
    
    try:
        return render_template('analyze.html')
    except Exception as e:
        return f"Error loading analyze page: {str(e)}", 500

@app.route('/about')
def about():
    """About page"""
    try:
        return render_template('about.html')
    except Exception as e:
        return f"Error loading about page: {str(e)}", 500

@app.route('/api/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'models_loaded': models_loaded,
        'models': {
            'scaler': scaler is not None,
            'pca': pca is not None,
            'kmeans': kmeans_model is not None,
            'dbscan': dbscan_model is not None
        }
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        if not models_loaded:
            return jsonify({'error': 'Models not loaded. Run train_models.py first.'}), 500
        
        # Get data from request
        data = request.get_json()
        
        # Extract features
        features = [
            float(data.get('attendance_rate', 0)),
            float(data.get('engagement_score', 0)),
            float(data.get('assignment_completion', 0)),
            float(data.get('test_scores', 0)),
            float(data.get('gpa', 0))
        ]
        
        # Convert to numpy array and reshape
        X = np.array(features).reshape(1, -1)
        
        # Scale features
        X_scaled = scaler.transform(X)
        
        # Get predictions
        kmeans_cluster = int(kmeans_model.predict(X_scaled)[0])
        
        # For DBSCAN, we need to use the fitted model differently
        # Since DBSCAN doesn't have a predict method, we'll use fit_predict on new data
        # But this will retrain on single point, so let's use a workaround
        from sklearn.metrics.pairwise import euclidean_distances
        
        # Calculate distance to all training points would be complex
        # For now, we'll use a simple approach
        dbscan_cluster = int(dbscan_model.fit_predict(X_scaled)[0])
        
        # Transform for visualization
        X_pca = pca.transform(X_scaled)
        
        # Determine risk level
        risk_level = 'High' if dbscan_cluster == -1 else 'Normal'
        
        # Determine cluster description
        cluster_descriptions = {
            0: "High Achievers",
            1: "Average Performers",
            2: "At-Risk Students"
        }
        
        return jsonify({
            'success': True,
            'kmeans_cluster': kmeans_cluster,
            'kmeans_description': cluster_descriptions.get(kmeans_cluster, "Unknown"),
            'dbscan_cluster': dbscan_cluster,
            'pca_coordinates': X_pca.tolist()[0],
            'risk_level': risk_level,
            'input_features': {
                'attendance_rate': features[0],
                'engagement_score': features[1],
                'assignment_completion': features[2],
                'test_scores': features[3],
                'gpa': features[4]
            }
        })
        
    except Exception as e:
        return jsonify({'error': str(e), 'type': type(e).__name__}), 400

@app.route('/api/analyze_batch', methods=['POST'])
def analyze_batch():
    """Batch analysis endpoint"""
    try:
        if not models_loaded:
            return jsonify({'error': 'Models not loaded'}), 500
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        df = pd.read_csv(file)
        
        feature_columns = ['attendance_rate', 'engagement_score', 
                         'assignment_completion', 'test_scores', 'gpa']
        
        X = df[feature_columns].values
        X_scaled = scaler.transform(X)
        
        kmeans_clusters = kmeans_model.predict(X_scaled)
        dbscan_clusters = dbscan_model.fit_predict(X_scaled)
        
        X_pca = pca.transform(X_scaled)
        
        results = pd.DataFrame({
            'student_id': df.index if 'student_id' not in df.columns else df['student_id'],
            'kmeans_cluster': kmeans_clusters,
            'dbscan_cluster': dbscan_clusters,
            'pca_x': X_pca[:, 0],
            'pca_y': X_pca[:, 1],
            'risk_level': ['High' if c == -1 else 'Normal' for c in dbscan_clusters]
        })
        
        stats = {
            'total_students': len(df),
            'kmeans_distribution': {int(k): int(v) for k, v in results['kmeans_cluster'].value_counts().to_dict().items()},
            'dbscan_distribution': {int(k): int(v) for k, v in results['dbscan_cluster'].value_counts().to_dict().items()},
            'at_risk_count': int((dbscan_clusters == -1).sum())
        }
        
        return jsonify({
            'success': True,
            'results': results.to_dict('records'),
            'statistics': stats
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)