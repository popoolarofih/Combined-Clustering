# Student Performance Clustering Web Application

A brutalist-designed educational analytics platform using K-Means++, DBSCAN, and hybrid clustering approaches to identify student performance patterns and intervention opportunities.

## Features

- **K-Means++ Clustering**: Identifies 2 main student clusters (High Performers vs At-Risk)
- **Real-time Analysis**: Predict cluster membership for individual students
- **Risk Assessment**: Automated risk scoring based on behavioral and academic metrics
- **Brutalist Design**: Bold, functional UI using Poppins font and stark contrasts
- **Educational Insights**: Data-driven recommendations for targeted interventions

## Technology Stack

- **Backend**: Flask (Python)
- **Frontend**: Bootstrap 5, Custom CSS
- **ML Libraries**: scikit-learn, pandas, numpy
- **Design**: Brutalist architecture with Poppins font

## Installation

### Prerequisites

- Python 3.8+
- pip package manager

### Setup Steps

1. **Clone or download the project files**

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train and save models** (if not already present)
   
   Run the original clustering script to generate:
   - `models/scaler.pkl`
   - `models/pca.pkl`
   - `models/kmeans_model.pkl`
   
   Or place your pre-trained models in the `models/` directory.

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Access the application**
   
   Open your browser and navigate to: `http://localhost:5000`

## Project Structure

```
student-clustering-app/
│
├── app.py                      # Main Flask application
├── requirements.txt            # Python dependencies
├── README.md                   # This file
│
├── models/                     # ML models directory
│   ├── scaler.pkl             # StandardScaler object
│   ├── pca.pkl                # PCA object
│   └── kmeans_model.pkl       # Trained K-Means++ model
│
├── templates/                  # HTML templates
│   ├── index.html             # Home page
│   ├── analyze.html           # Analysis page
│   └── about.html             # Methodology page
│
└── static/                     # Static assets
    ├── css/
    │   └── style.css          # Brutalist design styles
    └── js/
        └── (future JS files)
```

## Usage

### Analyzing a Student

1. Navigate to the **Analyze** page
2. Fill in the student's information:
   - Demographics (school, sex, address, family)
   - Academic metrics (absences, study time, failures)
   - Health & lifestyle (alcohol consumption, health status)
   - Grades (G1, G2, G3 on 0-20 scale)
3. Click **"Analyze Student"**
4. View results including:
   - Cluster assignment
   - Risk assessment score
   - Personalized recommendations

### Understanding Results

**Cluster 0 - High Performers:**
- Average grades: ~13/20
- Lower risk behaviors
- Recommendations: Enrichment, leadership opportunities

**Cluster 1 - At-Risk Students:**
- Average grades: ~7-8/20
- Higher risk factors
- Recommendations: Tutoring, counseling, attendance tracking

## Model Performance

| Metric | K-Means++ | Hybrid |
|--------|-----------|---------|
| Silhouette Score | 0.1313 | 0.0220 |
| Davies-Bouldin Index | 2.4642 | 1.7172 |
| Calinski-Harabasz Index | 61.70 | 6.11 |
| Clusters | 2 | 7 |

## Dataset

Based on the UCI Student Performance Dataset:
- 395 student records
- 33 features (17 categorical, 11 numerical)
- Portuguese secondary school students
- Math course performance

**Citation:** P. Cortez and A. Silva. Using Data Mining to Predict Secondary School Student Performance. FUBUTEC 2008.

## Design Philosophy

The application uses **brutalist design** principles:
- Raw, functional aesthetics
- High contrast (black/white/yellow/red)
- Bold typography (Poppins font, all weights)
- Thick borders and sharp edges
- No rounded corners or gradients
- Prominent shadows for depth
- Grid-based layouts

## API Endpoints

### `POST /predict`
Predict cluster for a single student.

**Request Body:**
```json
{
  "school": "GP",
  "sex": "F",
  "address": "U",
  "absences": 5,
  "studytime": 2,
  "failures": 0,
  "G1": 12,
  "G2": 13,
  "G3": 13,
  ...
}
```

**Response:**
```json
{
  "success": true,
  "cluster": 0,
  "cluster_name": "High Performers",
  "risk_score": 25.3,
  "characteristics": [...],
  "recommendations": [...]
}
```

## Future Enhancements

- [ ] Batch CSV upload for multiple students
- [ ] Data visualization dashboard
- [ ] Export reports (PDF/Excel)
- [ ] User authentication
- [ ] Historical tracking
- [ ] Hybrid clustering visualization
- [ ] Real-time model retraining

## License

Educational use only. Dataset credit: UCI Machine Learning Repository.

## Authors

Built on research by P. Cortez and A. Silva (2008).
Web application implementation: 2026.

## Support

For issues or questions, please refer to the About page for methodology details or check the UCI dataset documentation.
