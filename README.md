# IBS EduAnalytics — Django ML Project
## Teacher-Student Inter-Brain Synchrony in Remote Education

### Setup & Run

```bash
pip install django pandas numpy scikit-learn joblib matplotlib seaborn
python manage.py migrate
python manage.py runserver
```

### Login
- URL: http://127.0.0.1:8000/login/
- Username: admin | Password: admin123

### Pre-train all models (optional)
```bash
python manage.py shell
>>> from analysis.ml_engine import train_model, ALGORITHMS
>>> from analysis.models import MLModel
>>> for algo in ALGORITHMS:
...     m = train_model(algo)
...     MLModel.objects.update_or_create(algorithm=algo, defaults={'name': f'{algo} Model', 'accuracy': m['accuracy'], 'precision': m['precision'], 'recall': m['recall'], 'f1_score': m['f1_score'], 'mse': m['mse'], 'r2_score': m['r2_score'], 'model_file': m['model_path'], 'is_active': True})
```

### Features
- Dashboard: Stats overview, IBS metrics, model summary
- Dataset: Browse 5,000 session records
- Visualizations: Pie, bar, line charts (6+ charts)
- Train Models: Random Forest, Decision Tree, Linear Regression, Gradient Boosting
- Model Results: Accuracy, Precision, Recall, F1-Score, Confusion Matrix, Scatter plot
- Compare Models: Bar, line, radar chart comparisons
- Predict: Input IBS/BS features → predict learning outcome score

### Dataset
File: teacher_student_interbrain_dataset_5000.csv
Columns: participant_id, session_id, age, gender, remote_condition,
         fp_pfc_sync_score, ofc_sync_score, eye_movement_sync,
         learning_outcome_score, rapport_score, attention_score,
         session_duration_minutes, vocabulary_words_learned,
         teacher_engagement_score, student_feedback, session_timestamp

### ML Details
- Target: learning_outcome_score (regression → classified as Low/Medium/High)
- Features: 7 IBS/behavioral features
- Train/Test Split: 80/20
- Metrics: Accuracy, Precision, Recall, F1 (weighted, 3-class), MSE, RMSE, MAE, R²
