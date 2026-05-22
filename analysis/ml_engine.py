import pandas as pd
import numpy as np
import json
import base64
import io
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

DATASET_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)),
                             'teacher_student_interbrain_dataset_5000.csv')
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'ml_models')
os.makedirs(MODELS_DIR, exist_ok=True)

FEATURE_COLS = [
    'fp_pfc_sync_score', 'ofc_sync_score', 'eye_movement_sync',
    'attention_score', 'teacher_engagement_score',
    'session_duration_minutes', 'vocabulary_words_learned'
]
TARGET_COL = 'learning_outcome_score'

# For classification, bin learning_outcome_score into 3 classes
def get_class_label(score):
    if score < 65:
        return 0  # Low
    elif score < 80:
        return 1  # Medium
    else:
        return 2  # High


def load_data():
    df = pd.read_csv(DATASET_PATH)
    df['remote_condition_enc'] = (df['remote_condition'] == 'webcam').astype(int)
    df['gender_enc'] = LabelEncoder().fit_transform(df['gender'])
    df['learning_class'] = df[TARGET_COL].apply(get_class_label)
    return df


def get_dataset_stats():
    df = load_data()
    class_dist = {
        'Low (<65)': int((df['learning_class'] == 0).sum()),
        'Medium (65-80)': int((df['learning_class'] == 1).sum()),
        'High (>80)': int((df['learning_class'] == 2).sum()),
    }
    stats = {
        'total_records': len(df),
        'webcam_count': int((df['remote_condition'] == 'webcam').sum()),
        'voice_count': int((df['remote_condition'] == 'voice').sum()),
        'avg_learning_score': round(df['learning_outcome_score'].mean(), 2),
        'avg_rapport_score': round(df['rapport_score'].mean(), 2),
        'avg_ibs_fp_pfc': round(df['fp_pfc_sync_score'].mean(), 4),
        'avg_ibs_ofc': round(df['ofc_sync_score'].mean(), 4),
        'avg_eye_sync': round(df['eye_movement_sync'].mean(), 4),
        'avg_attention': round(df['attention_score'].mean(), 2),
        'avg_attention_norm': round(df['attention_score'].mean() / 100, 4),
        'avg_teacher_engagement_norm': round(df['teacher_engagement_score'].mean() / 10, 4),
        'gender_dist': df['gender'].value_counts().to_dict(),
        'condition_dist': df['remote_condition'].value_counts().to_dict(),
        'class_dist': class_dist,
        'class_dist_values': list(class_dist.values()),
    }
    return stats


ALGORITHMS = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Decision Tree': DecisionTreeRegressor(max_depth=8, random_state=42),
    'Linear Regression': LinearRegression(),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
}


def train_model(algo_name):
    df = load_data()
    X = df[FEATURE_COLS].values
    y_reg = df[TARGET_COL].values
    y_cls = df['learning_class'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test, yc_train, yc_test = train_test_split(
        X_scaled, y_reg, y_cls, test_size=0.2, random_state=42
    )

    model = ALGORITHMS[algo_name]
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_pred_cls = np.array([get_class_label(s) for s in y_pred])

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    acc = accuracy_score(yc_test, y_pred_cls)
    prec = precision_score(yc_test, y_pred_cls, average='weighted', zero_division=0)
    rec = recall_score(yc_test, y_pred_cls, average='weighted', zero_division=0)
    f1 = f1_score(yc_test, y_pred_cls, average='weighted', zero_division=0)
    cm = confusion_matrix(yc_test, y_pred_cls)

    model_path = os.path.join(MODELS_DIR, f"{algo_name.replace(' ', '_')}.pkl")
    scaler_path = os.path.join(MODELS_DIR, f"{algo_name.replace(' ', '_')}_scaler.pkl")
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    cm_img = plot_confusion_matrix(cm, algo_name)
    scatter_img = plot_actual_vs_predicted(y_test, y_pred, algo_name)

    metrics = {
        'algo_name': algo_name,
        'accuracy': round(acc * 100, 2),
        'precision': round(prec * 100, 2),
        'recall': round(rec * 100, 2),
        'f1_score': round(f1 * 100, 2),
        'mse': round(mse, 4),
        'rmse': round(rmse, 4),
        'mae': round(mae, 4),
        'r2_score': round(r2 * 100, 2),
        'confusion_matrix': cm.tolist(),
        'cm_image': cm_img,
        'scatter_image': scatter_img,
        'model_path': model_path,
    }
    return metrics


def predict_learning_outcome(algo_name, features_dict):
    model_path = os.path.join(MODELS_DIR, f"{algo_name.replace(' ', '_')}.pkl")
    scaler_path = os.path.join(MODELS_DIR, f"{algo_name.replace(' ', '_')}_scaler.pkl")
    if not os.path.exists(model_path):
        return None
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    X = np.array([[features_dict[f] for f in FEATURE_COLS]])
    X_scaled = scaler.transform(X)
    pred = model.predict(X_scaled)[0]
    label = ['Low', 'Medium', 'High'][get_class_label(pred)]
    return {'score': round(pred, 2), 'class': label}


def plot_confusion_matrix(cm, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')
    labels = ['Low', 'Medium', 'High']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels, ax=ax,
                linewidths=0.5, linecolor='#334155')
    ax.set_xlabel('Predicted', color='white', fontsize=11)
    ax.set_ylabel('Actual', color='white', fontsize=11)
    ax.set_title(f'Confusion Matrix — {title}', color='white', fontsize=13, pad=12)
    ax.tick_params(colors='white')
    plt.setp(ax.get_xticklabels(), color='white')
    plt.setp(ax.get_yticklabels(), color='white')
    plt.tight_layout()
    return fig_to_base64(fig)


def plot_actual_vs_predicted(y_test, y_pred, title):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')
    ax.scatter(y_test, y_pred, alpha=0.4, color='#38bdf8', s=15, label='Predictions')
    mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.5, label='Perfect Fit')
    ax.set_xlabel('Actual Score', color='white')
    ax.set_ylabel('Predicted Score', color='white')
    ax.set_title(f'Actual vs Predicted — {title}', color='white', fontsize=12, pad=10)
    ax.legend(facecolor='#1e293b', labelcolor='white')
    ax.tick_params(colors='white')
    ax.spines['bottom'].set_color('#475569')
    ax.spines['left'].set_color('#475569')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    return fig_to_base64(fig)


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    img_b64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return img_b64


def get_all_models_comparison():
    results = []
    for algo_name in ALGORITHMS:
        model_path = os.path.join(MODELS_DIR, f"{algo_name.replace(' ', '_')}.pkl")
        if os.path.exists(model_path):
            from analysis.models import MLModel
            try:
                m = MLModel.objects.get(algorithm=algo_name)
                results.append({
                    'name': algo_name,
                    'accuracy': m.accuracy,
                    'precision': m.precision,
                    'recall': m.recall,
                    'f1_score': m.f1_score,
                    'r2_score': m.r2_score,
                })
            except MLModel.DoesNotExist:
                pass
    return results


def get_chart_data():
    df = load_data()
    stats = get_dataset_stats()

    webcam_df = df[df['remote_condition'] == 'webcam']
    voice_df = df[df['remote_condition'] == 'voice']

    ibs_comparison = {
        'labels': ['FP-PFC Sync', 'OFC Sync', 'Eye Movement Sync'],
        'webcam': [
            round(webcam_df['fp_pfc_sync_score'].mean(), 4),
            round(webcam_df['ofc_sync_score'].mean(), 4),
            round(webcam_df['eye_movement_sync'].mean(), 4),
        ],
        'voice': [
            round(voice_df['fp_pfc_sync_score'].mean(), 4),
            round(voice_df['ofc_sync_score'].mean(), 4),
            round(voice_df['eye_movement_sync'].mean(), 4),
        ]
    }

    # Learning score by age group
    df['age_group'] = pd.cut(df['age'], bins=[17, 22, 27, 35], labels=['18-22', '23-27', '28-35'])
    age_learning = df.groupby('age_group', observed=True)['learning_outcome_score'].mean().round(2)

    # Attention vs Learning scatter bins
    attention_bins = pd.cut(df['attention_score'], bins=5)
    attn_learning = df.groupby(attention_bins, observed=True)['learning_outcome_score'].mean().round(2)

    return {
        'gender_dist': stats['gender_dist'],
        'condition_dist': stats['condition_dist'],
        'class_dist': stats['class_dist'],
        'ibs_comparison': ibs_comparison,
        'age_learning': {
            'labels': list(age_learning.index.astype(str)),
            'values': list(age_learning.values),
        },
        'attn_learning': {
            'labels': [str(i) for i in attn_learning.index],
            'values': list(attn_learning.values),
        },
        'avg_scores': {
            'FP-PFC Sync': stats['avg_ibs_fp_pfc'],
            'OFC Sync': stats['avg_ibs_ofc'],
            'Eye Sync': stats['avg_eye_sync'],
            'Attention': round(stats['avg_attention'] / 100, 4),
            'Engagement': round(df['teacher_engagement_score'].mean() / 10, 4),
        }
    }
