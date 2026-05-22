import json
from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.contrib import messages
from .ml_engine import (
    get_dataset_stats, train_model, predict_learning_outcome,
    get_all_models_comparison, get_chart_data, FEATURE_COLS, ALGORITHMS
)
from .models import MLModel, StudentSession


def redirect_home(request):
    if request.user.is_authenticated:
        return redirect('dashboard')
    return redirect('login')


@login_required
def dashboard(request):
    stats = get_dataset_stats()
    trained_models = MLModel.objects.all().order_by('-trained_at')
    return render(request, 'dashboard.html', {
        'stats': stats,
        'trained_models': trained_models,
        'page': 'dashboard'
    })


@login_required
def dataset_view(request):
    stats = get_dataset_stats()
    # Load sample rows
    import pandas as pd, os
    csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'teacher_student_interbrain_dataset_5000.csv')
    df = pd.read_csv(csv_path, nrows=50)
    sample_records = df.to_dict('records')
    return render(request, 'dataset.html', {
        'stats': stats,
        'sample_records': sample_records,
        'page': 'dataset'
    })


@login_required
def train_model_view(request):
    algorithms = list(ALGORITHMS.keys())
    trained_models = MLModel.objects.all()
    trained_names = [m.algorithm for m in trained_models]

    if request.method == 'POST':
        algo_name = request.POST.get('algorithm')
        if algo_name not in ALGORITHMS:
            messages.error(request, 'Invalid algorithm selected.')
            return redirect('train_model')

        try:
            metrics = train_model(algo_name)
            # Save or update in DB
            obj, created = MLModel.objects.update_or_create(
                algorithm=algo_name,
                defaults={
                    'name': f'{algo_name} Model',
                    'accuracy': metrics['accuracy'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'f1_score': metrics['f1_score'],
                    'mse': metrics['mse'],
                    'r2_score': metrics['r2_score'],
                    'model_file': metrics['model_path'],
                    'is_active': True,
                }
            )
            request.session[f'metrics_{algo_name}'] = metrics
            messages.success(request, f'[OK] {algo_name} trained successfully! Accuracy: {metrics["accuracy"]}%')
            return redirect('model_results', algo=algo_name.replace(' ', '_'))
        except Exception as e:
            messages.error(request, f'Training failed: {str(e)}')
            return redirect('train_model')

    return render(request, 'train.html', {
        'algorithms': algorithms,
        'trained_names': trained_names,
        'page': 'train'
    })


@login_required
def model_results(request, algo):
    algo_name = algo.replace('_', ' ')
    metrics = request.session.get(f'metrics_{algo_name}')

    if not metrics:
        # Try loading from DB
        try:
            m = MLModel.objects.get(algorithm=algo_name)
            metrics = {
                'algo_name': algo_name,
                'accuracy': m.accuracy,
                'precision': m.precision,
                'recall': m.recall,
                'f1_score': m.f1_score,
                'mse': m.mse,
                'r2_score': m.r2_score,
                'cm_image': None,
                'scatter_image': None,
            }
        except MLModel.DoesNotExist:
            messages.error(request, 'Model not found. Please train it first.')
            return redirect('train_model')

    return render(request, 'model_results.html', {
        'metrics': metrics,
        'page': 'train'
    })


@login_required
def compare_models(request):
    comparison = get_all_models_comparison()
    trained_models = MLModel.objects.all().order_by('-accuracy')
    return render(request, 'compare.html', {
        'comparison': json.dumps(comparison),
        'trained_models': trained_models,
        'page': 'compare'
    })


@login_required
def predict_view(request):
    algorithms = [m.algorithm for m in MLModel.objects.all()]
    result = None

    if request.method == 'POST':
        algo_name = request.POST.get('algorithm')
        try:
            features = {
                'fp_pfc_sync_score': float(request.POST.get('fp_pfc', 0.5)),
                'ofc_sync_score': float(request.POST.get('ofc', 0.5)),
                'eye_movement_sync': float(request.POST.get('eye', 0.5)),
                'attention_score': float(request.POST.get('attention', 75)),
                'teacher_engagement_score': float(request.POST.get('engagement', 7)),
                'session_duration_minutes': float(request.POST.get('duration', 60)),
                'vocabulary_words_learned': float(request.POST.get('vocab', 20)),
            }
            result = predict_learning_outcome(algo_name, features)
            result['algo'] = algo_name
            result['features'] = features
        except Exception as e:
            messages.error(request, f'Prediction error: {str(e)}')

    return render(request, 'predict.html', {
        'algorithms': algorithms,
        'result': result,
        'page': 'predict'
    })


@login_required
def visualize_view(request):
    chart_data = get_chart_data()
    return render(request, 'visualize.html', {
        'chart_data': json.dumps(chart_data),
        'page': 'visualize'
    })


@login_required
def api_chart_data(request):
    return JsonResponse(get_chart_data())


@login_required
def about_view(request):
    return render(request, 'about.html', {'page': 'about'})
