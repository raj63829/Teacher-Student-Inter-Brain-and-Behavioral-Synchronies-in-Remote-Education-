from django.urls import path
from . import views

urlpatterns = [
    path('', views.redirect_home, name='home'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('dataset/', views.dataset_view, name='dataset'),
    path('train/', views.train_model_view, name='train_model'),
    path('model-results/<str:algo>/', views.model_results, name='model_results'),
    path('compare/', views.compare_models, name='compare_models'),
    path('predict/', views.predict_view, name='predict'),
    path('visualize/', views.visualize_view, name='visualize'),
    path('about/', views.about_view, name='about'),
    path('api/chart-data/', views.api_chart_data, name='api_chart_data'),
]
