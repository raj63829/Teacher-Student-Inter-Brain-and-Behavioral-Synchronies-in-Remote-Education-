"""
Management command: auto_train
Trains all 4 ML algorithms and saves results to DB.
Usage: python manage.py auto_train
"""
import os
import django
from django.core.management.base import BaseCommand
from analysis.ml_engine import ALGORITHMS, train_model
from analysis.models import MLModel


class Command(BaseCommand):
    help = 'Auto-train all ML algorithms and save results to the database.'

    def handle(self, *args, **options):
        self.stdout.write(self.style.MIGRATE_HEADING('\n=== IBS EduAnalytics — Auto Training All Models ===\n'))

        algo_names = list(ALGORITHMS.keys())
        success_count = 0

        for algo_name in algo_names:
            self.stdout.write(f'  Training: {algo_name} ... ', ending='')
            try:
                metrics = train_model(algo_name)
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
                status = 'CREATED' if created else 'UPDATED'
                self.stdout.write(
                    self.style.SUCCESS(
                        f'[{status}] Acc={metrics["accuracy"]}%  F1={metrics["f1_score"]}%  R2={metrics["r2_score"]}%'
                    )
                )
                success_count += 1
            except Exception as e:
                self.stdout.write(self.style.ERROR(f'[FAILED] {str(e)}'))

        self.stdout.write('')
        if success_count == len(algo_names):
            self.stdout.write(self.style.SUCCESS(
                f'All {success_count} models trained successfully! '
                'Visit /dashboard/ to see results.'
            ))
        else:
            self.stdout.write(self.style.WARNING(
                f'{success_count}/{len(algo_names)} models trained. Check errors above.'
            ))
