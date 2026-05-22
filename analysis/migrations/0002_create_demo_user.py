from django.conf import settings
from django.contrib.auth.hashers import make_password
from django.db import migrations


def create_demo_user(apps, schema_editor):
    User = apps.get_model('auth', 'User')
    User.objects.update_or_create(
        username='admin',
        defaults={
            'email': 'admin@example.com',
            'password': make_password('admin123'),
            'is_staff': True,
            'is_superuser': True,
            'is_active': True,
        },
    )


def remove_demo_user(apps, schema_editor):
    User = apps.get_model('auth', 'User')
    User.objects.filter(username='admin').delete()


class Migration(migrations.Migration):

    dependencies = [
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
        ('analysis', '0001_initial'),
    ]

    operations = [
        migrations.RunPython(create_demo_user, remove_demo_user),
    ]
