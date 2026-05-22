from django.db import models

class StudentSession(models.Model):
    participant_id = models.CharField(max_length=20)
    session_id = models.CharField(max_length=20)
    age = models.IntegerField()
    gender = models.CharField(max_length=10)
    remote_condition = models.CharField(max_length=20)
    fp_pfc_sync_score = models.FloatField()
    ofc_sync_score = models.FloatField()
    eye_movement_sync = models.FloatField()
    learning_outcome_score = models.FloatField()
    rapport_score = models.FloatField()
    attention_score = models.FloatField()
    session_duration_minutes = models.IntegerField()
    vocabulary_words_learned = models.IntegerField()
    teacher_engagement_score = models.FloatField()
    student_feedback = models.TextField()
    session_timestamp = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['-session_timestamp']

    def __str__(self):
        return f"{self.participant_id} - {self.session_id}"


class MLModel(models.Model):
    name = models.CharField(max_length=100)
    algorithm = models.CharField(max_length=100)
    accuracy = models.FloatField(default=0)
    precision = models.FloatField(default=0)
    recall = models.FloatField(default=0)
    f1_score = models.FloatField(default=0)
    mse = models.FloatField(default=0)
    r2_score = models.FloatField(default=0)
    trained_at = models.DateTimeField(auto_now=True)
    model_file = models.CharField(max_length=255, blank=True)
    is_active = models.BooleanField(default=False)

    def __str__(self):
        return f"{self.name} ({self.algorithm})"
