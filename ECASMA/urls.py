from django.urls import path
from .import views
app_name = 'ECASMA'
urlpatterns = [
    path('', views.index, name='index'),
    path('image_process/',views.uploadImageView,name='upload_data'),
]