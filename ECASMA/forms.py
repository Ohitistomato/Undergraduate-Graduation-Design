from django import forms
from .models import Data, MachineLearningModel


class ImageProcessForm(forms.ModelForm):
    # 新增两个字段并设定默认值SVM和SVR
    classification_model = forms.ModelChoiceField(
        queryset=MachineLearningModel.objects.filter(task_type=False),
        label="选择分类模型"
    )
    regression_model = forms.ModelChoiceField(
        queryset=MachineLearningModel.objects.filter(task_type=True),
        label="选择回归模型"
    )

    class Meta:
        model = Data
        fields = [
            'before_reaction_image',
            'after_reaction_image',
            'row_point_number',
            'column_point_number',
            'classification_model',
            'regression_model'
        ]
        widgets = {
            'row_point_number': forms.NumberInput(attrs={'min': 1, 'value': 2}),
            'column_point_number': forms.NumberInput(attrs={'min': 1, 'value': 4}),

        }
        labels = {
            'before_reaction_image': '反应前图像',
            'after_reaction_image': '反应后图像',
            'row_point_number': '点阵行数',
            'column_point_number': '点阵列数'
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 设置分类模型默认值为SVM
        try:
            svm = MachineLearningModel.objects.get(task_type=False, model_name='SVM')
            self.fields['classification_model'].initial = svm
        except MachineLearningModel.DoesNotExist:
            # 如果不存在SVM，则使用第一个分类模型（可选）
            svm = MachineLearningModel.objects.filter(task_type=False).first()
            if svm:
                self.fields['classification_model'].initial = svm

        # 设置回归模型默认值为SVR
        try:
            svr = MachineLearningModel.objects.get(task_type=True, model_name='SVR')
            self.fields['regression_model'].initial = svr
        except MachineLearningModel.DoesNotExist:
            # 如果不存在SVR，则使用第一个回归模型（可选）
            svr = MachineLearningModel.objects.filter(task_type=True).first()
            if svr:
                self.fields['regression_model'].initial = svr