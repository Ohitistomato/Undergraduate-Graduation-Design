from django.contrib import admin
from django.utils.html import format_html
from . import VOCs_type_list
from .models import Data, PointValue, MachineLearningModel, ClassificationPrediction, RegressionPrediction
from django import forms
from django.core.exceptions import ValidationError

# 定义一个 inline，用于在 Data 的编辑页面中显示所有对应的 PointValue 数据
class PointValueInline(admin.TabularInline):
    model = PointValue
    # 显示所有字段，每一列对应一个字段
    fields = (
        'x', 'y',
        'R_before', 'G_before', 'B_before',
        'R_after', 'G_after', 'B_after',
        'R_diff', 'G_diff', 'B_diff',
        'Euclidean'
    )
    # 不显示多余的空白行
    extra = 0
    # 如果数据抽取后不再需要修改，可以设置为只读
    readonly_fields = fields


class DataAdmin(admin.ModelAdmin):
    # 在列表页中显示上传时间以及图像预览
    list_display = ('id', 'upload_time', 'before_reaction_image_preview', 'after_reaction_image_preview')
    readonly_fields = ('upload_time',)
    # 在编辑详情页中显示如下内联表格，以展示同一 Data 下的所有 PointValue 数据
    inlines = [PointValueInline]

    def before_reaction_image_preview(self, obj):
        if obj.before_reaction_image:
            return format_html(
                '<img src="{}" style="max-width:400px; max-height:300px;" />',
                obj.before_reaction_image.url
            )
        return "无图片"

    before_reaction_image_preview.short_description = '前反应图像'

    def after_reaction_image_preview(self, obj):
        if obj.after_reaction_image:
            return format_html(
                '<img src="{}" style="max-width:400px; max-height:300px;" />',
                obj.after_reaction_image.url
            )
        return "无图片"

    after_reaction_image_preview.short_description = '后反应图像'

    def delete_queryset(self, request, queryset):
        for obj in queryset:
            # 删除本地保存的图像文件
            if obj.before_reaction_image:
                obj.before_reaction_image.delete(save=False)
            if obj.after_reaction_image:
                obj.after_reaction_image.delete(save=False)
            # 删除所有以该数据为外键的 PointValue
            obj.point_values.all().delete()
            # 删除所有以该数据为外键的 ClassificationPrediction
            obj.predictions.all().delete()
            # 删除所有以该数据为外键的 RegressionPrediction
            obj.regression_predictions.all().delete()
        # 删除数据条目本身
        queryset.delete()

    def changelist_view(self, request, extra_context=None):
        extra_context = extra_context or {}
        extra_context['title'] = '查看样本及提取的数据，点击对应ID可以查看提取结果'
        extra_context['description'] = '此页面用于管理分类任务模型的预测结果，包括输入样本、使用的模型及预测的 VOCs 种类。'
        return super().changelist_view(request, extra_context=extra_context)

admin.site.register(Data, DataAdmin)

class MachineLearningModelForm(forms.ModelForm):
    class Meta:
        model = MachineLearningModel
        fields = '__all__'
        help_texts = {
            'task_type': '勾选时表明为回归任务模型，不勾选表示为分类任务模型',
            'model_file': '已保存的机器学习模型文件，必须为".joblib"格式',
        }

    def clean_model_file(self):
        """验证模型文件后缀是否为.joblib"""
        uploaded_file = self.cleaned_data.get('model_file')

        if uploaded_file:
            # 获取文件名并转换为小写
            file_name = uploaded_file.name.lower()

            # 检查文件后缀
            if not file_name.endswith('.joblib'):
                raise ValidationError(
                    '只支持 ".joblib" 格式的模型文件。请上传正确的文件类型。'
                )

        return uploaded_file

# 对 MachineLearningModel 建立管理页面，页面中显示模型名称、模型文件、描述及任务类型
@admin.register(MachineLearningModel)
class MachineLearningModelAdmin(admin.ModelAdmin):
    form = MachineLearningModelForm
    list_display = ('model_name', 'description', 'task_type_display', 'download_model_file')
    # 将每条样本上task_type显示为 "回归" 或 "分类"
    def task_type_display(self, obj):
        return "回归" if obj.task_type else "分类"
    task_type_display.short_description = '模型任务'
    def download_model_file(self, obj):
        if obj.model_file:
            return format_html(
                '<a href="{}" download>下载模型</a>',
                obj.model_file.url
            )
        return "无模型文件"
    download_model_file.short_description = '下载'



# 对 ClassificationPrediction 建立管理页面，显示输入样本、使用的模型及分类预测结果
@admin.register(ClassificationPrediction)
class ClassificationPredictionAdmin(admin.ModelAdmin):
    list_display = ('models', 'input_values', 'VOCs_type_zh', 'prediction_time')

    def VOCs_type_zh(self, obj):
        if obj.VOCs_type == -1:
            return "None"
        else:
            return VOCs_type_list[obj.VOCs_type]
    VOCs_type_zh.short_description = 'VOCs种类'

    def input_values(self, obj):
        return format_html(
            '<a href="/admin/ECASMA/data/{}/">{}</a>',
            obj.input_value.id, obj.input_value.id
        )
    input_values.short_description = '输入样本ID'

    def models(self, obj):
        return format_html(
            '<a href="/admin/ECASMA/machinelearningmodel/{}/">{}</a>',
            obj.model.id, obj.model.model_name
        )

    def changelist_view(self, request, extra_context=None):
        extra_context = extra_context or {}
        extra_context['title'] = '分类预测结果管理页面，点击对应models查看所用模型，点击输入样本ID查看样本数据'
        extra_context['description'] = '此页面用于管理分类任务模型的预测结果，包括输入样本、使用的模型及预测的 VOCs 种类。'
        return super().changelist_view(request, extra_context=extra_context)


# 对 RegressionPrediction 建立管理页面，显示输入样本、使用的模型及回归预测结果（VOC 浓度）
@admin.register(RegressionPrediction)
class RegressionPredictionAdmin(admin.ModelAdmin):
    list_display = ('models', 'input_values', 'concentration', 'prediction_time')
    def input_values(self, obj):
        return format_html(
            '<a href="/admin/ECASMA/data/{}/">{}</a>',
            obj.input_value.id, obj.input_value.id
        )
    input_values.short_description = '输入样本ID'
    def models(self,obj):
        return format_html(
            '<a href="/admin/ECASMA/machinelearningmodel/{}/">{}</a>',
            obj.model.id, obj.model.model_name
        )

    def changelist_view(self, request, extra_context=None):
        extra_context = extra_context or {}
        extra_context['title'] = '回归预测结果管理页面，点击对应models查看所用模型，点击输入样本ID查看样本数据'
        extra_context['description'] = '此页面用于管理分类任务模型的预测结果，包括输入样本、使用的模型及预测的 VOCs 种类。'
        return super().changelist_view(request, extra_context=extra_context)