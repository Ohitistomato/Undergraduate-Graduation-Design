import numpy as np
import pandas as pd
from django.shortcuts import render, redirect
from .forms import ImageProcessForm
from . import process_before_after_IO, predict_value, VOCs_type_list
from .models import PointValue, ClassificationPrediction, RegressionPrediction

def index(request):
    """
    首页视图，放置管理系统的入口和数据处理的链接
    """
    return render(request, 'index.html')

def DataView(request):
    """
    数据处理视图，展示所有Data数据和已处理的数据记录（未实现）
    """
    return None


def uploadImageView(request):
    if request.method == 'POST':
        form = ImageProcessForm(request.POST, request.FILES)
        if form.is_valid():
            # 保存Data对象（commit=False，后续添加关联对象）
            data_instance = form.save(commit=False)
            before_image = form.cleaned_data['before_reaction_image']
            after_image = form.cleaned_data['after_reaction_image']
            row = data_instance.row_point_number
            column = data_instance.column_point_number

            # 获取选定的分类和回归模型
            classification_model = form.cleaned_data['classification_model']
            regression_model = form.cleaned_data['regression_model']

            # 读取图片文件内容
            before_bytes = before_image.read()
            after_bytes = after_image.read()

            # 调用图像处理函数，提取数据（返回的DataFrame中包含 'x', 'y', ..., 'Euclidean' 等字段）
            result_content = process_before_after_IO(
                before_bytes,
                after_bytes,
                row,
                column,
            )

            # 保存Data实例，确保后续外键关联
            data_instance.save()

            # 根据DataFrame中每一行数据创建PointValue实例
            point_values = []
            for _, row_data in result_content.iterrows():
                pv = PointValue(
                    data=data_instance,
                    x=row_data['x'],
                    y=row_data['y'],
                    R_before=row_data['R_before'],
                    G_before=row_data['G_before'],
                    B_before=row_data['B_before'],
                    R_after=row_data['R_after'],
                    G_after=row_data['G_after'],
                    B_after=row_data['B_after'],
                    R_diff=row_data['R_diff'],
                    G_diff=row_data['G_diff'],
                    B_diff=row_data['B_diff'],
                    Euclidean=row_data['Euclidean']
                )
                point_values.append(pv)
            # 批量写入PointValue数据
            PointValue.objects.bulk_create(point_values)

            # 组织预测函数输入数据：
            # 从DataFrame中选择7个特征：每个点对应 [R_after, G_after, B_after, R_diff, G_diff, B_diff, Euclidean]
            # 假设点阵总数满足 7 * (row * column) = 56 个特征（例如2行×4列=8个点，8×7=56）
            feature_columns = ['R_after', 'G_after', 'B_after', 'R_diff', 'G_diff', 'B_diff', 'Euclidean']
            feature_origin= result_content[feature_columns]
            feature =np.zeros((1,56))
            feature[0,  0: 8] = feature_origin.iloc[:, 0].T.values
            feature[0,  8:16] = feature_origin.iloc[:, 1].T.values
            feature[0, 16:24] = feature_origin.iloc[:, 2].T.values
            feature[0, 24:32] = feature_origin.iloc[:, 3].T.values
            feature[0, 32:40] = feature_origin.iloc[:, 4].T.values
            feature[0, 40:48] = feature_origin.iloc[:, 5].T.values
            feature[0, 48:56] = feature_origin.iloc[:, 6].T.values


            # 调用预测函数，传入提取的特征以及模型对应的文件路径（使用model_file.name获取文件路径）
            prediction = predict_value(
                feature,
                classification_model.model_file.name,
                regression_model.model_file.name
            )
            # 预测返回值为列表：[分类预测结果数组, 回归预测结果数组]
            classification_result = int(prediction[0][0])
            regression_result = float(prediction[1][0])

            # 保存预测结果到对应的预测模型中
            ClassificationPrediction.objects.create(
                model=classification_model,
                input_value=data_instance,
                VOCs_type=classification_result
            )
            RegressionPrediction.objects.create(
                model=regression_model,
                input_value=data_instance,
                concentration=regression_result
            )

            # 构造返回页面的上下文数据，包含原始数据、点值及预测结果
            context = {
                'data_instance': data_instance,
                'point_values': data_instance.point_values.all(),
                'classification_result': VOCs_type_list[classification_result],
                'regression_result': regression_result,
                'selected_classification_model': classification_model,
                'selected_regression_model': regression_model,
            }
            return render(request, 'display_result.html', context)
    else:
        form = ImageProcessForm()
    return render(request, 'upload.html', {'form': form})
