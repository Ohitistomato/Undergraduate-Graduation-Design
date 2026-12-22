from django.db import models

class Data(models.Model):
    id= models.AutoField(primary_key=True)
    before_reaction_image=models.ImageField(upload_to='pics')
    after_reaction_image=models.ImageField(upload_to='pics')
    row_point_number=models.IntegerField()
    column_point_number=models.IntegerField()
    upload_time = models.DateTimeField(auto_now_add=True, verbose_name="上传时间")

class PointValue(models.Model):
    """从Data提取的点位数据，一个Data对应多条PointValue数据"""
    data= models.ForeignKey(Data, on_delete=models.CASCADE, related_name='point_values')
    id= models.AutoField(primary_key=True)
    x = models.DecimalField(default=-1,max_digits=6, decimal_places=2)
    y = models.DecimalField(default=-1,max_digits=6, decimal_places=2)
    R_before = models.DecimalField(default=-1,max_digits=5, decimal_places=2)
    G_before = models.DecimalField(default=-1,max_digits=5, decimal_places=2)
    B_before = models.DecimalField(default=-1,max_digits=5, decimal_places=2)
    R_after  = models.DecimalField(default=-1,max_digits=5, decimal_places=2)
    G_after  = models.DecimalField(default=-1,max_digits=5, decimal_places=2)
    B_after  = models.DecimalField(default=-1,max_digits=5, decimal_places=2)
    R_diff   = models.DecimalField(default=-1,max_digits=5, decimal_places=2)
    G_diff   = models.DecimalField(default=-1,max_digits=5, decimal_places=2)
    B_diff   = models.DecimalField(default=-1,max_digits=5, decimal_places=2)
    Euclidean= models.DecimalField(default=-1,max_digits=6, decimal_places=2)

class MachineLearningModel(models.Model):
    """机器学习模型"""
    model_name  = models.CharField(max_length=100)
    model_file  = models.FileField(upload_to='models/')
    description = models.TextField(blank=True, null=True)
    task_type   = models.BooleanField() #True for regression, False for classification

    def __str__(self):
        return self.model_name

class ClassificationPrediction(models.Model):
    """分类任务模型预测结果,输入数据是同一个Data下的所有PointValue，输出数据是取值在[0,5]的整数，表示挥发性有机化合物（VOCs）的种类"""
    model = models.ForeignKey(MachineLearningModel, on_delete=models.CASCADE, related_name='predictions')
    input_value = models.ForeignKey(Data, on_delete=models.CASCADE, related_name='predictions')
    VOCs_type = models.IntegerField(default=-1)# 0-5的整数，表示VOC类型，只能由分类任务的机器学习模型预测，-1表示未预测
    prediction_time = models.DateTimeField(auto_now_add=True)


class RegressionPrediction(models.Model):
    """机器学习模型预测结果,输入数据是同一个Data下的所有PointValue，输出数据是浮点数，表示挥发性有机化合物（VOCs）的浓度"""
    model = models.ForeignKey(MachineLearningModel, on_delete=models.CASCADE, related_name='regression_predictions')
    input_value = models.ForeignKey(Data, on_delete=models.CASCADE, related_name='regression_predictions')
    concentration = models.DecimalField(default=-1,max_digits=10,decimal_places=5)# 浓度，表示VOC浓度，只能由回归任务的机器学习模型预测
    prediction_time = models.DateTimeField(auto_now_add=True)


class LabelData(models.Model):
    """标注数据模型，用于存储用户标注的点位数据"""
    data = models.ForeignKey(Data, on_delete=models.CASCADE, related_name='label_data')
    id = models.AutoField(primary_key=True)
    VOCs_type = models.IntegerField()
    concentration = models.DecimalField(default=-1,max_digits=10,decimal_places=5)
    label_author=models.CharField(max_length=20,default="Administrator",null=True)
    created_at = models.DateTimeField(auto_now_add=True)  # 标注时间