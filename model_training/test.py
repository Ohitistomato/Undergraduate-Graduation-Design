import os,random

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import functon
from sklearn.metrics import f1_score, precision_recall_curve, classification_report

save_report_name='classification result.xlsx'
if os.path.exists(save_report_name):
    os.remove(save_report_name)
data = pd.read_excel("test.xlsx", header=None, index_col=None).values
labels = pd.read_excel("labels.xlsx", header=None, index_col=None).values
print(data.shape)
li = ["苯甲醛", "芳樟醇氧化物", "癸醛", "己烯醛", "水杨酸甲酯", "香叶醇"]
mature_type_label_origin = labels[:, 0].ravel()
nongdu_label_oringin = labels[:, 1]

random_sample_index=random.randint(0,data.shape[0])
sample_x=data
sample_y=nongdu_label_oringin

# 导入StandardScalerClassification.pkl和SVM.joblib，使用StandardScalerClassification.pkl对sample_x进行标准化，SVM.joblib对标准化后的数据进行预测
import joblib
# 加载已保存的StandardScaler
scaler = joblib.load('StandardScaler.pkl')
# 对样本进行标准化
sample_x_scaled = scaler.transform(sample_x)
SVM=joblib.load('SVR.joblib')
result=SVM.predict(sample_x_scaled)
# report_str=classification_report(sample_y, result)

# print(report_str)
def predict_value(sample_x:np.ndarray,classification_model_file,regression_model_file):
    sample_x=np.reshape(sample_x,(1,-1))
    assert np.shape(sample_x)==(1,56), "样本特征数量不对，必须要是56个特征"
    # 对样本进行标准化
    sample_x_scaled = scaler.transform(sample_x)
    # 使用SVM模型进行预测
    classification_model=joblib.load(classification_model_file)
    regression_model=joblib.load(regression_model_file)
    return [classification_model.predict(sample_x_scaled),regression_model.predict(sample_x_scaled)]

if __name__ == '__main__':
    pass