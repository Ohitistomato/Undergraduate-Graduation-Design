import numpy as np
import joblib
import os
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
scaler_path = os.path.join(BASE_DIR, '', 'StandardScaler.pkl')
scaler = joblib.load(scaler_path)

def predict_value(sample_x:np.ndarray,classification_model_file,regression_model_file):
    """
    对输入的样本进行预测，返回分类和回归的结果
    :param sample_x: 输入样本，必须是一个包含56个特征的numpy数组
    :param classification_model_file: 分类模型的文件路径
    :param regression_model_file: 回归模型的文件路径
    :return: 返回一个列表，包含分类模型的预测结果和回归模型的预测结果
    """
    sample_x=np.reshape(sample_x,(1,-1))
    assert np.shape(sample_x)==(1,56), "样本特征数量不对，必须要是56个特征"
    # 对样本进行标准化
    sample_x_scaled = scaler.transform(sample_x)
    classification_model_file_path = os.path.join(BASE_DIR, 'media', classification_model_file)
    classification_model=joblib.load(classification_model_file_path)
    regression_model_file_path = os.path.join(BASE_DIR, 'media', regression_model_file)
    regression_model=joblib.load(regression_model_file_path)
    return [classification_model.predict(sample_x_scaled),np.exp(regression_model.predict(sample_x_scaled))]
