import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR as svr
from sklearn import tree
from sklearn import ensemble
from sklearn import neighbors
import numpy as np
import time,os
from joblib import dump
data=pd.read_excel("test.xlsx",header=None,index_col=None)
data=data.groupby([data.index//3]).mean().values  # 每三行取平均值，得到每个样本的特征
labels=pd.read_excel("labels.xlsx",header=None,index_col=None)

"""
使用机器学习进行回归任务
"""

class MachineLearningModule:
    def __init__(self,name,**kwargs):
        if name=='SVR':
            self.module = svr(kernel='rbf', C=kwargs["C"], epsilon=kwargs['epsilon'])
        elif name=="DT":
            self.module = tree.DecisionTreeRegressor(criterion=kwargs['criterion'])
        elif name=="RF":
            self.module = ensemble.RandomForestRegressor(n_estimators=kwargs['n_estimators'])
        elif name=="KNN":
            self.module = neighbors.KNeighborsRegressor(n_neighbors=kwargs['n_neighbors'], metric=kwargs['metric'])

    def train(self,x,y):
        self.module.fit(x,y)

    def prediction(self,test_x):
        return self.module.predict(test_x)

    def save_model(self,path_filename):
        dump(self.module, '%s.joblib' % path_filename)
from sklearn.metrics import mean_squared_error

def calculate_rpd_method2(y_true, y_pred):
    # 计算验证集的标准差
    sd_val = np.std(y_true, ddof=1)
    # 计算 RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # 计算 RPD
    rpd = sd_val / rmse
    return rpd

def calc_statistical(dataset:np.ndarray, history:np.ndarray, module_name, SaveExcel='auto',open=False):
    prediction=dataset
    Y_dataset=history

    MSE = np.mean((prediction - Y_dataset) ** 2)
    RPD = calculate_rpd_method2(Y_dataset,prediction)
    RMSE = np.sqrt(MSE)
    R_matrix = np.corrcoef(prediction, Y_dataset, rowvar=False)
    R = np.diag(R_matrix, k=R_matrix.shape[0] // 2)

    df=pd.DataFrame(
        {"R":  R, "RMSE":RMSE, "RPD":  RPD})
    print(df)
    if SaveExcel=='auto':
        ti=time.localtime()
        name=module_name+time.strftime("%m-%H-%M",ti)+'.xlsx'
        df.to_excel(name, startrow=1)
        if open:
            os.system(name)
    elif SaveExcel:
        name = SaveExcel
        df.to_excel(name, startrow=1)
        if open:
            os.system(name)
    return df
sample_x=labels.iloc[:,0]
sample_y=labels.iloc[:,1]
mature_type_label_origin=sample_x.groupby(sample_x.index//3).mean().values
nongdu_label_oringin=np.log(sample_y.groupby(sample_y.index//3).mean().values)

train_x, test_x, train_y, test_y = train_test_split(
    data, nongdu_label_oringin, test_size=0.25, random_state=647
)

scaler = joblib.load('StandardScaler.pkl')
# scaler=StandardScaler()
X_train_scaled = scaler.fit_transform(train_x)
X_test_scaled = scaler.transform(test_x)
# joblib.dump(scaler, 'StandardScalerRegression.joblib')

# 创建SVM分类器
# 对于多分类问题，SVC默认使用"one-vs-one"策略
print("模型名称：SVR")
for C in [80]:
    for e in [0.45]:

        svr_model = MachineLearningModule("SVR", C=C, epsilon=e)
        # 训练模型
        svr_model.train(X_train_scaled, train_y)

        # 预测测试集
        y_pred = svr_model.prediction(X_train_scaled)
        #下面的输出不使用科学计数法而是使用小数点后两位的格式输出
        print("预测值与实际值的比值：")
        diff_value_percent=np.round(np.exp(train_y)/np.exp(y_pred)*100,2)
        print(diff_value_percent)
        #统计一下预测值与实际值的比值低于70或高于130的数量
        low_count = np.sum(diff_value_percent < 70)
        high_count = np.sum(diff_value_percent > 130)
        print(low_count+high_count,"总样本数：%d"%np.shape(data)[0])
        # print(np.round(np.exp(np.abs(train_y-y_pred))/np.exp(train_y)*100,2))
        # print(y_pred)
        # 评估指标
        print("C=%d，epsilon=%.5f"%(C,e))
        SVR_result=calc_statistical(train_y, y_pred,"SVR",False)
        # svr_model.save_model("SVR")
print("\n")
print("-"*50)
print("模型名称：RF")
arg_list=[25]
for arg in arg_list:
    RF = MachineLearningModule("RF",n_estimators=30)
    RF.train(train_x, train_y)
    result = RF.prediction(test_x)
    print("n_estimators=",arg)
    RF_result=calc_statistical(test_y, result,"RF",False)
    print("\n")
    # RF.save_model("RF_regression")

print("-"*50)
print("模型名称：DT")
arg_list=['squared_error']
for arg in arg_list:
    DT = MachineLearningModule("DT",criterion=arg)
    DT.train(train_x, train_y)
    result = DT.prediction(test_x)
    print('criterion=',arg)
    DT_result=calc_statistical(test_y, result,"DT",False)
    print("\n")
    # DT.save_model("DT_regression")
print("-"*50)
print("模型名称：KNN")
arg_list=[3]
for arg in arg_list:
    KNN = MachineLearningModule("KNN",n_neighbors=arg,metric="euclidean")
    KNN.train(train_x, train_y)
    result = KNN.prediction(test_x)
    print('n_neighbors=', arg)
    KNN_result=calc_statistical(test_y, result,"KNN",False)
    print("\n")
    # KNN.save_model("KNN_regression")
df=pd.concat([SVR_result,RF_result,DT_result,KNN_result],axis=0)
df.index=["SVR","RF","DT","KNN"]
df.to_excel("Regression task result.xlsx")