import os

import pandas as pd
import other_module
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import functon
save_report_name='classification result.xlsx'
if os.path.exists(save_report_name):
    os.remove(save_report_name)
data = pd.read_excel("test.xlsx", header=None, index_col=None)
data=data.groupby([data.index//3]).mean().values
labels = pd.read_excel("labels.xlsx", header=None, index_col=None)
labels=labels.groupby([labels.index//3]).mean().values
print(data.shape)
li = ["苯甲醛", "芳樟醇氧化物", "癸醛", "己烯醛", "水杨酸甲酯", "香叶醇"]
mature_type_label_origin = labels[:, 0].ravel()
nongdu_label_oringin = labels[:, 1]

train_x, test_x, train_y, test_y = train_test_split(
    data, mature_type_label_origin, test_size=0.25, random_state=647
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(train_x)
X_test_scaled = scaler.transform(test_x)
#如何保存scaler以便在再次运行时使用？
scaler_filename = "StandardScalerClassification.pkl"
import joblib
joblib.dump(scaler, scaler_filename)



svm_model = other_module.MachineLearningModule("SVM", C=5)
# 训练模型
svm_model.train(X_train_scaled, train_y)

SVM_report=functon.total(svm_model, X_test_scaled, test_y, li, True, False, False)

svm_model.save_model("SVM")
with pd.ExcelWriter("classification result.xlsx", engine="openpyxl", mode="a" if os.path.exists(save_report_name) else "w") as writer:
    SVM_report.to_excel(writer, sheet_name="SVM")
#如何保存训练好的SVM模型，以便在实际生产中调用这个SVM？


RF = other_module.MachineLearningModule("RF", n_estimators=30)
RF.train(X_train_scaled, train_y)
result = RF.prediction(X_test_scaled)
print("模型名称：RF")
# print(classification_report(test_y, result))
RF_report=functon.total(RF, X_test_scaled, test_y, li, True, False, False)
with pd.ExcelWriter("classification result.xlsx", engine="openpyxl", mode="a" if os.path.exists(save_report_name) else "w") as writer:
    RF_report.to_excel(writer, sheet_name="RF")
RF.save_model("RF_classification")

DT = other_module.MachineLearningModule("DT", criterion='log_loss')
DT.train(X_train_scaled, train_y)
result = DT.prediction(X_test_scaled)
print("模型名称：DT")
# print(classification_report(test_y, result))
DT_report=functon.total(DT, X_test_scaled, test_y, li, True, False, False)
with pd.ExcelWriter("classification result.xlsx", engine="openpyxl", mode="a" if os.path.exists(save_report_name) else "w") as writer:
    DT_report.to_excel(writer, sheet_name="DT")
DT.save_model("DT_classification")



KNN = other_module.MachineLearningModule("KNN", n_neighbors=2, metric="euclidean")
KNN.train(X_train_scaled, train_y)
result = KNN.prediction(X_test_scaled)
print("模型名称：KNN")
# print(classification_report(test_y, result))
KNN_report=functon.total(KNN, X_test_scaled, test_y, li, True, False, False)
with pd.ExcelWriter("classification result.xlsx", engine="openpyxl", mode="a" if os.path.exists(save_report_name) else "w") as writer:
    KNN_report.to_excel(writer, sheet_name="KNN")
KNN.save_model("KNN_classification")