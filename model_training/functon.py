import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from sklearn.metrics import f1_score, precision_recall_curve, classification_report
import matplotlib
from sklearn.preprocessing import OneHotEncoder
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
matplotlib.use('TkAgg')
Vocs=["苯甲醛", "芳樟醇氧化物", "癸醛", "己烯醛", "水杨酸甲酯", "香叶醇"]
from other_module import MachineLearningModule
def plot_F1_curve(probability,test_y,label_lsit,title,save_name="F1"):
    """
    绘制F1分数曲线，横坐标为置信度，纵坐标为F1分数，用来判断分类任务中最佳的置信度阈值

    """

    plt.figure(figsize=(12, 7))

    # 定义阈值范围（置信度区间）
    thresholds = np.linspace(0, 1, 50)  # 生成100个阈值点

    # 对每个类别进行操作
    for class_idx,label_name in enumerate(label_lsit):
        f1_scores = []
        top_value = 0
        top_x=0
        # 获取当前类别的真实标签和预测概率
        y_true_class = (test_y == class_idx).astype(int)
        y_probs_class = probability[:, class_idx]

        # 遍历所有阈值
        for thresh in thresholds:
            # 根据阈值生成预测结果
            y_pred_thresh = (y_probs_class >= thresh).astype(int)

            # 计算F1分数（注意处理全负例的情况）
            f1 = f1_score(y_true_class, y_pred_thresh,zero_division=0)
            if f1>top_value:
                top_value=f1
                top_x=thresh
            f1_scores.append(f1)

        # 绘制当前类别的F1曲线
        plt.plot(thresholds, f1_scores, label=label_name)
        plt.annotate(" ",xy=(top_x,top_value),arrowprops=dict(arrowstyle='-|>', lw=2, color='black'),fontsize=10,
             ha='center')

    plt.xlabel("置信度", fontsize=20)
    plt.ylabel("F1分数", fontsize=20)
    plt.ylim(0,1)
    plt.xlim(0,1)
    if title == None:
        pass
    elif not title:
        title = "Precision-Recall Curve"
        plt.title(title)

    else:
        plt.title(title)

    plt.legend(bbox_to_anchor=(1.05, 1),fontsize=15)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_name:
        plt.savefig(save_name+".png")
    plt.show()


def plot_PR_curve(y_pred_one_hot,probability,label_list,title,save_name="PR"):
    plt.figure(figsize=(6, 4))
    for i,label_name in enumerate(label_list):
        precisions, recalls, thresholds_pr = precision_recall_curve(y_pred_one_hot[:, i], probability[:, i])
        plt.plot(recalls, precisions, label=str(label_name))
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    if title==None:
        pass
    elif not title:
        title="Precision-Recall Curve"
        plt.title(title)
    else:
        plt.title(title)


    plt.legend(loc='center right',fontsize=15)
    if save_name:
        plt.savefig(save_name+".png")
    plt.show()


def total(model:MachineLearningModule,test_x,test_y,label_list,classification=True,F1_curve=True,PR_curve=True,save=True):

    y_pred = model.prediction(test_x)
    y_pred_one_hot = OneHotEncoder().fit_transform(y_pred.reshape(-1, 1)).toarray()
    probability = model.predict_proba(test_x)
    if classification:
        report_str=classification_report(test_y, y_pred)
        # print(report_str)
        report_dict=classification_report(test_y,y_pred,output_dict=True)
        report_df=pd.DataFrame(report_dict).transpose().round(2)
        index=Vocs+["准确率", "均值", "加权均值"]

        report_df.index=index
        report_df.columns=["准确率","召回率","F1分数","样本数"]
        return report_df

        # report.index(Vocs)
    if F1_curve:
        plot_F1_curve(probability, test_y,label_list,None,model.name+"_F1")
    if PR_curve:
        plot_PR_curve(y_pred_one_hot,probability,label_list,None,model.name+"_PR")

