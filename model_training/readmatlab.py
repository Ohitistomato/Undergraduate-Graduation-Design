import numpy as np
import scipy.io as sio
import pandas as pd

# 读取.mat文件
path = r".\data\\"
file_name = path + '1MS.mat'
# 替换为你的文件名
read_dir_list = ["苯甲醛", "芳樟醇氧化物", "癸醛", "己烯醛", "水杨酸甲酯", "香叶醇"]
index = [0.01, 0.05, 0.1, 1, 5, 10]
# 提取变量
total_numbers = int(len(read_dir_list) * 120)
data = np.zeros(shape=(total_numbers, 56))
label = np.zeros(shape=(total_numbers, 2))
cnt = 0
for c, sub_dir in enumerate(read_dir_list):
    for i in range(1, 121):
        read_file_path = path + sub_dir + "\\" + "%sMS.mat" % i
        origin_data = sio.loadmat(read_file_path)
        MS = origin_data['MS']
        R = MS[:, 0:8]
        G = MS[:, 8:16]
        B = MS[:, 16:24]
        H = MS[:, 24:32]
        S = MS[:, 32:40]
        V = MS[:, 40:48]
        E = np.sqrt(np.pow(R, 2) + np.pow(G, 2) + np.pow(B, 2))
        data[cnt, 0:8] = R[0]
        data[cnt, 8:16] = G[0]
        data[cnt, 16:24] = B[0]
        data[cnt, 24:32] = E[0]
        data[cnt, 32:40] = H[0]
        data[cnt, 40:48] = S[0]
        data[cnt, 48:56] = V[0]
        label[cnt, 0] = c
        label[cnt, 1] = index[(i - 1) // 20]
        cnt += 1

data_df = pd.DataFrame(data)
data_df.to_excel("dataset_expand.xlsx", index=None, header=None)
label_df = pd.DataFrame(label)
label_df.to_excel("labels.xlsx", index=None, header=None)
