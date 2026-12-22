import pandas as pd
import os
if os.path.exists('不同浓度.xlsx'):
    os.remove('不同浓度.xlsx')
read_name=li=["苯甲醛","芳樟醇氧化物","癸醛","己烯醛","水杨酸甲酯","香叶醇"]
col_name=[]
read_spot=[]
index=[str(i) for i in [0.01,0.05,0.1,1,5,10]]
for i in range(1,9):
    col_name.append("S"+str(i))
    read_spot.append("E"+str(i))
for i in read_name:
    excel_name=i+".xlsx"
    df=pd.read_excel(excel_name,usecols=read_spot)
    df["Group"] = df.index // 20  # 整除运算分组（0-19为第0组，20-39为第1组，依此类推）

    # 按分组计算平均值
    result:pd.DataFrame = df.groupby("Group").mean().round(2)
    result.columns=col_name
    result.index=index
    with pd.ExcelWriter("不同浓度.xlsx", engine="openpyxl", mode="a" if os.path.exists("不同浓度.xlsx") else "w") as writer:
        result.to_excel(writer, sheet_name=i)

