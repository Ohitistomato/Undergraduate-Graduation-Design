# ECASMA — 红茶发酵过程挥发性有机化合物（VOCs）检测系统

基于 **Django 5.1** 的本科毕业设计项目。系统以比色传感器阵列反应前后的图像为输入，自动提取点阵颜色特征，调用训练好的机器学习模型完成两类预测任务：

- **分类任务**：识别挥发性有机化合物（VOCs）的种类（苯甲醛 / 芳樟醇氧化物 / 癸醛 / 己烯醛 / 水杨酸甲酯 / 香叶醇）
- **回归任务**：预测 VOCs 的浓度

仓库包含两部分：**Web 检测系统**（Django）与**模型训练脚本**（`model_training/`，Web 系统所用的 `.joblib` 模型即由其训练得到）。

## 功能特性

- 上传反应前、反应后两张图像，自动检测点阵并提取每个点的 RGB 颜色及反应前后差值特征
- 支持在网页端切换分类 / 回归模型（SVM、SVR、决策树、KNN、随机森林等 `.joblib` 模型文件）
- 预测结果、点位数据、原始图像全部入库，可在 Django Admin 后台追溯查看
- Admin 后台支持上传新的 `.joblib` 模型文件，在线扩展模型库
- 附带完整的离线训练脚本：从 Matlab 原始数据到模型文件的复现全流程

## 项目结构

```
black_tea_auto_process/
├── manage.py                  # Django 管理入口
├── requirements.txt           # Python 依赖清单
├── ReadMe.docx                # 原始说明文档
├── db.sqlite3                 # SQLite 数据库（含模型注册记录与历史数据）
├── StandardScaler.pkl         # 数据标准化器（预测与回归训练共用）
├── mysite/                    # Django 项目配置
│   ├── settings.py            # 全局配置（数据库、媒体目录等）
│   ├── urls.py                # 根路由：/admin 与 ECASMA 应用
│   └── wsgi.py / asgi.py
├── ECASMA/                    # 主应用
│   ├── main.py                # 核心图像处理算法：点阵检测、特征提取
│   ├── model_predict.py       # 加载标准化器与 joblib 模型，执行预测
│   ├── models.py              # 数据模型：Data / PointValue / MachineLearningModel / 预测结果
│   ├── forms.py               # 上传表单（图像、点阵行列数、模型选择）
│   ├── views.py               # 视图：首页、图像上传与预测流程
│   ├── admin.py               # 后台管理：数据查看、模型上传、预测记录
│   ├── urls.py                # 应用路由
│   ├── migrations/            # 数据库迁移文件
│   └── templates/             # index.html / upload.html / display_result.html
├── model_training/            # 模型训练脚本（离线运行，与 Web 系统解耦）
│   ├── readmatlab.py          # 读取 Matlab .mat 原始数据 → dataset_expand.xlsx / labels.xlsx
│   ├── main.py                # 图像特征提取原型（ECASMA/main.py 的前身）
│   ├── machine_learning.py    # 分类任务训练：SVM / DT / RF / KNN
│   ├── machine_learningR.py   # 回归任务训练：SVR / DT / RF / KNN
│   ├── other_module.py        # 分类模型封装类（被训练与绘图脚本引用）
│   ├── functon.py             # 评估绘图工具：F1 曲线、PR 曲线、分类报告
│   ├── data_analysis.py       # 按化合物 / 浓度汇总响应强度数据
│   ├── LSSVM.py               # 最小二乘 SVM 独立实现（实验性）
│   └── test.py                # 加载已保存模型进行预测验证的草稿脚本
└── media/                     # 用户上传与系统生成文件
    ├── models/                # 训练好的模型文件（SVM/SVR/DT/KNN/RF，.joblib 格式）
    └── pics/                  # 上传的反应前后图像
```

## 环境配置

本项目开发环境为 **Python 3.12 + Django 5.1.6**。

```bash
# 1. 克隆或下载项目后，进入项目目录
cd black_tea_auto_process

# 2. 创建并激活虚拟环境（可选但推荐）
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS

# 3. 安装依赖
pip install -r requirements.txt
```

主要依赖：`Django`、`numpy`、`pandas`、`scikit-learn`、`joblib`、`opencv-python`、`scikit-image`、`matplotlib`、`openpyxl`、`pillow`。

## 数据库初始化

```bash
# 生成 / 更新数据库表结构
python manage.py migrate

# 创建后台管理员账号（按提示输入用户名、邮箱、密码）
python manage.py createsuperuser
```

> 仓库自带的 `db.sqlite3` 已包含模型注册记录与历史测试数据，可直接使用；若从空数据库开始，需在 Admin 后台「机器学习模型」页面重新上传 `media/models/` 下的 `.joblib` 文件完成注册。

## 运行

```bash
python manage.py runserver
```

浏览器访问 <http://127.0.0.1:8000/> 即可看到系统首页。

## 网页操作说明

### 1. 系统首页 `/`

提供两个入口按钮：

- **管理已录入的数据和模型** → 跳转 Django Admin 后台（`/admin/`）
- **数据的提取** → 跳转图像上传与预测页面（`/image_process/`）

### 2. 数据提取与预测 `/image_process/`

1. **上传图像**：分别选择「反应前图像」与「反应后图像」（页面上传后可实时预览）；
2. **设置点阵规格**：填写「点阵行数」与「点阵列数」，默认 **2 行 × 4 列 = 8 个点**，每个点提取 7 个特征（R/G/B 反应后值 + R/G/B 差值 + 欧氏距离），共 **56 维特征**；
3. **选择模型**：分别从下拉框选择分类模型与回归模型，默认为 **SVM（分类）** 和 **SVR（回归）**；
4. **提交**：系统自动完成图像处理 → 特征提取 → 标准化 → 模型预测，跳转结果页面。

结果页面展示：预测的 **VOCs 种类**、预测的 **浓度值**、所用模型，以及每个点位的坐标与颜色特征明细表。

### 3. 后台管理 `/admin/`

使用 `createsuperuser` 创建的账号登录，可进行以下操作：

| 模块 | 功能 |
|---|---|
| 样本数据（Data） | 查看每条记录的反应前后图像预览，点击 ID 进入详情可查看该样本提取的全部点位数据（内联表格） |
| 机器学习模型 | 上传 `.joblib` 模型文件（仅限该格式），填写模型名称、描述，勾选任务类型（勾选 = 回归，不勾选 = 分类），支持在线下载模型文件 |
| 分类预测结果 | 查看每条分类预测记录：所用模型、输入样本 ID、预测的 VOCs 种类、预测时间，均可点击跳转 |
| 回归预测结果 | 查看每条回归预测记录：所用模型、输入样本 ID、预测浓度、预测时间 |

删除某条样本数据时，系统会同步删除其关联的图像文件、点位数据与全部预测记录。

## 模型训练脚本（model_training/）

训练脚本独立于 Web 系统离线运行，数据流转如下：

```
readmatlab.py  →  dataset_expand.xlsx / labels.xlsx  →  machine_learning.py  （分类模型 + StandardScaler.pkl）
                                                     →  machine_learningR.py  （回归模型）
```

| 脚本 | 作用 | 输入数据 |
|---|---|---|
| `readmatlab.py` | 读取各化合物浓度梯度实验的 `.mat` 原始数据，拼装特征矩阵与标签 | `data/<化合物>/<i>MS.mat` |
| `machine_learning.py` | 训练分类模型（SVM / DT / RF / KNN），保存 `.joblib` 与标准化器，输出分类评估报告 | `dataset_expand.xlsx`（或 `test.xlsx`）、`labels.xlsx` |
| `machine_learningR.py` | 训练回归模型（SVR / DT / RF / KNN），输出 R / RMSE / RPD 回归指标表 | `test.xlsx`、`labels.xlsx`、`StandardScaler.pkl` |
| `functon.py` | 评估绘图工具：F1-置信度曲线、PR 曲线、分类报告（被训练脚本调用） | — |
| `other_module.py` | 分类模型封装类 `MachineLearningModule`（被训练与绘图脚本调用） | — |
| `data_analysis.py` | 将 6 种化合物的响应强度按浓度分组汇总 | `<化合物名>.xlsx` |
| `main.py` | 单机版图像特征提取原型，即 `ECASMA/main.py` 的前身 | 反应前后图像 |
| `LSSVM.py` | 最小二乘 SVM 的独立实现（实验性代码） | `testSetRBF.txt` |
| `test.py` | 加载已保存模型做预测验证的草稿脚本 | `test.xlsx`、`labels.xlsx`、`StandardScaler.pkl`、`SVR.joblib` |

> **说明**：实验数据（`.mat`、`.xlsx`）体积较大且不属于代码，未包含在仓库中，仅保留处理脚本；训练得到的模型文件已随 `media/models/` 提供。

## 预测流程简述

```
上传图像 → 点阵检测（质心定位、行列重排）→ 圆形掩码取色
        → 提取 8 点 × 7 特征 = 56 维向量
        → StandardScaler 标准化 → 分类模型 → VOCs 种类（0–5）
                                → 回归模型 → exp(输出) → 浓度
```

## 说明

- 本项目为本科毕业设计作品，仅用于学习交流；
- `settings.py` 中 `DEBUG = True` 且 SECRET_KEY 为开发用模板值，请勿直接用于生产环境。
