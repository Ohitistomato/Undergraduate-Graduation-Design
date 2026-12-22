from sklearn import svm
from sklearn import tree
from sklearn import ensemble
from sklearn import neighbors
from joblib import dump
class MachineLearningModule:
    def __init__(self,name,**kwargs):
        self.name=name
        if name=='SVM':
            self.module = svm.SVC(kernel='rbf', decision_function_shape='ovr',C=kwargs["C"],gamma='scale',probability=True)
        elif name=="DT":
            self.module = tree.DecisionTreeClassifier(criterion=kwargs['criterion'])
        elif name=="RF":
            self.module = ensemble.RandomForestClassifier(n_estimators=kwargs['n_estimators'])
        elif name=="KNN":
            self.module = neighbors.KNeighborsClassifier(n_neighbors=kwargs['n_neighbors'], metric=kwargs['metric'])

    def train(self,train_x,train_y):
        self.module.fit(train_x,train_y)

    def prediction(self,test_x):
        return self.module.predict(test_x)

    def predict_proba(self,test_x):
        return self.module.predict_proba(test_x)

    def save_model(self,path_filename):
        dump(self.module, '%s.joblib'%path_filename)



