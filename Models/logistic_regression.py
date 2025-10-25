import numpy as np


class Logistic_Regression:
    def sigmoid(self,z):
        return 1/(1+np.exp(-z))
    def fit(self,X,y,lr = 0.05,iter=1000):
        params = np.zeros((X.shape[1]+1,1))
        self.X_mean = X.mean(axis=0)
        self.X_std = X.std(axis=0)
        self.X_std[self.X_std == 0] = 1
        X = (X-self.X_mean)/self.X_std
        X = np.c_[np.ones((X.shape[0], 1)), X]
        m = X.shape[0]
        cost_history = []
        for i in range(iter):
            pred = self.sigmoid(X@params)
            error = pred-y
            grad = (X.T@(error))/m
            cost = (-1/m)*np.sum(y*np.log(pred+1e-9)+(1-y)*np.log(1-pred+1e-9))
            cost_history.append(cost)
            params = params - lr*(grad)
        self.params = params
        self.costs = cost_history
        return self

    def predict(self,X):
        X = (X-self.X_mean)/self.X_std
        X = np.c_[np.ones((X.shape[0], 1)), X]
        pred = X@self.params
        return (pred>=0.5).astype(int)

if __name__=="__main__":
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    data = load_breast_cancer()
    X = data.data
    y = data.target.reshape(-1, 1)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = Logistic_Regression().fit(X_train,y_train)