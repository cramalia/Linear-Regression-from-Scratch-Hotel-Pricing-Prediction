import copy
import math
import numpy as np
import pandas as pd


def load_data():
    df = pd.read_csv("hotel.csv")

    numeric_cols = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
                    "previous_cancellations", "adr"]
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

    additional_features = [
        "adults", "children", "babies", "is_repeated_guest",
        "booking_changes", "required_car_parking_spaces"
    ]

    df = df[(df["adr"] >= 0) & (df["adr"] < 1000)]

    features = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
                "previous_cancellations"] + additional_features
    df[features] = df[features].fillna(df[features].mean())
    X = df[features].to_numpy()

    y = df["adr"].to_numpy()

    y = np.log1p(y)
    return X, y

def zscore_normalization(X,y):
    X_mu=np.mean(X,axis=0)
    X_sigma=np.std(X,axis=0)
    X_norm=(X-X_mu)/X_sigma

    y_mu=np.mean(y,axis=0)
    y_sigma=np.std(y,axis=0)
    y_norm=(y-y_mu)/y_sigma

    return X_norm,X_mu,X_sigma,y_norm,y_mu,y_sigma

def compute_cost(X,y,w,b):
    m = X.shape[0]
    f = X @ w + b
    cost = np.sum((f - y) ** 2) / (2 * m)
    return cost

def compute_gradient(X,y,w,b):
    m,n=X.shape
    dj_dw=np.zeros((n,))
    dj_db=0

    for i in range(m):
        m = X.shape[0]
        error = X @ w + b - y
        dj_dw = (X.T @ error) / m
        dj_db = np.sum(error) / m
        return dj_db, dj_dw

def gradient_descent(X,y,w_in,b_in,alpha,cost_function,gradient_function,num):
    J_history=[]
    w=copy.deepcopy(w_in)
    b=b_in

    for i in range(num):
        dj_db,dj_dw=gradient_function(X,y,w,b)
        w=w-alpha*dj_dw
        b=b-alpha*dj_db

        if i<10000:
            J_history.append(cost_function(X,y,w,b))

        if i%math.ceil(num/10)==0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}")
    return w,b,J_history


X_train,y_train=load_data()

b_init=0
w_init=np.zeros(X_train.shape[1])
iterations = 100
alpha =0.03

X_norm,X_mu,X_sigma,y_norm,y_mu,y_sigma=zscore_normalization(X_train,y_train)

w_final,b_final,J=gradient_descent(X_norm,y_norm,w_init,b_init,alpha,compute_cost,compute_gradient,iterations)
print(f"w,b found by gradient descent: {b_final :0.2f}, {w_final}")

m,_=X_train.shape

for i in range(m):
    x_norm = (X_train[i] - X_mu) / X_sigma
    y_pred_norm = np.dot(x_norm, w_final) + b_final
    y_pred_log = y_pred_norm * y_sigma + y_mu
    y_pred = np.expm1(y_pred_log)

    y_true = np.expm1(y_train[i])

    print(f"prediction: {y_pred:.2f}, target value {y_true:.2f}")

