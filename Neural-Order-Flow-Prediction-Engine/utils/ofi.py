import numpy as np
from sklearn.ensemble import RandomForestClassifier

def simulate_order_book(data, levels=20):
    # Simulate a limit order book matrix (price levels x time)
    np.random.seed(42)
    return np.abs(np.random.randn(levels, 100))

def calculate_ofi(order_book):
    # Calculate Order Flow Imbalance (OFI) and Bid/Ask Imbalance
    ofi = np.mean(order_book[-5:,:], axis=0) - np.mean(order_book[:5,:], axis=0)
    imbalance = np.mean(order_book[-5:,:]) - np.mean(order_book[:5,:])
    return float(np.mean(ofi)), float(imbalance)

def ml_predict(ofi, imbalance):
    # Dummy ML model for demonstration
    X = np.array([[ofi, imbalance]])
    clf = RandomForestClassifier(n_estimators=10)
    # Fake training data
    X_train = np.random.randn(100, 2)
    y_train = (X_train[:,0] + X_train[:,1] > 0).astype(int)
    clf.fit(X_train, y_train)
    pred = clf.predict(X)[0]
    conf = np.max(clf.predict_proba(X))
    return pred, conf
