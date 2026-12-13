import numpy as np

def ensemble_predict(X, lr, svm):
    p_lr = lr.predict_proba(X)
    p1 = 1 / (1 + np.exp(-svm.decision_function(X)))
    p_svm = np.column_stack([1 - p1, p1])
    p_ens = (p_lr + p_svm) / 2
    return np.argmax(p_ens, axis=1), p_ens
