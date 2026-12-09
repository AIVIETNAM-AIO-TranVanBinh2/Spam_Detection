import numpy as np
import pandas as pd

class SVM:
  def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=10000):
    self.lr = learning_rate
    self.lambda_param = lambda_param
    self.n_iters = n_iters
    self.w = None
    self.b = None

  def fit(self, X, y, X_val=None, y_val=None):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).ravel()
    n_samples, n_features = X.shape

    y_ = np.where(y <= 0, -1, 1)

    #init weights
    # self.w=np.zeros(n_features)
    np.random.seed(42)
    self.w = np.random.randn(n_features) * 0.01
    self.b=0.0

    use_val = X_val is not None and y_val is not None
    if use_val:
        X_val = np.asarray(X_val, dtype=np.float64)
        y_val_svm = np.where(np.asarray(y_val).ravel() <= 0, -1, 1)
        best_acc = -1.0
        best_w, best_b = self.w.copy(), self.b
        best_iter = 0

    for epoch in range(1, self.n_iters + 1):
      for idx, x_i in enumerate(X):
        condition = y_[idx] * (np.dot(x_i, self.w) - self.b) >= 1
        if condition:
          self.w -= self.lr * (2 * self.lambda_param * self.w)
        else:
          self.w -= self.lr * (2 * self.lambda_param * self.w - np.dot(x_i, y_[idx]))
          self.b -= self.lr * y_[idx]

      if use_val and (epoch % 1 == 0 or epoch == self.n_iters):
          val_preds = self.predict(X_val)
          val_acc = np.mean(val_preds == y_val_svm)
          if val_acc > best_acc:
              best_acc = val_acc
              best_w = self.w.copy()
              best_b = self.b
              best_iter = epoch
    if use_val:
      self.w, self.b = best_w, best_b
      self.best_iter_ = best_iter
      self.best_val_acc_ = best_acc

  def predict(self, X):
    X = np.asarray(X, dtype=np.float64)
    pred = np.dot(X, self.w) - self.b
    return  np.sign(pred)