import numpy as np
import pandas as pd

from .metrics import conf_matrix, spam_metrics

class SVM:
  def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iters=10000):
    self.lr = learning_rate
    self.lambda_param = lambda_param
    self.n_iters = n_iters
    self.w = None
    self.b = None

  def fit(self, X, y, X_val=None, y_val=None, *, spam_weight=1.0): # * nghĩa là tham số đứng sau nó phải được ghi rõ tên khi gọi hàm
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).ravel()
    n_samples, n_features = X.shape

    y_ = np.where(y <= 0, -1, 1) # tạo nhãn -1 cho ham và 1 cho spam
    sample_weights = np.where(y_ == 1, spam_weight, 1.0)  # gán trọng số cho các mẫu, spam có trọng số spam_weight, ham có trọng số 1.0
    # tạo các danh sách rỗng để lưu trữ thông tin huấn luyện và validation sau mỗi epoch
    self.train_loss = []
    self.val_loss = []

    #init weights
    # self.w=np.zeros(n_features)
    np.random.seed(42)
    self.w = np.random.randn(n_features) * 0.01 # khởi tạo trọng số nhỏ ngẫu nhiên [w1, w2, w3, w4, w5, w6, w7]
    self.b=0.0

    use_val = X_val is not None and y_val is not None
    if use_val:
        X_val = np.asarray(X_val, dtype=np.float64)
        # y_val_svm = np.where(np.asarray(y_val).ravel() <= 0, -1, 1)
        y_val_svm = np.where(np.asarray(y_val).ravel() <= 0, 0, 1) # map về lại 0 và 1 cho ham và spam

        # phục vụ tính và vẽ validation loss
        y_val_margin = np.where(y_val_svm == 0, -1, 1)
        val_weights = np.where(y_val_margin == 1, spam_weight, 1.0)
        
        best_acc = -1.0 
        best_w, best_b = self.w.copy(), self.b 
        best_iter = 0

    # bắt đầu training
    for epoch in range(1, self.n_iters + 1):
      for idx, x_i in enumerate(X):
        condition = y_[idx] * (np.dot(x_i, self.w) - self.b) >= 1
        if condition:
          self.w -= self.lr * (2 * self.lambda_param * self.w)
        else:
          self.w -= self.lr * (2 * self.lambda_param * self.w - sample_weights[idx] * np.dot(x_i, y_[idx]))
          self.b -= self.lr * sample_weights[idx] * y_[idx]

      margin = y_ * (np.dot(X, self.w) - self.b)
      hinge_loss = np.mean(sample_weights * np.maximum(0, 1 - margin))
      self.train_loss.append(self.lambda_param * np.dot(self.w, self.w) + hinge_loss)

      if use_val and (epoch % 1 == 0 or epoch == self.n_iters):
          val_margin = y_val_margin * (np.dot(X_val, self.w) - self.b)
          val_hinge_loss = np.mean(val_weights * np.maximum(0, 1 - val_margin))
          self.val_loss.append(self.lambda_param * np.dot(self.w, self.w) + val_hinge_loss)
          val_preds = self.predict(X_val)
          val_acc = spam_metrics(conf_matrix(y_val_svm, val_preds))["Acc%"] / 100
          if val_acc > best_acc:
              best_acc = val_acc
              best_w = self.w.copy()
              best_b = self.b
              best_iter = epoch
    if use_val:
      # cập nhật trọng số và bias tốt nhất dựa trên validation set
      self.w, self.b = best_w, best_b
      self.best_iter_ = best_iter
      self.best_val_acc_ = best_acc

  # def predict(self, X):
  #   X = np.asarray(X, dtype=np.float64)
  #   pred = np.dot(X, self.w) - self.b # điểm = w · x − b 
    # ví dụ với 2 đặc trưng
    # nếu w = [w1, w2] và x = [x1, x2] thì pred = w1*x1 + w2*x2 - b
    # x = [0.8, 0.6]  đặc trưng của tin nhắn
    # w = [2.0, 1.0]  trọng số model đã học
    # b = 1.0 
    # điểm = (0.8 × 2.0) + (0.6 × 1.0) − 1.0 = 1.2
    # return  np.sign(pred)
    # return np.where(pred > 0, 1, 0) # map về lại 0 và 1 cho ham và spam

  # Trả về cách tính dự đoán
  def decision_function(self, X):
    if self.w is None or self.b is None:
      raise ValueError("Model chưa được huấn luyện hoặc chưa có trọng số w, b.")
    X = np.asarray(X, dtype=np.float64)
    return np.dot(X, self.w) - self.b

  # Trả về kết quả nhãn 0,1 sau khi dự đoán
  def predict(self, X):
    scores = self.decision_function(X)
    return np.where(scores > 0, 1, 0)