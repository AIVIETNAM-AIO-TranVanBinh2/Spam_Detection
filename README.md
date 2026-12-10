# Spam Detection - AIO2027 Conquer Warmup

## Giới thiệu

Dự án phân loại tin nhắn SMS thành **spam** (tin rác, nhãn `1`) hoặc **ham** (tin bình thường, nhãn `0`). Mỗi tin nhắn được chuyển thành 7 đặc trưng: độ dài, số từ, ký hiệu tiền, URL, từ viết hoa, số từ khóa spam và số chữ số. Các đặc trưng được chuẩn hóa bằng min/max của tập train.

Model chính là **Linear SVM viết từ đầu**. Model tính điểm `w·x - b`: điểm lớn hơn `0` được dự đoán là spam, còn lại là ham. Đây là điểm phân loại, không phải xác suất. Khi train, model sử dụng hinge loss và regularization; có thể tăng trọng số spam bằng `spam_weight`.

## Cấu trúc dự án

```text
├── data/                       # Dữ liệu raw, processed, train, val và test
├── artifacts/                  # Các model đã lưu
├── src/
│   ├── data_loader.py          # Đọc và ghi dữ liệu SMS
│   ├── clean_data.py           # Làm sạch, loại tin trùng
│   ├── split_data.py           # Chia tập train, validation và test
│   ├── eda.ipynb               # Khám phá dữ liệu
│   ├── feature_extraction.py   # Trích xuất 7 đặc trưng từ một SMS
│   ├── extract_dataset_features.py  # Trích xuất đặc trưng cho tập dữ liệu
│   ├── feature_scaling.py      # Chuẩn hóa min/max
│   ├── label_encoding.py       # Chuyển nhãn ham/spam thành 0/1
│   ├── pipeline.py             # Chuẩn bị dữ liệu cho train
│   ├── custom_svm.py           # Model SVM
│   └── metrics.py              # Confusion matrix và các chỉ số đánh giá
├── train.py                    # Huấn luyện và lưu model
├── inference.py                # Dự đoán một SMS
├── svm_experiments.ipynb       # Thử nghiệm và so sánh model
└── requirements.txt            # Thư viện cần thiết
```

## Cách chạy

Cài thư viện:

```bash
pip install -r requirements.txt
```

Train và lưu model:

```bash
python train.py --epochs 100 --learning-rate 0.01 --lambda-param 0.001 --spam-weight 3 --output artifacts/my_svm.pkl
```

Dự đoán:

```bash
python inference.py --model-path artifacts/my_svm.pkl --text "Hello there"
```
