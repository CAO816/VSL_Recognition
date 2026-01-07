## 1) Giới thiệu mô hình
- Mô hình nhận diện 102 ký hiệu trong bộ ngôn ngữ ký hiệu tiếng Việt

- Bộ dữ liệu: Tự thu thập dựa trên "Giáo trình Ngôn ngữ Ký hiệu thực hành"

![Thu thập và xử lý dữ liệu](./asset/process_data.png)

- Kiến trúc tổng thể:
![Sơ đồ kiến trúc tổng thể](./asset/architecture.png)

## 2) Tạo môi trường ảo, kích hoạt và cài dependencies

1. Kiểm tra phiên bản Python (khuyến nghị >= 3.10):

```cmd
python --version
```

2. Tạo virtual environment trong thư mục dự án:

```cmd
python -m venv .venv
```

3. Kích hoạt environment trên Windows (cmd.exe):

```cmd
.venv\Scripts\activate
```

4. Cập nhật pip và cài các gói từ `requirements.txt`:

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Kiểm tra nhanh (ví dụ PyTorch nếu dự án cần):

```cmd
python -c "import torch; print(torch.__version__)"
```

Nếu có lỗi thiếu package, cài thêm theo thông báo lỗi hoặc liên hệ để được hỗ trợ.

## 3) Chạy chương trình với Streamlit
```cmd
streamlit run Recognition.py
```
- Giao diện trên Streamlit:

![alt text](/asset/interface.png)