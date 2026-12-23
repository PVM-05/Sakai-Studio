---
name: code-index
description: Tìm vị trí chính xác của hàm hoặc lớp trong tệp Python lớn của Sakai.
---

Dùng chỉ mục AST để đọc đúng phần cần sửa. Từ thư mục dự án, chạy

```powershell
.\venv\Scripts\python.exe .agents/skills/code-index/scripts/build_code_index.py --query load_video --file src/desktop/ui/home_interface.py --limit 5
```

Bỏ `--file` nếu chưa biết tệp. Mặc định trả tối đa 20 kết quả. Dùng tên lớp kèm tên hàm để thu hẹp. Tra cứu luôn đọc mã hiện tại. Không chạy lệnh thiếu `--query` vì lệnh đó tạo tệp chỉ mục nhanh lỗi thời.
