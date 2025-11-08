import requests
import base64
from PIL import Image
import io

# Gọi API
url = "http://localhost:8000/generate"
data = {"seed": 42}  # truncation nếu API chưa support
response = requests.post(url, json=data)

resp_json = response.json()

# Kiểm tra lỗi
if "error" in resp_json:
    print("Error from API:", resp_json["error"])
else:
    # Lấy base64
    img_b64 = resp_json["image_base64"]

    # Decode base64 thành bytes
    img_bytes = base64.b64decode(img_b64)

    # Mở ảnh với PIL
    image = Image.open(io.BytesIO(img_bytes))

    # Hiển thị ảnh
    image.show()
