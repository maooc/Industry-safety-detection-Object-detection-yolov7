# PyTorch 推理流程优化文档

## 概述

本次优化针对 `app.py` 的 `/predict` 接口进行了最小化改动，修复了权重参数传递问题，增加了置信度阈值配置，并完善了错误处理和日志记录。

---

## A. 改动文件列表

| 序号 | 文件路径 | 改动类型 |
|------|----------|----------|
| 1 | `app.py` | 修改 |

---

## B. 文件改动详情

### 1. app.py

#### 改动点 1：修复权重参数传递问题（关键 Bug 修复）

**问题描述：**
原代码中 `os.system` 调用使用了硬编码字符串 `"model_file"`，而不是变量 `model_file` 的值：

```python
# 原代码（错误）
os.system("cd yolov7/ && python detect.py --weights model_file  --source ../data/inputImage.jpg")
```

**修复方案：**
使用 `subprocess.run` 配合列表参数，确保变量正确传递：

```python
# 新代码（正确）
cmd = [
    "python", "detect.py",
    "--weights", model_file,  # 变量正确传递
    "--source", f"../{INPUT_IMAGE_PATH}",
    "--conf-thres", str(conf_threshold),
    "--save-conf",
    "--exist-ok"
]
result = subprocess.run(cmd, cwd=MODEL_DIR, capture_output=True, text=True)
```

#### 改动点 2：置信度阈值可配置（默认 0.25）

**新增配置常量：**

```python
DEFAULT_CONF_THRESHOLD = 0.25
```

**接口支持：**
`/predict` 接口现在支持可选的 `conf_threshold` 参数：

```python
# 请求示例
{
    "image": "base64encodedstring...",
    "conf_threshold": 0.5  # 可选，默认 0.25
}
```

**参数验证：**
- 必须是有效的数字
- 必须在 0 到 1 之间

#### 改动点 3：基础错误处理和日志

**新增错误处理场景：**

| 错误场景 | HTTP 状态码 | 错误信息 |
|----------|-------------|----------|
| 请求非 JSON | 400 | "Request must be JSON" |
| 缺少 image 字段 | 400 | "Missing 'image' field in request" |
| conf_threshold 无效 | 400 | "conf_threshold must be a valid number" |
| conf_threshold 越界 | 400 | "conf_threshold must be between 0 and 1" |
| 图片解码失败 | 400 | "Failed to decode image: ..." |
| 模型下载失败 | 500 | "Failed to prepare model: ..." |
| 模型文件不存在 | 500 | "Model file not found: ..." |
| 推理失败 | 500 | "Detection failed: ..." |
| 输出文件未找到 | 500 | "Output directory not found: ..." |
| 结果编码失败 | 500 | "Failed to encode result: ..." |

**新增日志记录：**

```python
# 关键节点日志
logging.info(f"Image decoded and saved to {clApp.filename}")
logging.info(f"Model file ready: {model_file}")
logging.info(f"Running detection command: {' '.join(cmd)}")
logging.info(f"Detection completed. Output saved to: {output_image_path}")
logging.info("Prediction completed successfully")

# 错误日志
logging.error(f"Failed to decode image: {str(e)}")
logging.error(f"Detection failed with return code {result.returncode}")
```

#### 改动点 4：输出目录管理优化

**改进：**
- 使用 `shutil.rmtree` 替代 `os.system("rm -rf ...")`
- 每次推理前清理之前的运行结果
- 动态查找输出文件（支持任意图片格式）

---

## C. 本地运行和验证

### 前置条件

1. 确保已安装依赖：
```bash
pip install -r requirements.txt
```

2. 确保 `yolov7` 目录存在且包含 `detect.py`：
```bash
ls yolov7/detect.py
```

3. 确保模型文件存在（或配置 S3 下载）：
```bash
# 本地模型
ls yolov7/best.pt

# 或确保 S3 配置正确
```

### 启动服务

```bash
python app.py
```

服务将在 `http://0.0.0.0:1111` 启动。

### 验证步骤

#### 1. 测试基础推理（默认置信度 0.25）

```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{
    "image": "'$(base64 -i data/inputImage.jpg)'"
  }'
```

#### 2. 测试自定义置信度阈值

```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{
    "image": "'$(base64 -i data/inputImage.jpg)'",
    "conf_threshold": 0.5
  }'
```

#### 3. 测试错误处理 - 无效阈值

```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{
    "image": "test",
    "conf_threshold": 1.5
  }'
```

**预期返回：**
```json
{"error": "conf_threshold must be between 0 and 1"}
```

#### 4. 测试错误处理 - 缺少图片字段

```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{"conf_threshold": 0.5}'
```

**预期返回：**
```json
{"error": "Missing 'image' field in request"}
```

#### 5. 查看日志

```bash
# 查看最新日志文件
ls -lt log/
cat log/<最新日志文件>
```

---

## D. 最小测试请求示例

### 使用 curl 测试

#### 基本请求（使用默认置信度 0.25）

```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d @- << 'EOF'
{
  "image": "/9j/4AAQSkZJRgABAQEASABIAAD..."
}
EOF
```

#### 带置信度阈值的请求

```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d @- << 'EOF'
{
  "image": "/9j/4AAQSkZJRgABAQEASABIAAD...",
  "conf_threshold": 0.5
}
EOF
```

### 使用 Python 测试

```python
import requests
import base64

# 读取测试图片
with open("data/inputImage.jpg", "rb") as f:
    image_base64 = base64.b64encode(f.read()).decode('utf-8')

# 发送请求
response = requests.post(
    "http://localhost:1111/predict",
    json={
        "image": image_base64,
        "conf_threshold": 0.25  # 可选，默认 0.25
    }
)

# 检查结果
if response.status_code == 200:
    result = response.json()
    # 保存返回的图片
    with open("output.jpg", "wb") as f:
        f.write(base64.b64decode(result["image"]))
    print("推理成功，结果已保存到 output.jpg")
else:
    print(f"错误: {response.json()}")
```

### 使用 Postman 测试

1. **URL**: `POST http://localhost:1111/predict`
2. **Headers**: `Content-Type: application/json`
3. **Body** (raw JSON):
```json
{
  "image": "<base64-encoded-image-string>",
  "conf_threshold": 0.25
}
```

---

## 接口规范

### 请求格式

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| image | string | 是 | Base64 编码的图片 |
| conf_threshold | float | 否 | 置信度阈值，范围 0-1，默认 0.25 |

### 响应格式

**成功响应 (200 OK):**
```json
{
  "image": "base64encodedresultimage..."
}
```

**错误响应 (400/500):**
```json
{
  "error": "错误描述信息"
}
```

---

## 注意事项

1. **保持最小改动**：本次优化仅修改了 `app.py`，未改动训练流程和其他组件
2. **依赖不变**：没有新增复杂依赖，仅使用了 Python 标准库的 `subprocess` 和 `shutil`
3. **向后兼容**：`/predict` 接口完全向后兼容，旧请求无需修改即可使用
4. **日志位置**：日志文件保存在 `log/` 目录下，按时间命名
