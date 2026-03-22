# PyTorch 推理流程优化改动文档

## A. 改动文件列表

| 文件 | 改动类型 |
|------|----------|
| `app.py` | 修改 |

---

## B. 每个文件改动点

### app.py

#### 1. 新增导入
```python
import subprocess  # 替代 os.system，更安全可控
```

#### 2. 新增置信度阈值常量
```python
DEFAULT_CONF_THRES = 0.25  # 默认置信度阈值
```

#### 3. 修复权重参数传递问题（核心修复）
**原代码（有问题）：**
```python
os.system("cd yolov7/ && python detect.py --weights model_file  --source ../data/inputImage.jpg")
```
- 问题：`model_file` 被当作字符串字面量传递，而非变量值

**修复后：**
```python
detect_cmd = [
    'python', 'detect.py',
    '--weights', model_file,  # 正确传递变量值
    '--source', '../data/inputImage.jpg',
    '--conf-thres', str(conf_thres)
]
result = subprocess.run(detect_cmd, cwd='yolov7', capture_output=True, text=True)
```

#### 4. 新增置信度阈值可配置参数
- 通过请求 JSON 中的 `conf_thres` 字段传入
- 默认值：0.25
- 校验范围：(0, 1]
- 无效值时回退到默认值并记录警告日志

#### 5. 增强错误处理
| 错误场景 | 处理方式 | HTTP 状态码 |
|----------|----------|-------------|
| 请求非 JSON 格式 | 返回 "Request must be JSON format..." | 400 |
| JSON 解析失败 | 返回 "Invalid JSON body: unable to parse..." | 400 |
| 请求无 image 字段 | 返回 "Missing required field 'image'..." | 400 |
| conf_thres 值无效 | 使用默认值，记录警告 | - |
| 模型文件不存在 | 返回完整路径和解决建议 | 500 |
| 推理失败 | 返回 stderr 信息 | 500 |
| 输出文件不存在 | 返回错误提示 | 500 |
| 其他异常 | 记录日志，返回错误 | 400/500 |

#### 5.1 JSON 请求格式校验（新增）
在读取请求字段前，先校验请求格式：
```python
if not request.is_json:
    return Response("Request must be JSON format with Content-Type: application/json", status=400)

request_data = request.get_json(silent=True)
if request_data is None:
    return Response("Invalid JSON body: unable to parse request data", status=400)
```

#### 5.2 模型文件缺失错误信息优化（新增）
返回绝对路径和解决建议：
```python
abs_model_path = os.path.abspath(model_path)
error_msg = f"Model file not found. Expected location: {abs_model_path}. Please ensure model is trained or downloaded from S3."
return Response(error_msg, status=500)
```

#### 6. 增加日志记录
- 图像解码成功
- 推理开始（含模型路径和置信度阈值）
- 推理完成
- 清理输出目录
- 各类错误场景

---

## C. 本地运行和验证

### 前置条件
1. 确保 `yolov7` 目录存在且包含 `detect.py`
2. 确保模型文件 `best.pt` 已存在于 `yolov7/` 目录，或 S3 可访问
3. 安装依赖：
   ```bash
   pip install -r requirements.txt
   ```

### 启动服务
```bash
python app.py
```
服务将在 `http://0.0.0.0:1111` 启动

### 验证方式
1. 访问 `http://localhost:1111/` 查看首页是否正常
2. 使用 curl 发送预测请求（见下方示例）

---

## D. 最小测试请求示例（curl）

### 基础请求（使用默认置信度 0.25）
```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64_encoded_image_string>"}'
```

### 指定置信度阈值（如 0.5）
```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{"image": "<base64_encoded_image_string>", "conf_thres": 0.5}'
```

### 使用测试图片文件
```bash
# 将图片转为 base64 并发送请求
IMAGE_BASE64=$(base64 -i test.jpeg | tr -d '\n')
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d "{\"image\": \"$IMAGE_BASE64\"}"
```

### 测试错误处理
```bash
# 测试非 JSON 请求
curl -X POST http://localhost:1111/predict \
  -d 'not json data'
# 预期返回: "Request must be JSON format with Content-Type: application/json" (400)

# 测试无效 JSON 格式
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{invalid json}'
# 预期返回: "Invalid JSON body: unable to parse request data" (400)

# 测试无 image 字段
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{}'
# 预期返回: "Missing required field 'image' in JSON body" (400)

# 测试无效置信度
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{"image": "test", "conf_thres": 2.0}'
# 预期: 使用默认值 0.25，日志记录警告

# 测试模型文件缺失（需先移除模型文件）
# 预期返回: "Model file not found. Expected location: /absolute/path/to/yolov7/best.pt. Please ensure model is trained or downloaded from S3." (500)
```

---

## 改动总结

| 改动项 | 说明 |
|--------|------|
| 修复权重参数 | `model_file` 变量正确传递给 detect.py |
| 置信度可配置 | 新增 `conf_thres` 参数，默认 0.25 |
| JSON 格式校验 | 请求非 JSON 或解析失败时返回清晰错误，避免异常兜底 |
| 模型缺失错误 | 返回绝对路径和解决建议，便于定位问题 |
| 错误处理 | 覆盖模型不存在、推理失败等场景 |
| 日志增强 | 关键步骤和错误均有日志记录 |
| subprocess 替代 os.system | 更安全，可捕获输出和返回码 |

**注意**：此改动保持最小化，未改变整体架构，仍使用 detect.py 脚本方式进行推理。
