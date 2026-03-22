# PyTorch 推理流程优化文档

## A. 改了哪些文件

只修改了一个文件：
- `app.py` - Flask 应用主接口文件

---

## B. 每个文件改动点

### 文件：`app.py`

#### 1. 修复权重参数传递问题（关键Bug修复）
- **原问题代码**（第78行）：
  ```python
  os.system("cd yolov7/ && python detect.py --weights model_file  --source ../data/inputImage.jpg")
  ```
  - Bug：`model_file` 被硬编码为字符串字面量，没有传递实际的变量值

- **修复后代码**（第109行）：
  ```python
  detect_cmd = f'cd yolov7/ && python detect.py --weights "{model_file}" --conf-thres {conf_threshold} --source ../data/inputImage.jpg'
  ```
  - 使用 f-string 正确插值变量值
  - 添加引号包围文件名，避免路径含空格问题

#### 2. 增加可配置置信度阈值
- 新增常量（第67行）：
  ```python
  DEFAULT_CONF_THRESHOLD = 0.25  # 默认置信度阈值
  ```
- 支持通过请求参数 `conf_threshold` 动态覆盖（范围 0-1）
- 添加参数合法性校验（必须是0-1之间的数值）

#### 3. 增加基础错误处理
- 请求格式校验（必须为JSON）
- 必填字段校验（`image` 字段不能为空）
- 模型文件存在性检查
- 推理命令返回码检查（非0返回码表示执行失败）
- 输出文件存在性检查
- 所有异常都返回结构化JSON错误信息和正确HTTP状态码

#### 4. 改进日志记录
- 增加关键步骤日志（图片解码、模型路径、执行命令等）
- 所有错误都通过 `logging.error()` 记录
- 异常堆栈信息记录（`exc_info=True`）

---

## C. 如何本地运行和验证

### 1. 前置条件
- 确保已克隆 YOLOv7 仓库到 `yolov7/` 目录
- 确保 S3 配置正确（或本地已有 `yolov7/best.pt` 模型文件）
- 已安装依赖：
  ```bash
  pip install -r requirements.txt
  ```

### 2. 启动服务
```bash
cd /Users/wen/workspace/字节项目/dogfood/dogfood-2-600-Industry-safety-detection-Object-detection-yolov7/01-seed/Industry-safety-detection-Object-detection-yolov7
python app.py
```
服务将在 `http://localhost:1111` 启动

### 3. 验证步骤
1. 检查服务启动无语法错误
2. 使用下面的 curl 命令测试接口响应
3. 查看控制台日志输出，确认错误处理正常

---

## D. 最小测试请求示例（curl）

### 1. 基础请求（使用默认置信度阈值 0.25）
```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{
    "image": "base64_encoded_image_data_here"
  }'
```

### 2. 自定义置信度阈值（例如设为 0.5）
```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{
    "image": "base64_encoded_image_data_here",
    "conf_threshold": 0.5
  }'
```

### 3. 测试错误场景 - 无 image 字段
```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{}'
```

### 4. 测试错误场景 - 无效置信度阈值
```bash
curl -X POST http://localhost:1111/predict \
  -H "Content-Type: application/json" \
  -d '{
    "image": "base64_encoded_image_data_here",
    "conf_threshold": 1.5
  }'
```

### 生成测试用的 Base64 图片数据
```bash
# 使用本地 test.jpeg 生成 base64 数据（截取前100字符用于测试）
base64 -w 0 test.jpeg | head -c 100
```

---

**注意**：实际测试时需要将 `base64_encoded_image_data_here` 替换为真正的 Base64 编码图片数据。
