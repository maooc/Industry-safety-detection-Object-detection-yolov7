import sys,os
from isd.pipeline.training_pipeline import TrainPipeline
from isd.utils.main_utils import decodeImage, encodeImageIntoBase64
from flask import Flask, request, jsonify, render_template,Response
from flask_cors import CORS, cross_origin
from isd.configuration.s3_operations import S3Operation
from isd.entity.config_entity import ModelPusherConfig
from isd.exception import isdException
from isd.logger import logging

# initialize flask app
app = Flask(__name__)
CORS(app)

# user provide image
class ClientApp:
    def __init__(self):
        self.filename = "inputImage.jpg"
        



@app.route("/train")
def trainRoute():
    obj = TrainPipeline()
    obj.run_pipeline()
    return 
    

# render home page
@app.route("/")
def home():
    return render_template("index.html")

# After training, best.pt is saved to yolov7 dir; since it's cloned dir from other source, it won't be pushed to Github repo. 
# best.pt won't be available for making pred's in cloud. So, we need to get model from s3
def download_model_from_S3() -> str:
    """
    Fetch model from s3
    """
    try:
        # can get model name from model_pusher config
        model_pusher_config= ModelPusherConfig()
        s3= S3Operation()
        
        # to where s3 model can be downloaded
        download_model_dir = 'yolov7' + "/" + model_pusher_config.S3_MODEL_KEY_PATH # yolov7/best.pt
        
        # if model available ok, else download from s3
        if os.path.exists(download_model_dir):
            logging.info(f"Model file already exist: {download_model_dir}")
            
        else: 
            # Download the file from S3 bucket
            s3.download_object(key= model_pusher_config.S3_MODEL_KEY_PATH,
                           bucket_name= model_pusher_config.MODEL_BUCKET_NAME,
                           filename= download_model_dir)
            
            logging.info(f"Model file successfully downloaded from S3 bucket: {model_pusher_config.MODEL_BUCKET_NAME}/{model_pusher_config.S3_MODEL_KEY_PATH}")
        return model_pusher_config.S3_MODEL_KEY_PATH
            
    except Exception as e:
            raise isdException(e, sys) from e 
        

# 置信度阈值配置（可通过请求参数覆盖）
DEFAULT_CONF_THRESHOLD = 0.25

@app.route("/predict", methods=['POST','GET'])
@cross_origin()
def predictRoute():
    try:
        # 解析请求参数
        if not request.is_json:
            logging.error("Request is not JSON format")
            return jsonify({"error": "Request must be JSON format"}), 400
        
        image_data = request.json.get('image')
        if not image_data:
            logging.error("No 'image' field in request")
            return jsonify({"error": "Missing 'image' field in request"}), 400
        
        # 可配置的置信度阈值
        conf_threshold = request.json.get('conf_threshold', DEFAULT_CONF_THRESHOLD)
        try:
            conf_threshold = float(conf_threshold)
            if not (0 <= conf_threshold <= 1):
                raise ValueError("Threshold must be between 0 and 1")
        except (ValueError, TypeError) as e:
            logging.error(f"Invalid conf_threshold: {e}")
            return jsonify({"error": f"Invalid conf_threshold: {str(e)}"}), 400
        
        # 解码图片
        decodeImage(image_data, clApp.filename)
        logging.info("Image decoded successfully")
        
        # 从S3获取训练好的模型
        model_file = download_model_from_S3()
        model_path = os.path.join("yolov7", model_file)
        logging.info(f"Using model file: {model_path}")
        
        # 检查模型文件是否存在
        if not os.path.exists(model_path):
            error_msg = f"Model file not found: {model_path}"
            logging.error(error_msg)
            return jsonify({"error": error_msg}), 500
        
        # 构建检测命令 - 修复权重参数传递问题，添加置信度阈值
        detect_cmd = f'cd yolov7/ && python detect.py --weights "{model_file}" --conf-thres {conf_threshold} --source ../data/inputImage.jpg'
        logging.info(f"Running detection command: {detect_cmd}")
        
        # 执行检测并检查返回码
        return_code = os.system(detect_cmd)
        if return_code != 0:
            error_msg = f"Detection failed with exit code: {return_code}"
            logging.error(error_msg)
            return jsonify({"error": error_msg}), 500
        
        logging.info("Detection completed successfully")
        
        # 检查输出文件
        output_image_path = "yolov7/runs/detect/exp/inputImage.jpg"
        if not os.path.exists(output_image_path):
            error_msg = f"Output image not found: {output_image_path}"
            logging.error(error_msg)
            return jsonify({"error": error_msg}), 500
        
        # 编码输出图片
        opencodedbase64 = encodeImageIntoBase64(output_image_path)
        result = {"image": opencodedbase64.decode('utf-8')}
        
        # 清理临时文件
        os.system("rm -rf yolov7/runs")
        logging.info("Temporary files cleaned up")

    except ValueError as val:
        error_msg = f"Value error: {str(val)}"
        logging.error(error_msg)
        return jsonify({"error": error_msg}), 400
    except KeyError as ke:
        error_msg = f"Key error: Missing key {str(ke)}"
        logging.error(error_msg)
        return jsonify({"error": error_msg}), 400
    except isdException as ie:
        error_msg = f"ISD exception: {str(ie)}"
        logging.error(error_msg)
        return jsonify({"error": error_msg}), 500
    except Exception as e:
        error_msg = f"Unexpected error: {str(e)}"
        logging.error(error_msg, exc_info=True)
        return jsonify({"error": "Internal server error"}), 500

    return jsonify(result)


if __name__ == "__main__":
    clApp = ClientApp()
    app.run(host="0.0.0.0", port=1111)
    