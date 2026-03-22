import sys
import os
import subprocess
from isd.pipeline.training_pipeline import TrainPipeline
from isd.utils.main_utils import decodeImage, encodeImageIntoBase64
from flask import Flask, request, jsonify, render_template, Response
from flask_cors import CORS, cross_origin
from isd.configuration.s3_operations import S3Operation
from isd.entity.config_entity import ModelPusherConfig
from isd.exception import isdException
from isd.logger import logging

DEFAULT_CONF_THRES = 0.25

app = Flask(__name__)
CORS(app)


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
        

@app.route("/predict", methods=['POST', 'GET'])
@cross_origin()
def predictRoute():
    if not request.is_json:
        logging.error("Request is not JSON format")
        return Response("Request must be JSON format with Content-Type: application/json", status=400)
    
    try:
        request_data = request.get_json(silent=True)
        if request_data is None:
            logging.error("Failed to parse JSON body")
            return Response("Invalid JSON body: unable to parse request data", status=400)
        
        image = request_data.get('image')
        if not image:
            logging.error("No image provided in request")
            return Response("Missing required field 'image' in JSON body", status=400)
        
        conf_thres = request_data.get('conf_thres', DEFAULT_CONF_THRES)
        try:
            conf_thres = float(conf_thres)
            if not 0 < conf_thres <= 1:
                raise ValueError("conf_thres must be between 0 and 1")
        except (ValueError, TypeError) as e:
            logging.warning(f"Invalid conf_thres value, using default: {DEFAULT_CONF_THRES}")
            conf_thres = DEFAULT_CONF_THRES
        
        decodeImage(image, clApp.filename)
        logging.info("Image decoded successfully")
        
        model_file = download_model_from_S3()
        model_path = os.path.join('yolov7', model_file)
        
        if not os.path.exists(model_path):
            abs_model_path = os.path.abspath(model_path)
            logging.error(f"Model file not found: {abs_model_path}")
            error_msg = f"Model file not found. Expected location: {abs_model_path}. Please ensure model is trained or downloaded from S3."
            return Response(error_msg, status=500)
        
        logging.info(f"Starting inference with model: {model_path}, conf_thres: {conf_thres}")
        
        detect_cmd = [
            'python', 'detect.py',
            '--weights', model_file,
            '--source', '../data/inputImage.jpg',
            '--conf-thres', str(conf_thres)
        ]
        
        result = subprocess.run(
            detect_cmd,
            cwd='yolov7',
            capture_output=True,
            text=True
        )
        
        if result.returncode != 0:
            logging.error(f"Inference failed: {result.stderr}")
            return Response(f"Inference failed: {result.stderr}", status=500)
        
        logging.info("Inference completed successfully")
        
        output_image_path = "yolov7/runs/detect/exp/inputImage.jpg"
        if not os.path.exists(output_image_path):
            logging.error(f"Output image not found: {output_image_path}")
            return Response("Inference output not found", status=500)
        
        opencodedbase64 = encodeImageIntoBase64(output_image_path)
        result = {"image": opencodedbase64.decode('utf-8')}
        
        os.system("rm -rf yolov7/runs")
        logging.info("Cleaned up inference output directory")
        
        return jsonify(result)

    except ValueError as val:
        logging.error(f"Value error: {val}")
        return Response(f"Value not found inside json data: {val}", status=400)
    except KeyError as ke:
        logging.error(f"Key error: {ke}")
        return Response(f"Key value error incorrect key passed: {ke}", status=400)
    except Exception as e:
        logging.error(f"Unexpected error during prediction: {e}")
        return Response(f"Invalid input: {e}", status=500)


if __name__ == "__main__":
    clApp = ClientApp()
    app.run(host="0.0.0.0", port=1111)
    