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

# initialize flask app
app = Flask(__name__)
CORS(app)

# Configuration
DEFAULT_CONF_THRESHOLD = 0.25
MODEL_DIR = "yolov7"
INPUT_IMAGE_PATH = "data/inputImage.jpg"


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
        model_pusher_config = ModelPusherConfig()
        s3 = S3Operation()

        # to where s3 model can be downloaded
        download_model_dir = MODEL_DIR + "/" + model_pusher_config.S3_MODEL_KEY_PATH  # yolov7/best.pt

        # if model available ok, else download from s3
        if os.path.exists(download_model_dir):
            logging.info(f"Model file already exist: {download_model_dir}")

        else:
            # Download the file from S3 bucket
            s3.download_object(
                key=model_pusher_config.S3_MODEL_KEY_PATH,
                bucket_name=model_pusher_config.MODEL_BUCKET_NAME,
                filename=download_model_dir,
            )

            logging.info(
                f"Model file successfully downloaded from S3 bucket: {model_pusher_config.MODEL_BUCKET_NAME}/{model_pusher_config.S3_MODEL_KEY_PATH}"
            )
        return model_pusher_config.S3_MODEL_KEY_PATH

    except Exception as e:
        raise isdException(e, sys) from e


def validate_model_exists(model_path: str) -> bool:
    """Check if model file exists"""
    full_path = os.path.join(MODEL_DIR, model_path)
    return os.path.exists(full_path)


def run_detection(model_file: str, conf_threshold: float = DEFAULT_CONF_THRESHOLD) -> str:
    """
    Run YOLOv7 detection with proper error handling
    Returns: path to output image
    """
    # Clean up previous runs
    runs_dir = os.path.join(MODEL_DIR, "runs", "detect")
    if os.path.exists(runs_dir):
        import shutil
        shutil.rmtree(runs_dir)
        logging.info(f"Cleaned up previous runs directory: {runs_dir}")

    # Build detect command with proper variable substitution
    cmd = [
        "python", "detect.py",
        "--weights", model_file,
        "--source", f"../{INPUT_IMAGE_PATH}",
        "--conf-thres", str(conf_threshold),
        "--save-conf",
        "--exist-ok"
    ]

    logging.info(f"Running detection command: {' '.join(cmd)}")

    # Run detection with subprocess for better error handling
    result = subprocess.run(
        cmd,
        cwd=MODEL_DIR,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        logging.error(f"Detection failed with return code {result.returncode}")
        logging.error(f"stderr: {result.stderr}")
        raise RuntimeError(f"Detection failed: {result.stderr}")

    # Find output image path
    output_dir = os.path.join(MODEL_DIR, "runs", "detect", "exp")
    if not os.path.exists(output_dir):
        raise FileNotFoundError(f"Output directory not found: {output_dir}")

    # Find the output image file
    output_files = [f for f in os.listdir(output_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    if not output_files:
        raise FileNotFoundError(f"No output image found in {output_dir}")

    output_image_path = os.path.join(output_dir, output_files[0])
    logging.info(f"Detection completed. Output saved to: {output_image_path}")

    return output_image_path


@app.route("/predict", methods=['POST', 'GET'])
@cross_origin()
def predictRoute():
    try:
        # Validate request
        if not request.is_json:
            return jsonify({"error": "Request must be JSON"}), 400

        data = request.get_json()
        if 'image' not in data:
            return jsonify({"error": "Missing 'image' field in request"}), 400

        # Get optional confidence threshold (default 0.25)
        conf_threshold = data.get('conf_threshold', DEFAULT_CONF_THRESHOLD)
        try:
            conf_threshold = float(conf_threshold)
            if not 0 <= conf_threshold <= 1:
                return jsonify({"error": "conf_threshold must be between 0 and 1"}), 400
        except (ValueError, TypeError):
            return jsonify({"error": "conf_threshold must be a valid number"}), 400

        image = data['image']

        # Decode image
        try:
            decodeImage(image, clApp.filename)
            logging.info(f"Image decoded and saved to {clApp.filename}")
        except Exception as e:
            logging.error(f"Failed to decode image: {str(e)}")
            return jsonify({"error": f"Failed to decode image: {str(e)}"}), 400

        # Get the trained model from s3 bucket
        try:
            model_file = download_model_from_S3()
            logging.info(f"Model file ready: {model_file}")
        except Exception as e:
            logging.error(f"Failed to download model: {str(e)}")
            return jsonify({"error": f"Failed to prepare model: {str(e)}"}), 500

        # Validate model exists
        if not validate_model_exists(model_file):
            error_msg = f"Model file not found: {os.path.join(MODEL_DIR, model_file)}"
            logging.error(error_msg)
            return jsonify({"error": error_msg}), 500

        # Run detection
        try:
            output_image_path = run_detection(model_file, conf_threshold)
        except RuntimeError as e:
            logging.error(f"Detection failed: {str(e)}")
            return jsonify({"error": f"Detection failed: {str(e)}"}), 500
        except FileNotFoundError as e:
            logging.error(f"Output file error: {str(e)}")
            return jsonify({"error": str(e)}), 500

        # Encode result
        try:
            opencodedbase64 = encodeImageIntoBase64(output_image_path)
            result = {"image": opencodedbase64.decode('utf-8')}
            logging.info("Prediction completed successfully")
        except Exception as e:
            logging.error(f"Failed to encode result image: {str(e)}")
            return jsonify({"error": f"Failed to encode result: {str(e)}"}), 500

        return jsonify(result)

    except ValueError as val:
        logging.error(f"Value error: {str(val)}")
        return jsonify({"error": "Value not found inside json data"}), 400
    except KeyError as ke:
        logging.error(f"Key error: {str(ke)}")
        return jsonify({"error": f"Key value error: {str(ke)}"}), 400
    except Exception as e:
        logging.error(f"Unexpected error in predictRoute: {str(e)}")
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500


if __name__ == "__main__":
    clApp = ClientApp()
    app.run(host="0.0.0.0", port=1111)
    