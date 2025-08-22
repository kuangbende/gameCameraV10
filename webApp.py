from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import cv2
import numpy as np
from ultralytics import YOLOv10
import base64
import io
import os
import time
from datetime import datetime
import threading
import queue
from werkzeug.utils import secure_filename
import uuid
import torch
import torch.nn as nn


app = Flask(__name__)
CORS(app)  # 允许跨域请求

# 配置
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'mp4', 'avi', 'mov'}

# 确保必要的文件夹存在
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size


class YOLODetectionService:
    """YOLO检测服务类"""

    def __init__(self):
        self.model = None
        self.current_model = None
        self.load_model('best')  # 默认加载小模型

    def load_model(self, model_name='best'):
        """加载YOLO模型"""
        try:
            if self.current_model == model_name and self.model is not None:
                return True

            import torch
            # 处理PyTorch 2.6的安全限制
            try:
                from ultralytics.nn.tasks import YOLOv10DetectionModel
                torch.serialization.add_safe_globals([YOLOv10DetectionModel])
            except ImportError:
                pass

            # 尝试正常加载模型
            try:
                self.model = YOLOv10(f"{model_name}.pt")
            except Exception as load_error:
                print(f"正常加载失败，尝试使用weights_only=False: {load_error}")

                original_load = torch.load

                def safe_load(*args, **kwargs):
                    if 'weights_only' not in kwargs:
                        kwargs['weights_only'] = False
                    return original_load(*args, **kwargs)

                torch.load = safe_load
                try:
                    self.model = YOLOv10(f"{model_name}.pt")
                finally:
                    torch.load = original_load

            self.current_model = model_name
            print(f"模型 {model_name} 加载成功")
            return True

        except Exception as e:
            print(f"模型加载失败: {str(e)}")
            return False

    def detect_image(self, image_path, conf=0.5, iou=0.5):
        """对图片进行检测"""
        try:
            # 读取图片
            frame = cv2.imread(image_path)
            if frame is None:
                return None, None, []

            # 进行检测
            results = self.model(frame, conf=conf, iou=iou)
            annotated_frame = results[0].plot()

            # 提取检测结果
            detections = []
            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls)
                    class_name = self.model.names[class_id]
                    confidence = float(box.conf)
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    x, y, w, h = box.xywh[0].tolist()

                    detections.append({
                        'class_name': class_name,
                        'confidence': confidence,
                        'bbox': {
                            'x': x,
                            'y': y,
                            'width': w,
                            'height': h,
                            'x1': x1,
                            'y1': y1,
                            'x2': x2,
                            'y2': y2
                        }
                    })

            return frame, annotated_frame, detections

        except Exception as e:
            print(f"检测错误: {str(e)}")
            return None, None, []


# 创建检测服务实例
detection_service = YOLODetectionService()


def allowed_file(filename):
    """检查文件扩展名是否允许"""
    return '.' in filename and \
        filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def image_to_base64(image):
    """将图片转换为base64编码"""
    _, buffer = cv2.imencode('.jpg', image)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64


def base64_to_image(base64_string):
    """将base64编码转换为图片"""
    image_data = base64.b64decode(base64_string)
    nparr = np.frombuffer(image_data, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return image


@app.route('/', methods=['GET'])
def index():
    """API首页"""
    return jsonify({
        'message': 'YOLO Detection API',
        'version': '1.0',
        'endpoints': {
            '/detect/image': 'POST - 图片检测',
            '/detect/upload': 'POST - 上传文件检测',
            '/models': 'GET - 获取可用模型列表',
            '/model/load': 'POST - 加载指定模型',
            '/health': 'GET - 健康检查'
        }
    })


# 检查现有模型是否包含敏感信息
@app.route('/audit_model_security', methods=['GET'])
def audit_model_security():
    model = torch.load('best.pt', weights_only=False)
    # 检查属性
    for attr in dir(model):
        if not attr.startswith('_'):
            value = getattr(model, attr)
            if isinstance(value, (str, dict)) and any(keyword in str(value).lower()
                                                      for keyword in ['password', 'key', 'secret', 'token']):
                print(f"⚠️ 发现潜在敏感信息: {attr}")
    print(f"敏感信息检查完成")
    return jsonify({
        'status': 'security',
        'message': '检查完成',
        'timestamp': datetime.now().isoformat()
    })

# ======================================
# 逆向工程演示
# ======================================
@app.route('/ni_xiang', methods=['GET'])
def ni_xiang():
    print("\n" + "=" * 60)
    print("🔍 逆向工程演示 - 提取模型中的敏感信息")
    print("=" * 60)

    # 加载模型进行逆向
    loaded_model = torch.load('best.pt', weights_only=False)

    print("\n1. 📋 提取基本类信息:")
    print(f"模型类名: {loaded_model.__class__.__name__}")
    print(f"模块路径: {loaded_model.__class__.__module__}")

    print("\n2. 🔑 提取敏感属性:")
    for attr_name in dir(loaded_model):
        if not attr_name.startswith('_') and not isinstance(getattr(loaded_model, attr_name),
                                                            (nn.Module, torch.Tensor)):
            attr_value = getattr(loaded_model, attr_name)
            if not callable(attr_value):
                print(f"  {attr_name}: {attr_value}")

    print("\n3. 🗂️ 提取配置信息:")
    if hasattr(loaded_model, 'secret_config'):
        print("  发现敏感配置:")
        for key, value in loaded_model.secret_config.items():
            print(f"    {key}: {value}")

    print("\n4. 🔍 提取方法和源代码:")
    methods = [method for method in dir(loaded_model) if
               callable(getattr(loaded_model, method)) and not method.startswith('_')]
    for method_name in methods[:3]:  # 只显示前3个方法
        method = getattr(loaded_model, method_name)
        if hasattr(method, '__func__'):
            print(f"\n  方法: {method_name}")
            try:
                # 尝试获取源代码
                source = inspect.getsource(method)
                print(f"    源代码预览: {source.split('def')[1].split(':')[0] if 'def' in source else '无法获取'}")
            except:
                print(f"    无法获取源代码")

    print("\n5. 🚨 执行恶意代码演示:")
    # 模拟攻击者可以执行的操作
    if hasattr(loaded_model, 'secret_method'):
        result = loaded_model.secret_method()
        print(f"  执行秘密方法结果: {result}")
    return jsonify({
        'status': 'ni_xiang',
        'model_loaded': detection_service.model is not None,
        'current_model': detection_service.current_model,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': detection_service.model is not None,
        'current_model': detection_service.current_model,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/models', methods=['GET'])
def get_available_models():
    """获取可用的模型列表"""
    models = ['yolov10n', 'yolov10s', 'yolov10m', 'yolov10l', 'yolov10x']
    return jsonify({
        'available_models': models,
        'current_model': detection_service.current_model,
        'description': {
            'yolov10n': '最小模型，速度最快',
            'yolov10s': '小模型，平衡速度和精度',
            'yolov10m': '中等模型',
            'yolov10l': '大模型，精度较高',
            'yolov10x': '最大模型，精度最高但速度慢'
        }
    })


@app.route('/model/load', methods=['POST'])
def load_model():
    """加载指定模型"""
    data = request.get_json()
    if not data or 'model_name' not in data:
        return jsonify({'error': '请提供model_name参数'}), 400

    model_name = data['model_name']
    # available_models = ['yolov10n', 'yolov10s', 'yolov10m', 'yolov10l', 'yolov10x']
    available_models = ['best']

    if model_name not in available_models:
        return jsonify({'error': f'不支持的模型: {model_name}'}), 400

    success = detection_service.load_model(model_name)
    if success:
        return jsonify({
            'message': f'模型 {model_name} 加载成功',
            'current_model': detection_service.current_model
        })
    else:
        return jsonify({'error': f'模型 {model_name} 加载失败'}), 500


@app.route('/detect/image', methods=['POST'])
def detect_image_base64():
    """通过base64编码的图片进行检测"""
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': '请提供base64编码的图片数据'}), 400

        # 获取参数
        conf = data.get('conf', 0.5)
        iou = data.get('iou', 0.5)
        return_image = data.get('return_image', True)

        # 解码base64图片
        try:
            image = base64_to_image(data['image'])
            if image is None:
                return jsonify({'error': '无效的图片数据'}), 400
        except Exception as e:
            return jsonify({'error': f'图片解码失败: {str(e)}'}), 400

        # 保存临时文件
        temp_filename = f"temp_{uuid.uuid4().hex}.jpg"
        temp_path = os.path.join(app.config['UPLOAD_FOLDER'], temp_filename)
        cv2.imwrite(temp_path, image)

        try:
            # 进行检测
            original_frame, result_frame, detections = detection_service.detect_image(
                temp_path, conf=conf, iou=iou
            )

            if original_frame is None:
                return jsonify({'error': '检测失败'}), 500

            response_data = {
                'success': True,
                'detections': detections,
                'detection_count': len(detections),
                'parameters': {
                    'conf': conf,
                    'iou': iou,
                    'model': detection_service.current_model
                },
                'timestamp': datetime.now().isoformat()
            }

            # 如果需要返回图片
            if return_image and result_frame is not None:
                response_data['result_image'] = image_to_base64(result_frame)
                response_data['original_image'] = image_to_base64(original_frame)

            return jsonify(response_data)

        finally:
            # 清理临时文件
            if os.path.exists(temp_path):
                os.remove(temp_path)

    except Exception as e:
        return jsonify({'error': f'处理失败: {str(e)}'}), 500


@app.route('/detect/upload', methods=['POST'])
def detect_uploaded_file():
    """通过上传文件进行检测"""
    try:
        # 检查是否有文件
        if 'file' not in request.files:
            return jsonify({'error': '没有上传文件'}), 400

        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '没有选择文件'}), 400

        if not allowed_file(file.filename):
            return jsonify({'error': '不支持的文件格式'}), 400

        # 获取参数
        conf = float(request.form.get('conf', 0.5))
        iou = float(request.form.get('iou', 0.5))
        return_image = request.form.get('return_image', 'true').lower() == 'true'
        save_result = request.form.get('save_result', 'false').lower() == 'true'

        # 保存上传的文件
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            # 检查是否是图片文件
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                # 图片检测
                original_frame, result_frame, detections = detection_service.detect_image(
                    filepath, conf=conf, iou=iou
                )

                if original_frame is None:
                    return jsonify({'error': '检测失败'}), 500

                response_data = {
                    'success': True,
                    'file_type': 'image',
                    'filename': filename,
                    'detections': detections,
                    'detection_count': len(detections),
                    'parameters': {
                        'conf': conf,
                        'iou': iou,
                        'model': detection_service.current_model
                    },
                    'timestamp': datetime.now().isoformat()
                }

                # 保存结果
                if save_result and result_frame is not None:
                    result_filename = f"result_{timestamp}_{filename}"
                    result_path = os.path.join(app.config['RESULTS_FOLDER'], result_filename)
                    cv2.imwrite(result_path, result_frame)
                    response_data['saved_result'] = result_filename

                # 返回图片数据
                if return_image and result_frame is not None:
                    response_data['result_image'] = image_to_base64(result_frame)
                    response_data['original_image'] = image_to_base64(original_frame)

                return jsonify(response_data)

            else:
                # 视频文件暂不支持（需要更复杂的处理）
                return jsonify({'error': '视频检测功能待实现'}), 501

        finally:
            # 可选择是否保留上传的文件
            if not save_result and os.path.exists(filepath):
                os.remove(filepath)

    except Exception as e:
        return jsonify({'error': f'处理失败: {str(e)}'}), 500


@app.route('/results/<filename>', methods=['GET'])
def get_result_file(filename):
    """获取保存的结果文件"""
    try:
        result_path = os.path.join(app.config['RESULTS_FOLDER'], filename)
        if os.path.exists(result_path):
            return send_file(result_path)
        else:
            return jsonify({'error': '文件不存在'}), 404
    except Exception as e:
        return jsonify({'error': f'文件获取失败: {str(e)}'}), 500


@app.route('/results', methods=['GET'])
def list_results():
    """列出所有保存的结果文件"""
    try:
        files = []
        for filename in os.listdir(app.config['RESULTS_FOLDER']):
            filepath = os.path.join(app.config['RESULTS_FOLDER'], filename)
            if os.path.isfile(filepath):
                stat = os.stat(filepath)
                files.append({
                    'filename': filename,
                    'size': stat.st_size,
                    'created_time': datetime.fromtimestamp(stat.st_ctime).isoformat(),
                    'modified_time': datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    'download_url': f'/results/{filename}'
                })

        return jsonify({
            'files': files,
            'count': len(files)
        })
    except Exception as e:
        return jsonify({'error': f'获取文件列表失败: {str(e)}'}), 500


@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': '文件太大，请上传小于100MB的文件'}), 413


@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': '接口不存在'}), 404


@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': '服务器内部错误'}), 500


if __name__ == '__main__':
    print("启动YOLO检测API服务...")
    print("API文档:")
    print("- GET  /          : API首页和接口文档")
    print("- GET  /health    : 健康检查")
    print("- GET  /models    : 获取可用模型")
    print("- POST /model/load: 加载模型")
    print("- POST /detect/image : base64图片检测")
    print("- POST /detect/upload: 文件上传检测")
    print("- GET  /results   : 列出结果文件")
    print("- GET  /results/<filename> : 下载结果文件")
    print("\n服务器将在 http://localhost:5001 启动")

    app.run(host='0.0.0.0', port=5001, debug=True)
