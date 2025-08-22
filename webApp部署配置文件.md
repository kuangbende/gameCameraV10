# requirements.txt
flask==2.3.3
flask-cors==4.0.0
opencv-python==4.8.1.78
ultralytics==8.0.196
numpy==1.24.3
pillow==10.0.1
werkzeug==2.3.7
gunicorn==21.2.0
flask_cors==6.0.1

# config.py - 配置文件
import os

class Config:
    """基础配置"""
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'your-secret-key'
    UPLOAD_FOLDER = os.environ.get('UPLOAD_FOLDER') or 'uploads'
    RESULTS_FOLDER = os.environ.get('RESULTS_FOLDER') or 'results'
    MAX_CONTENT_LENGTH = int(os.environ.get('MAX_CONTENT_LENGTH', 100 * 1024 * 1024))  # 100MB
    
    # YOLO模型配置
    DEFAULT_MODEL = os.environ.get('DEFAULT_MODEL') or 'yolov10n'
    MODELS_DIR = os.environ.get('MODELS_DIR') or 'models'
    
    # API配置
    API_HOST = os.environ.get('API_HOST') or '0.0.0.0'
    API_PORT = int(os.environ.get('API_PORT', 5000))
    DEBUG = os.environ.get('FLASK_ENV') == 'development'

class DevelopmentConfig(Config):
    """开发环境配置"""
    DEBUG = True

class ProductionConfig(Config):
    """生产环境配置"""
    DEBUG = False
    
    # 生产环境安全配置
    SESSION_COOKIE_SECURE = True
    SESSION_COOKIE_HTTPONLY = True
    WTF_CSRF_ENABLED = True

config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}

# wsgi.py - WSGI入口文件
import os
from app import create_app

# 创建应用实例
config_name = os.environ.get('FLASK_ENV', 'default')
app = create_app(config_name)

if __name__ == "__main__":
    app.run()

# Dockerfile
"""
FROM python:3.9-slim

WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 复制requirements文件并安装Python依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 复制应用代码
COPY . .

# 创建必要的目录
RUN mkdir -p uploads results models

# 设置环境变量
ENV FLASK_APP=wsgi.py
ENV FLASK_ENV=production

# 暴露端口
EXPOSE 5000

# 启动命令
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "4", "--timeout", "120", "wsgi:app"]
"""

# docker-compose.yml
"""
version: '3.8'

services:
  yolo-api:
    build: .
    ports:
      - "5000:5000"
    volumes:
      - ./uploads:/app/uploads
      - ./results:/app/results
      - ./models:/app/models
    environment:
      - FLASK_ENV=production
      - DEFAULT_MODEL=yolov10n
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:5000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
    depends_on:
      - yolo-api
    restart: unless-stopped
"""

# nginx.conf - Nginx配置
"""
events {
    worker_connections 1024;
}

http {
    upstream yolo_api {
        server yolo-api:5000;
    }

    server {
        listen 80;
        client_max_body_size 100M;

        location / {
            proxy_pass http://yolo_api;
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            proxy_timeout 120s;
        }

        location /static/ {
            alias /app/static/;
            expires 1y;
            add_header Cache-Control "public, immutable";
        }
    }
}
"""

# app_factory.py - 应用工厂模式
from flask import Flask
from flask_cors import CORS
from config import config
import os

def create_app(config_name='default'):
    """应用工厂函数"""
    app = Flask(__name__)
    
    # 加载配置
    app.config.from_object(config[config_name])
    
    # 初始化扩展
    CORS(app)
    
    # 确保必要的文件夹存在
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
    os.makedirs(app.config.get('MODELS_DIR', 'models'), exist_ok=True)
    
    # 注册蓝图
    from api.routes import api_bp
    app.register_blueprint(api_bp)
    
    return app

# api/routes.py - API路由模块
from flask import Blueprint, request, jsonify, send_file, current_app
import os
from datetime import datetime
from services.detection_service import YOLODetectionService

api_bp = Blueprint('api', __name__)

# 全局检测服务实例
detection_service = YOLODetectionService()

@api_bp.route('/', methods=['GET'])
def index():
    return jsonify({
        'message': 'YOLO Detection API',
        'version': '1.0',
        'status': 'running'
    })

@api_bp.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': detection_service.model is not None,
        'current_model': detection_service.current_model,
        'timestamp': datetime.now().isoformat()
    })

# 其他路由...（与原始代码相同）

# services/detection_service.py - 检测服务模块
# (YOLODetectionService类的代码)

# start.sh - 启动脚本
"""
#!/bin/bash

# 设置环境变量
export FLASK_APP=wsgi.py
export FLASK_ENV=production

# 创建必要的目录
mkdir -p uploads results models

# 启动应用
if [ "$1" = "dev" ]; then
    echo "启动开发环境..."
    export FLASK_ENV=development
    python wsgi.py
elif [ "$1" = "prod" ]; then
    echo "启动生产环境..."
    gunicorn --bind 0.0.0.0:5000 --workers 4 --timeout 120 wsgi:app
else
    echo "使用方法: ./start.sh [dev|prod]"
    echo "  dev  - 开发环境"
    echo "  prod - 生产环境"
fi
"""

# systemd服务文件 - /etc/systemd/system/yolo-api.service
"""
[Unit]
Description=YOLO Detection API
After=network.target

[Service]
User=www-data
Group=www-data
WorkingDirectory=/opt/yolo-api
Environment=PATH=/opt/yolo-api/venv/bin
ExecStart=/opt/yolo-api/venv/bin/gunicorn --bind 0.0.0.