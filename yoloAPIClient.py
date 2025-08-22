import requests
import base64
import json
import cv2
import numpy as np
from PIL import Image
import io


class YOLOAPIClient:
    """YOLO检测API客户端"""

    def __init__(self, base_url="http://localhost:5000"):
        self.base_url = base_url.rstrip('/')

    def health_check(self):
        """健康检查"""
        try:
            response = requests.get(f"{self.base_url}/health")
            return response.json()
        except Exception as e:
            return {"error": str(e)}

    def get_models(self):
        """获取可用模型列表"""
        try:
            response = requests.get(f"{self.base_url}/models")
            return response.json()
        except Exception as e:
            return {"error": str(e)}

    def load_model(self, model_name):
        """加载指定模型"""
        try:
            data = {"model_name": model_name}
            response = requests.post(f"{self.base_url}/model/load", json=data)
            return response.json()
        except Exception as e:
            return {"error": str(e)}

    def detect_image_file(self, image_path, conf=0.5, iou=0.5, return_image=True, save_result=False):
        """检测本地图片文件"""
        try:
            with open(image_path, 'rb') as f:
                files = {'file': f}
                data = {
                    'conf': conf,
                    'iou': iou,
                    'return_image': str(return_image).lower(),
                    'save_result': str(save_result).lower()
                }
                response = requests.post(f"{self.base_url}/detect/upload", files=files, data=data)
                return response.json()
        except Exception as e:
            return {"error": str(e)}

    def detect_image_base64(self, image_base64, conf=0.5, iou=0.5, return_image=True):
        """检测base64编码的图片"""
        try:
            data = {
                "image": image_base64,
                "conf": conf,
                "iou": iou,
                "return_image": return_image
            }
            response = requests.post(f"{self.base_url}/detect/image", json=data)
            return response.json()
        except Exception as e:
            return {"error": str(e)}

    def detect_opencv_image(self, cv_image, conf=0.5, iou=0.5, return_image=True):
        """检测OpenCV图片对象"""
        try:
            # 将OpenCV图片转换为base64
            _, buffer = cv2.imencode('.jpg', cv_image)
            image_base64 = base64.b64encode(buffer).decode('utf-8')

            return self.detect_image_base64(image_base64, conf, iou, return_image)
        except Exception as e:
            return {"error": str(e)}

    def base64_to_opencv(self, base64_string):
        """将base64字符串转换为OpenCV图片"""
        try:
            image_data = base64.b64decode(base64_string)
            nparr = np.frombuffer(image_data, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            return image
        except Exception as e:
            print(f"转换错误: {e}")
            return None

    def get_results(self):
        """获取结果文件列表"""
        try:
            response = requests.get(f"{self.base_url}/results")
            return response.json()
        except Exception as e:
            return {"error": str(e)}

    def download_result(self, filename, save_path=None):
        """下载结果文件"""
        try:
            response = requests.get(f"{self.base_url}/results/{filename}")
            if response.status_code == 200:
                if save_path is None:
                    save_path = filename
                with open(save_path, 'wb') as f:
                    f.write(response.content)
                return {"success": True, "saved_to": save_path}
            else:
                return {"error": f"下载失败: {response.status_code}"}
        except Exception as e:
            return {"error": str(e)}


def main():
    """示例用法"""
    print("YOLO API客户端示例")
    print("=" * 50)

    # 创建客户端
    client = YOLOAPIClient()

    # 1. 健康检查
    print("1. 健康检查:")
    health = client.health_check()
    print(json.dumps(health, indent=2, ensure_ascii=False))
    print()

    # 2. 获取可用模型
    print("2. 获取可用模型:")
    models = client.get_models()
    print(json.dumps(models, indent=2, ensure_ascii=False))
    print()

    # 3. 加载模型
    print("3. 加载模型 yolov10n:")
    load_result = client.load_model("yolov10n")
    print(json.dumps(load_result, indent=2, ensure_ascii=False))
    print()

    # 4. 检测图片示例（需要一个测试图片）
    test_image_path = "test_image.jpg"  # 请替换为实际的图片路径

    # 检查测试图片是否存在
    import os
    if os.path.exists(test_image_path):
        print(f"4. 检测图片: {test_image_path}")

        # 方法1: 直接上传文件
        print("方法1 - 文件上传:")
        result1 = client.detect_image_file(test_image_path, conf=0.5, iou=0.5, return_image=False)
        print(f"检测到 {result1.get('detection_count', 0)} 个对象")
        if 'detections' in result1:
            for i, detection in enumerate(result1['detections']):
                print(f"  对象{i + 1}: {detection['class_name']} (置信度: {detection['confidence']:.2f})")
        print()

        # 方法2: 使用OpenCV读取并转换为base64
        print("方法2 - OpenCV + base64:")
        cv_image = cv2.imread(test_image_path)
        if cv_image is not None:
            result2 = client.detect_opencv_image(cv_image, conf=0.5, iou=0.5, return_image=True)
            print(f"检测到 {result2.get('detection_count', 0)} 个对象")

            # 如果返回了结果图片，可以显示
            if 'result_image' in result2:
                result_img = client.base64_to_opencv(result2['result_image'])
                if result_img is not None:
                    # 显示结果（需要GUI环境）
                    # cv2.imshow('Detection Result', result_img)
                    # cv2.waitKey(0)
                    # cv2.destroyAllWindows()

                    # 或者保存结果
                    cv2.imwrite('api_result.jpg', result_img)
                    print("结果已保存为 api_result.jpg")
        print()
    else:
        print(f"4. 测试图片 {test_image_path} 不存在，跳过检测示例")
        print("请将测试图片重命名为 test_image.jpg 或修改 test_image_path 变量")
        print()

    # 5. 获取结果列表
    print("5. 获取结果文件列表:")
    results_list = client.get_results()
    if 'files' in results_list:
        print(f"共有 {len(results_list['files'])} 个结果文件:")
        for file_info in results_list['files'][:5]:  # 只显示前5个
            print(f"  - {file_info['filename']} ({file_info['size']} bytes)")
    print()


def webcam_detection_example():
    """摄像头实时检测示例"""
    print("摄像头实时检测示例")
    print("按 'q' 退出")

    client = YOLOAPIClient()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 发送到API进行检测
        result = client.detect_opencv_image(frame, conf=0.5, iou=0.5, return_image=True)

        if 'result_image' in result:
            # 显示检测结果
            result_img = client.base64_to_opencv(result['result_image'])
            if result_img is not None:
                cv2.imshow('YOLO Detection via API', result_img)
        else:
            # 如果检测失败，显示原始画面
            cv2.imshow('YOLO Detection via API', frame)
            print(f"检测失败: {result.get('error', 'Unknown error')}")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def batch_detection_example():
    """批量检测示例"""
    import glob

    print("批量检测示例")
    client = YOLOAPIClient()

    # 查找所有图片文件
    image_patterns = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    for pattern in image_patterns:
        image_files.extend(glob.glob(pattern))

    if not image_files:
        print("当前目录没有找到图片文件")
        return

    print(f"找到 {len(image_files)} 个图片文件")

    results_summary = []
    for i, image_path in enumerate(image_files):
        print(f"处理 ({i + 1}/{len(image_files)}): {image_path}")

        result = client.detect_image_file(
            image_path,
            conf=0.5,
            iou=0.5,
            return_image=False,
            save_result=True
        )

        if 'detection_count' in result:
            results_summary.append({
                'file': image_path,
                'detections': result['detection_count'],
                'objects': [det['class_name'] for det in result.get('detections', [])]
            })
            print(f"  检测到 {result['detection_count']} 个对象")
        else:
            print(f"  检测失败: {result.get('error', 'Unknown error')}")

    # 打印总结
    print("\n批量检测总结:")
    total_detections = sum(item['detections'] for item in results_summary)
    print(f"总共处理 {len(results_summary)} 个文件，检测到 {total_detections} 个对象")


if __name__ == "__main__":
    # 基本功能示例
    main()

    # 取消注释以下行来运行其他示例
    # webcam_detection_example()  # 摄像头检测
    # batch_detection_example()   # 批量检测