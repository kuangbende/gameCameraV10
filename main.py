import sys

import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QMessageBox, QFileDialog
from PyQt5.QtCore import QThread, pyqtSignal
from ultralytics import YOLOv10
from UiMain import UiMainWindow  # 导入自定义的UI界面类
import time
import os


class DetectionThread(QThread):
    """
    检测线程类 - 继承自QThread，用于在后台执行目标检测任务
    避免UI界面在检测过程中卡顿
    """
    # 定义信号：用于向主线程传递检测结果
    frame_received = pyqtSignal(np.ndarray, np.ndarray, list)  # 参数：原始帧, 检测后的帧, 检测结果列表
    finished_signal = pyqtSignal()  # 线程完成信号

    def __init__(self, model, source, conf, iou, parent=None):
        """
        初始化检测线程
        Args:
            model: YOLO模型对象
            source: 输入源（图片路径、视频路径或摄像头索引）
            conf: 置信度阈值
            iou: IoU阈值
            parent: 父对象
        """
        super().__init__(parent)
        self.model = model  # YOLO检测模型
        self.source = source  # 输入源
        self.conf = conf  # 置信度阈值
        self.iou = iou  # IoU阈值
        self.running = True  # 线程运行标志

    def run(self):
        """
        线程主函数 - 执行实际的检测任务
        根据输入源类型（图片/视频/摄像头）进行不同的处理
        """
        try:
            # 判断输入源类型：整数（摄像头）或视频文件
            if isinstance(self.source, int) or self.source.endswith(('.mp4', '.avi', '.mov')):
                # 处理视频或摄像头输入
                cap = cv2.VideoCapture(self.source)

                while self.running and cap.isOpened():
                    ret, frame = cap.read()  # 读取一帧
                    if not ret:
                        break  # 视频结束或读取失败

                    # 保存原始帧的副本
                    original_frame = frame.copy()

                    # 使用YOLO模型进行目标检测
                    results = self.model(frame, conf=self.conf, iou=self.iou)
                    # 在图像上绘制检测结果（边框、标签等）
                    annotated_frame = results[0].plot()

                    # 提取检测结果信息
                    detections = []
                    for result in results:
                        for box in result.boxes:
                            class_id = int(box.cls)  # 类别ID
                            class_name = self.model.names[class_id]  # 类别名称
                            confidence = float(box.conf)  # 置信度
                            x, y, w, h = box.xywh[0].tolist()  # 边框中心坐标和宽高
                            detections.append((class_name, confidence, x, y))

                    # 发送信号到主线程，传递检测结果
                    # 注意：OpenCV使用BGR格式，PyQt使用RGB格式，需要转换
                    self.frame_received.emit(
                        cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB),
                        cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                        detections
                    )

                    # 控制帧率，避免处理过快
                    time.sleep(0.03)  # 约30fps

                cap.release()  # 释放视频捕获对象

            else:
                # 处理静态图片输入
                frame = cv2.imread(self.source)
                if frame is not None:
                    original_frame = frame.copy()
                    # 对图片进行检测
                    results = self.model(frame, conf=self.conf, iou=self.iou)
                    annotated_frame = results[0].plot()

                    # 提取检测结果
                    detections = []
                    for result in results:
                        for box in result.boxes:
                            class_id = int(box.cls)
                            class_name = self.model.names[class_id]
                            confidence = float(box.conf)
                            x, y, w, h = box.xywh[0].tolist()
                            detections.append((class_name, confidence, x, y))

                    # 发送检测结果
                    self.frame_received.emit(
                        cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB),
                        cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                        detections
                    )

        except Exception as e:
            print(f"Detection error: {e}")  # 打印错误信息
        finally:
            self.finished_signal.emit()  # 发送完成信号

    def stop(self):
        """停止线程运行"""
        self.running = False


class MainWindow(UiMainWindow):
    """
    主窗口类 - 继承自UiMainWindow（自定义UI类）
    负责处理用户界面交互和检测任务管理
    """

    def __init__(self):
        """初始化主窗口"""
        super().__init__()

        # 初始化类属性
        self.model = None  # YOLO模型对象
        self.detection_thread = None  # 检测线程对象
        self.current_image = None  # 当前显示的图像
        self.current_result = None  # 当前检测结果
        self.video_writer = None  # 视频写入器（用于保存检测后的视频）
        self.is_camera_running = False  # 摄像头运行状态标志
        self.is_video_running = False  # 视频检测运行状态标志
        self.last_detection_result = None  # 保存最后一次检测结果（用于保存功能）

        # 连接UI按钮的点击事件到对应的处理函数
        self.image_btn.clicked.connect(self.detect_image)  # 图片检测按钮
        self.video_btn.clicked.connect(self.detect_video)  # 视频检测按钮
        self.camera_btn.clicked.connect(self.detect_camera)  # 摄像头检测按钮
        self.stop_btn.clicked.connect(self.stop_detection)  # 停止检测按钮
        self.save_btn.clicked.connect(self.save_result)  # 保存结果按钮

        # 加载YOLO模型
        self.load_model()

    def load_model(self):
        """
        加载YOLO模型
        从UI的下拉框中获取模型名称，然后加载对应的模型文件
        针对PyTorch 2.6的安全限制进行处理
        """
        try:
            import torch
            # 方法1：添加安全全局变量（推荐）
            try:
                from ultralytics.nn.tasks import YOLOv10DetectionModel
                torch.serialization.add_safe_globals([YOLOv10DetectionModel])
            except ImportError:
                pass  # 如果导入失败，使用方法2

            model_name = self.model_combo.currentText()  # 从UI获取选择的模型名称

            # 尝试正常加载模型
            try:
                self.model = YOLOv10(f"{model_name}.pt")  # 加载模型（自动下载或使用本地文件）
            except Exception as load_error:
                # 如果正常加载失败，尝试使用weights_only=False（仅对可信模型）
                print(f"正常加载失败，尝试使用weights_only=False: {load_error}")

                # 临时修改torch.load的默认行为
                original_load = torch.load

                def safe_load(*args, **kwargs):
                    if 'weights_only' not in kwargs:
                        kwargs['weights_only'] = False
                    return original_load(*args, **kwargs)

                torch.load = safe_load
                try:
                    self.model = YOLOv10(f"{model_name}.pt")
                finally:
                    torch.load = original_load  # 恢复原始函数

            self.update_status(f"模型 {model_name} 加载成功")

        except Exception as e:
            # 模型加载失败时显示错误对话框
            error_msg = f"模型加载失败: {str(e)}\n\n可能的解决方案:\n1. 使用较旧版本的PyTorch\n2. 确保模型文件来源可信\n3. 手动下载模型文件"
            QMessageBox.critical(self, "错误", error_msg)
            self.update_status("模型加载失败")

    def detect_image(self):
        """
        图片检测功能
        打开文件对话框选择图片，然后启动检测线程进行处理
        """
        # 检查是否有正在运行的检测任务
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.warning(self, "警告", "请先停止当前检测任务")
            return

        # 打开文件选择对话框
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)")

        if file_path:
            self.clear_results()  # 清除之前的结果

            # 读取并显示原始图片
            self.current_image = cv2.imread(file_path)
            self.current_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            self.display_image(self.original_image_label, self.current_image)

            # 创建并启动检测线程
            conf = self.confidence_spinbox.value()  # 获取置信度阈值
            iou = self.iou_spinbox.value()  # 获取IoU阈值
            self.detection_thread = DetectionThread(self.model, file_path, conf, iou)

            # 连接线程信号到对应的处理函数
            self.detection_thread.frame_received.connect(self.on_frame_received)
            self.detection_thread.finished_signal.connect(self.on_detection_finished)

            self.detection_thread.start()  # 启动线程

            self.update_status(f"正在检测图片: {os.path.basename(file_path)}")

    def detect_video(self):
        """
        视频检测功能
        选择视频文件，创建视频写入器用于保存结果，然后启动检测
        """
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.warning(self, "警告", "请先停止当前检测任务")
            return

        # 选择视频文件
        file_path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "", "视频文件 (*.mp4 *.avi *.mov)")

        if file_path:
            self.clear_results()
            self.is_video_running = True

            # 获取视频属性（用于创建输出视频）
            cap = cv2.VideoCapture(file_path)
            frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  # 视频宽度
            frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # 视频高度
            fps = cap.get(cv2.CAP_PROP_FPS)  # 帧率
            cap.release()

            # 创建保存目录和文件路径
            save_dir = "results"
            os.makedirs(save_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")  # 时间戳
            save_path = os.path.join(save_dir, f"result_{timestamp}.mp4")

            # 创建视频写入器
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 视频编码格式
            self.video_writer = cv2.VideoWriter(save_path, fourcc, fps, (frame_width, frame_height))

            # 创建并启动检测线程
            conf = self.confidence_spinbox.value()
            iou = self.iou_spinbox.value()
            self.detection_thread = DetectionThread(self.model, file_path, conf, iou)
            self.detection_thread.frame_received.connect(self.on_frame_received)
            self.detection_thread.finished_signal.connect(self.on_detection_finished)
            self.detection_thread.start()

            self.update_status(f"正在检测视频: {os.path.basename(file_path)}")

    def detect_camera(self):
        """
        摄像头实时检测功能
        使用默认摄像头（索引0）进行实时目标检测
        """
        if self.detection_thread and self.detection_thread.isRunning():
            QMessageBox.warning(self, "警告", "请先停止当前检测任务")
            return

        self.clear_results()
        self.is_camera_running = True

        # 创建检测线程（使用摄像头索引0）
        conf = self.confidence_spinbox.value()
        iou = self.iou_spinbox.value()
        self.detection_thread = DetectionThread(self.model, 0, conf, iou)
        self.detection_thread.frame_received.connect(self.on_frame_received)
        self.detection_thread.finished_signal.connect(self.on_detection_finished)
        self.detection_thread.start()

        self.update_status("正在从摄像头检测...")

    def stop_detection(self):
        """
        停止当前的检测任务
        安全地终止检测线程并释放相关资源
        """
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()  # 设置停止标志
            self.detection_thread.quit()  # 退出线程
            self.detection_thread.wait()  # 等待线程完全结束

        # 释放视频写入器
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None

        # 重置状态标志
        self.is_camera_running = False
        self.is_video_running = False
        self.update_status("检测已停止")

    def on_frame_received(self, original_frame, result_frame, detections):
        """
        处理从检测线程接收到的帧数据
        Args:
            original_frame: 原始图像帧
            result_frame: 标注后的结果帧
            detections: 检测结果列表
        """
        # 在UI中显示原始图像和检测结果图像
        self.display_image(self.original_image_label, original_frame)
        self.display_image(self.result_image_label, result_frame)

        # 保存当前结果帧（用于后续保存功能）
        self.last_detection_result = result_frame

        # 更新检测结果表格
        self.clear_results()  # 先清除旧结果
        for class_name, confidence, x, y in detections:
            self.add_detection_result(class_name, confidence, x, y)

        # 如果是视频检测，将当前帧写入到输出视频文件
        if self.video_writer:
            # 注意：需要将RGB格式转回BGR格式用于视频写入
            self.video_writer.write(cv2.cvtColor(result_frame, cv2.COLOR_RGB2BGR))

    def on_detection_finished(self):
        """
        检测任务完成后的处理
        根据不同的检测模式更新状态信息
        """
        if self.video_writer:
            # 视频检测完成
            self.video_writer.release()
            self.video_writer = None
            self.update_status("视频检测完成，结果已保存")
        elif self.is_camera_running:
            # 摄像头检测停止
            self.update_status("摄像头检测已停止")
        else:
            # 图片检测完成
            self.update_status("图片检测完成")

    def save_result(self):
        """
        保存检测结果
        将当前的检测结果保存为图片文件
        """
        # 检查是否有可保存的结果
        if not hasattr(self, 'last_detection_result') or self.last_detection_result is None:
            QMessageBox.warning(self, "警告", "没有可保存的检测结果")
            return

        # 创建保存目录
        save_dir = "results"
        os.makedirs(save_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        if self.is_camera_running or self.is_video_running:
            # 对于实时检测，保存当前帧的截图
            save_path = os.path.join(save_dir, f"snapshot_{timestamp}.jpg")
            cv2.imwrite(save_path, cv2.cvtColor(self.last_detection_result, cv2.COLOR_RGB2BGR))
            self.update_status(f"截图已保存: {save_path}")
        else:
            # 对于图片检测，保存检测结果
            save_path = os.path.join(save_dir, f"result_{timestamp}.jpg")
            cv2.imwrite(save_path, cv2.cvtColor(self.last_detection_result, cv2.COLOR_RGB2BGR))
            self.update_status(f"检测结果已保存: {save_path}")

    def closeEvent(self, event):
        """
        窗口关闭事件处理
        确保在关闭应用程序时安全地停止所有检测任务
        """
        self.stop_detection()  # 停止所有检测任务
        event.accept()  # 接受关闭事件


if __name__ == "__main__":
    # 程序入口点
    app = QApplication(sys.argv)

    # 设置应用程序样式为Fusion（现代化外观）
    app.setStyle("Fusion")

    # 创建并显示主窗口
    window = MainWindow()
    window.show()

    # 启动应用程序事件循环
    sys.exit(app.exec_())
