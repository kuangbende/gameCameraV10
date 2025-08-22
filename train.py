# coding:utf-8
# 根据实际情况更换模型
# yolov10n.yaml (nano)：轻量化模型，适合嵌入式设备，速度快但精度略低。
# yolov10s.yaml (small)：小模型，适合实时任务。
# yolov10m.yaml (medium)：中等大小模型，兼顾速度和精度。
# yolov10b.yaml (base)：基本版模型，适合大部分应用场景。
# yolov10l.yaml (large)：大型模型，适合对精度要求高的任务。

# 训练推荐方式
# torch.save(model.state_dict(), 'model_weights.pt')
# # 而不是
# torch.save(model, 'complete_model.pt')  # 不安全

# 训练推荐方式
# model = YOLOv10()  # 代码中定义架构
# model.load_state_dict(torch.load('model_weights.pt', weights_only=True))
# 而不是
# model = torch.load('complete_model.pt')  # 有安全风险


from ultralytics import YOLOv10

model_path = 'yolov10m.pt'
data_path = 'data.yaml'

if __name__ == '__main__':
    model = YOLOv10(model_path)
    results = model.train(data=data_path,
                          epochs=500,
                          batch=64,
                          device='0',
                          workers=0,
                          project='runs',
                          name='exp',
                          )
