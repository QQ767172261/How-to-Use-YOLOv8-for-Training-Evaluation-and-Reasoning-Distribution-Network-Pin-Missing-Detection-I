配网缺陷检测图像数据集，螺栓销钉缺失
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f15e6dd44c2346938487d3bff54244ea.png)

1.配网销钉缺失检测图像数据集（1200多张，voc，销钉缺失）
2.配网缺陷检测图像数据集（3000多张，voc，销钉缺失与绑扎不规范缺陷）

好的，了解了你的需求。你有两个数据集用于配网缺陷检测：

1. **配网销钉缺失检测图像数据集**（1200多张，VOC格式，销钉缺失）
2. **配网缺陷检测图像数据集**（3000多张，VOC格式，销钉缺失与绑扎不规范缺陷）

使用YOLOv8进行训练、评估和推理。以下是详细的步骤和代码。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/45385cee52c541718fa9b51fedc08a14.png)

### 项目介绍
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/62bb00222c5846288c40dfc8b6ab64c8.png)

#### 系统概述
- **软件**: PyCharm + Anaconda
- **环境**: Python=3.9, opencv-python, torch==1.9
- **功能**:
  - 支持图片检测。
  - 支持视频检测。
  - 支持调用摄像头进行实时检测。
  - 提供详细的注释和使用说明。
- **缺陷种类**:
  - 销钉缺失
  - 绑扎不规范

#### 文件结构
```
power_line_inspection/
├── main.py
├── train.py
├── evaluate.py
├── infer.py
├── datasets/
│   ├── bolt_missing/
│   │   ├── Annotations/
│   │   ├── ImageSets/
│   │   │   └── Main/
│   │   │       ├── train.txt
│   │   │       └── val.txt
│   │   └── JPEGImages/
│   └── defects/
│       ├── Annotations/
│       ├── ImageSets/
│       │   └── Main/
│       │       ├── train.txt
│       │       └── val.txt
│       └── JPEGImages/
├── best_bolt_missing.pt
├── best_defects.pt
├── requirements.txt
└── data.yaml
```

### 安装依赖项

首先，确保你已经安装了所有必要的依赖项。你可以通过以下命令安装：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容如下：
```
opencv-python
torch==1.9
ultralytics
```

### 数据集准备

假设你已经有了两个数据集，并且它们已经是VOC格式。我们需要将这些数据集转换为YOLOv5/YOLOv8所需的格式。

#### 转换VOC到YOLO格式

我们可以使用一个脚本来完成这个任务。假设我们有一个名为 `convert_voc_to_yolo.py` 的脚本。



运行上述脚本以将VOC格式的数据集转换为YOLO格式：

```bash
python convert_voc_to_yolo.py
```

### 数据集配置文件 (`data.yaml`)

创建一个 `data.yaml` 文件来配置数据集路径和类别信息。



对于第二个数据集，可以创建另一个 `data_defects.yaml` 文件：



### 训练脚本 (`train.py`)

```bash
import torch
from ultralytics import YOLO

# 设置随机种子以保证可重复性
torch.manual_seed(42)

# 定义数据集路径
dataset_config = 'data.yaml'  # 或 'data_defects.yaml'

# 加载预训练的YOLOv8n模型
model = YOLO('yolov8n.pt')

# 训练模型
results = model.train(
    data=dataset_config,
    epochs=100,
    imgsz=640,
    batch=16,
    name='bolt_missing',
    project='runs/train'
)

# 评估模型
metrics = model.val()

# 保存最佳模型权重
best_model_weights = 'runs/train/bolt_missing/weights/best.pt'
print(f"Best model weights saved to {best_model_weights}")
```



### 评估脚本 (`evaluate.py`)

```bash
from ultralytics import YOLO

# 初始化YOLOv8模型
model = YOLO('runs/train/bolt_missing/weights/best.pt')

# 评估模型
metrics = model.val()

# 打印评估结果
print(metrics)
```



### 推理脚本 (`infer.py`)

```bash
import cv2
import numpy as np
from ultralytics import YOLO
from PyQt5.QtWidgets import QApplication, QMainWindow, QFileDialog, QMessageBox, QTableWidgetItem
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer

class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.setWindowTitle("Power Line Inspection")
        self.setGeometry(100, 100, 800, 600)
        
        # 初始化YOLOv8模型
        self.model = YOLO('runs/train/bolt_missing/weights/best.pt')
        
        # 设置类别名称
        self.class_names = ['bolt_missing', 'binding_irregularity']
        
        # 创建界面元素
        self.label_display = QLabel(self)
        self.label_display.setGeometry(10, 10, 780, 400)
        
        self.button_select_image = QPushButton("Select Image", self)
        self.button_select_image.setGeometry(10, 420, 150, 30)
        self.button_select_image.clicked.connect(self.select_image)
        
        self.button_select_video = QPushButton("Select Video", self)
        self.button_select_video.setGeometry(170, 420, 150, 30)
        self.button_select_video.clicked.connect(self.select_video)
        
        self.button_start_camera = QPushButton("Start Camera", self)
        self.button_start_camera.setGeometry(330, 420, 150, 30)
        self.button_start_camera.clicked.connect(self.start_camera)
        
        self.button_stop_camera = QPushButton("Stop Camera", self)
        self.button_stop_camera.setGeometry(490, 420, 150, 30)
        self.button_stop_camera.clicked.connect(self.stop_camera)
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        self.cap = None
        self.results = []

    def select_image(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.jpg *.jpeg *.png);;All Files (*)", options=options)
        if file_path:
            self.process_image(file_path)

    def process_image(self, image_path):
        frame = cv2.imread(image_path)
        results = self.model(frame)
        annotated_frame = self.draw_annotations(frame, results)
        self.display_image(annotated_frame)
        self.results.append((image_path, annotated_frame))

    def select_video(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi);;All Files (*)", options=options)
        if file_path:
            self.process_video(file_path)

    def process_video(self, video_path):
        self.cap = cv2.VideoCapture(video_path)
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
            results = self.model(frame)
            annotated_frame = self.draw_annotations(frame, results)
            self.display_image(annotated_frame)
            self.results.append((video_path, annotated_frame))
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        self.cap.release()

    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        self.timer.start(30)

    def stop_camera(self):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.label_display.clear()

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return
        results = self.model(frame)
        annotated_frame = self.draw_annotations(frame, results)
        self.display_image(annotated_frame)
        self.results.append(('camera', annotated_frame))

    def draw_annotations(self, frame, results):
        for result in results:
            boxes = result.boxes.cpu().numpy()
            for box in boxes:
                r = box.xyxy[0].astype(int)
                cls = int(box.cls[0])
                conf = box.conf[0]
                
                label = f"{self.class_names[cls]} {conf:.2f}"
                color = (0, 255, 0)
                cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), color, 2)
                cv2.putText(frame, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        return frame

    def display_image(self, frame):
        rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        self.label_display.setPixmap(pixmap.scaled(self.label_display.width(), self.label_display.height()))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```



### 运行步骤总结

1. **克隆项目仓库**（如果有的话）：
   ```bash
   git clone https://github.com/yourusername/power_line_inspection.git
   cd power_line_inspection
   ```

2. **安装依赖项**：
   ```bash
   pip install -r requirements.txt
   ```

3. **转换数据集格式**：
   ```bash
   python convert_voc_to_yolo.py
   ```

4. **训练模型**：
   ```bash
   python train.py
   ```

5. **评估模型**：
   ```bash
   python evaluate.py
   ```

6. **运行推理界面**：
   ```bash
   python infer.py
   ```

7. **操作界面**：
   - 选择图片进行检测。
   - 选择视频进行检测。
   - 使用摄像头进行实时检测。


### 结果展示

你可以通过以下方式查看演示视频：
- 请求你提供的演示视频链接或文件。

### 总结

以上是完整的基于YOLOv8的配网缺陷检测系统的项目介绍和代码实现。该项目支持图片检测、视频检测和调用摄像头进行实时检测，并提供了详细的注释和使用说明。
