# src/routers/yolo_model_class.py
import io
import torch
from PIL import Image
from fastapi import UploadFile
from ultralytics import YOLO

from src.schemas.service_output import InferenceResult, PoseKeypoints
from src.tools.logging_tools import get_logger

logger = get_logger()

# Константы (имена точек по формату COCO, в строгом порядке вывода YOLO)
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]

class ModelYolo:
    """Обертка над нейросетевыми моделями семейства YOLO-pose"""

    def __init__(self, model_path: str, model_type: str, confidence: float, iou: float = 0.7, device: str = 'cpu') -> None:
        self.device = device
        self.model_name = model_path.split('/')[-1]
        self.model_path = f"{model_path}.{model_type}"
        self.model = YOLO(self.model_path)
        self.model_type = model_type
        self.confidence = confidence
        self.iou = iou
        logger.info(f"Модель {self.model_name} успешно инициализирована на устройстве: {self.device}")

    def change_device(self, device: str = 'cpu') -> None:
        """Переключение вычислительного устройства (CPU/GPU)"""
        if device == 'cuda' and torch.cuda.is_available():
            self.device = 'cuda'
        else:
            if device == 'cuda':
                logger.warning("CUDA недоступна в системе. Принудительный откат на CPU.")
            self.device = 'cpu'
        logger.info(f"Модель переведена на обработку через: {self.device}")

    def predict(self, image: UploadFile, conf: float = 0.6, iou: float = 0.7):
        """Выполнение инференса на входящем изображении"""
        # Безопасное чтение бинарных данных в RGB-изображение
        image_for_detect = Image.open(io.BytesIO(image.file.read())).convert('RGB')
        width, height = image_for_detect.size
        
        # Выполнение предсказания
        results = self.model.predict(
            source=image_for_detect, 
            save=False, 
            conf=conf, 
            iou=iou, 
            verbose=False, 
            device=self.device
        )
        return results, width, height

    def get_points(self, results) -> list[InferenceResult] | None:
        """Парсинг результатов детекции и формирование типизированного ответа"""
        class_names = ['Standing', 'Lying']
        detected_objects = []

        for result in results:
            if result.boxes is None or result.keypoints is None:
                continue
                
            boxes = result.boxes
            keypoints = result.keypoints
            
            for i in range(len(boxes)):
                # Координаты рамки
                xmin, ymin, xmax, ymax = boxes[i].xyxy[0].tolist()
                cls_idx = int(boxes[i].cls[0].item())
                class_name = class_names[cls_idx]
                
                # Извлечение 17 ключевых точек скелета
                current_kpts = keypoints[i].xy[0].tolist()
                
                # Элегантная сборка точек в словарь через zip (убрали хардкод)
                kp_dict = {name: kp for name, kp in zip(KEYPOINT_NAMES, current_kpts)}
                parsed_keypoints = PoseKeypoints(**kp_dict)

                # Формирование итогового объекта
                obj_result = InferenceResult(
                    class_name=class_name,
                    x=int(xmin + (xmax - xmin) / 2),
                    y=int(ymin + (ymax - ymin) / 2),
                    width=int(xmax - xmin),
                    height=int(ymax - ymin),
                    keypoints=parsed_keypoints
                )
                detected_objects.append(obj_result)

        if not detected_objects:
            logger.info("Объекты целевых классов на изображении не обнаружены.")
            return None

        return detected_objects