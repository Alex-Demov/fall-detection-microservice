# src/schemas/service_output.py
import datetime as dt
from typing import List, Optional
from pydantic import BaseModel, Field

class HealthCheck(BaseModel):
    """Модель ответа для проверки работоспособности сервиса"""
    status_code: int = Field(description="HTTP статус код")
    datetime: dt.datetime = Field(description="Временная метка проверки")

class GetClassesOutput(BaseModel):
    """Модель ответа со списком поддерживаемых классов"""
    classes: List[str] = Field(default=["Standing", "Lying"], description="Список распознаваемых классов")

class PoseKeypoints(BaseModel):
    """Координаты 17 ключевых точек скелета (COCO формат)"""
    nose: Optional[List[float]] = None
    left_eye: Optional[List[float]] = None
    right_eye: Optional[List[float]] = None
    left_ear: Optional[List[float]] = None
    right_ear: Optional[List[float]] = None
    left_shoulder: Optional[List[float]] = None
    right_shoulder: Optional[List[float]] = None
    left_elbow: Optional[List[float]] = None
    right_elbow: Optional[List[float]] = None
    left_wrist: Optional[List[float]] = None
    right_wrist: Optional[List[float]] = None
    left_hip: Optional[List[float]] = None
    right_hip: Optional[List[float]] = None
    left_knee: Optional[List[float]] = None
    right_knee: Optional[List[float]] = None
    left_ankle: Optional[List[float]] = None
    right_ankle: Optional[List[float]] = None

class InferenceResult(BaseModel):
    """Модель данных одного обнаруженного объекта"""
    class_name: str = Field(description="Определенный класс (Standing/Lying)")
    track_id: Optional[int] = Field(default=None, description="ID трекинга объекта")
    x: int = Field(description="Координата X центра объекта")
    y: int = Field(description="Координата Y центра объекта")
    width: int = Field(description="Ширина ограничивающей рамки")
    height: int = Field(description="Высота ограничивающей рамки")
    keypoints: Optional[PoseKeypoints] = Field(default=None, description="Ключевые точки скелета")

class DetectedAndClassifiedObject(BaseModel):
    """Итоговая модель ответа для метода image_inference"""
    object_bbox: Optional[List[InferenceResult]] = Field(description="Список обнаруженных объектов")
    check_image: bool = Field(default=False, description="Флаг необходимости проверки (аномальная геометрия)")