# src/routers/api_inference_image/router.py
import time
from fastapi import APIRouter, File, UploadFile, Request
from src.schemas.service_config import ServiceConfig
from src.tools.logging_tools import get_logger
from src.schemas.service_output import DetectedAndClassifiedObject
from src.routers.api_check_model_loaded.router import check_model_loaded

logger = get_logger()
service_config_python = ServiceConfig.from_json_file(r'.\src\configs\service_config.json')

router = APIRouter(tags=["Detection Inferences"])

@router.post(
    "/image_inference",
    summary="Выполнение инференса и эвристической фильтрации",
    response_model=DetectedAndClassifiedObject
)
async def inference(
        request: Request,
        use_cuda: bool = service_config_python.detectors_params.use_cuda,
        image: UploadFile = File(...),
):
    start = time.time()
    
    # 1. Проверка загрузки модели
    model_check = await check_model_loaded(request)
    if not model_check:
        logger.warning("Попытка инференса: модель не загружена в память")
        return DetectedAndClassifiedObject(object_bbox=None, check_image=False)

    model = request.app.state.model
    if use_cuda:
        model.change_device(device='cuda')

    # 2. Инференс нейросети YOLO
    results, width, height = model.predict(image=image, conf=model.confidence, iou=model.iou)
    
    # 3. Парсинг результатов
    detected_objects = model.get_points(results=results)
    
    need_check = False
    
    # 4. Эвристическая фильтрация ложных срабатываний
    if detected_objects:
        min_width, min_height = width * 0.2, height * 0.2
        max_width, max_height = width * 0.8, height * 0.8

        for obj in detected_objects:
            w, h = obj.width, obj.height
            kpts = obj.keypoints
            
            # Проверка на аномальные габариты рамки
            if w < min_width or h < min_height or w > max_width or h > max_height:
                need_check = True
                break
                
            if not kpts:
                continue
                
            # Геометрический анализ положения плечевого пояса и таза
            l_sh, r_sh = kpts.left_shoulder, kpts.right_shoulder
            l_hip, r_hip = kpts.left_hip, kpts.right_hip
            
            if l_sh and r_sh and l_hip and r_hip:
                if obj.class_name == "Standing":
                    shoulder_y = (l_sh[1] + r_sh[1]) / 2
                    hip_y = (l_hip[1] + r_hip[1]) / 2
                    if abs(shoulder_y - hip_y) < min_height:
                        need_check = True
                        break
                        
                elif obj.class_name == "Lying":
                    shoulder_x = (l_sh[0] + r_sh[0]) / 2
                    hip_x = (l_hip[0] + r_hip[0]) / 2
                    if abs(shoulder_x - hip_x) < min_width:  
                        need_check = True
                        break
    else:
        if model.confidence < 0.6:
            need_check = True

    end = time.time()
    logger.info(f"Время выполнения инференса: {end - start:.4f} секунд")
    
    return DetectedAndClassifiedObject(object_bbox=detected_objects, check_image=need_check)
