import torch
import logging
from transformers import pipeline

def load_emotion_model():
    """加载情感分析模型"""
    try:
        logging.info("Loading emotion model...")
        # 修正：对于图像分析，应该使用图像分类模型而不是文本情感模型
        emotion_pipeline = pipeline(
            "image-classification",
            model="google/vit-base-patch16-224",  # 使用Vision Transformer进行图像分类
            device=0 if torch.cuda.is_available() else -1,
        )
        logging.info("Emotion model loaded successfully")
        return emotion_pipeline
    except Exception as e:
        logging.warning(f"Primary emotion model loading failed: {e}")
        try:
            # 备用方案
            emotion_pipeline = pipeline(
                "image-classification",
                model="microsoft/beit-base-patch16-224",
                device=-1,  # 强制使用CPU
            )
            logging.info("Backup emotion model loaded successfully")
            return emotion_pipeline
        except Exception as e2:
            logging.error(f"Backup emotion model also failed: {e2}")
            return None

def load_human_detection_model():
    """加载人物检测模型（基于YOLOv8）"""
    try:
        logging.info("Loading human detection model...")
        from ultralytics import YOLO
        
        # 尝试加载不同大小的YOLO模型
        model_options = ["yolov8n.pt", "yolov8s.pt"]  # nano版本优先，然后small版本
        
        for model_name in model_options:
            try:
                model = YOLO(model_name)
                logging.info(f"Human detection model loaded successfully: {model_name}")
                return model
            except Exception as model_error:
                logging.warning(f"Failed to load {model_name}: {model_error}")
                continue
        
        # 如果所有预定义模型都失败，返回None
        logging.error("All YOLO model options failed to load")
        return None
        
    except ImportError:
        logging.error("ultralytics package not installed. Please install with: pip install ultralytics")
        return None
    except Exception as e:
        logging.error(f"Error loading human detection model: {e}")
        return None

def load_clip_model():
    """加载CLIP模型"""
    try:
        import clip
        logging.info("Loading CLIP model...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 尝试加载不同大小的CLIP模型
        clip_models = ["ViT-B/32", "ViT-B/16", "RN50"]  # 按性能和内存使用排序
        
        for model_name in clip_models:
            try:
                model, preprocess = clip.load(model_name, device=device)
                logging.info(f"CLIP model loaded successfully: {model_name} on {device}")
                return model, preprocess
            except Exception as model_error:
                logging.warning(f"Failed to load CLIP model {model_name}: {model_error}")
                continue
        
        # 如果所有模型都失败
        logging.error("All CLIP model options failed to load")
        return None, None
        
    except ImportError:
        logging.error("clip package not installed. Please install with: pip install clip-by-openai")
        return None, None
    except Exception as e:
        logging.error(f"Error loading CLIP model: {e}")
        return None, None

def get_device_info():
    """获取设备信息，用于调试"""
    device_info = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "current_device": torch.cuda.current_device() if torch.cuda.is_available() else None,
        "device_name": torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    }
    
    logging.info(f"Device info: {device_info}")
    return device_info

def validate_models():
    """验证所有模型是否正常加载"""
    logging.info("Starting model validation...")
    
    results = {
        "emotion_model": False,
        "human_detection_model": False,
        "clip_model": False,
        "device_info": get_device_info()
    }
    
    # 验证情感模型
    try:
        emotion_model = load_emotion_model()
        results["emotion_model"] = emotion_model is not None
        logging.info(f"Emotion model validation: {'PASS' if results['emotion_model'] else 'FAIL'}")
    except Exception as e:
        logging.error(f"Emotion model validation failed: {e}")
    
    # 验证人物检测模型
    try:
        human_model = load_human_detection_model()
        results["human_detection_model"] = human_model is not None
        logging.info(f"Human detection model validation: {'PASS' if results['human_detection_model'] else 'FAIL'}")
    except Exception as e:
        logging.error(f"Human detection model validation failed: {e}")
    
    # 验证CLIP模型
    try:
        clip_model, clip_preprocess = load_clip_model()
        results["clip_model"] = clip_model is not None and clip_preprocess is not None
        logging.info(f"CLIP model validation: {'PASS' if results['clip_model'] else 'FAIL'}")
    except Exception as e:
        logging.error(f"CLIP model validation failed: {e}")
    
    # 总结
    total_models = 3
    passed_models = sum([results["emotion_model"], results["human_detection_model"], results["clip_model"]])
    
    logging.info(f"Model validation summary: {passed_models}/{total_models} models loaded successfully")
    
    if passed_models == total_models:
        logging.info("All models loaded successfully! System ready.")
    else:
        logging.warning(f"Only {passed_models}/{total_models} models loaded. Some functionality may be limited.")
    
    return results

# 测试脚本
if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('model_loader_test.log')
        ]
    )
    
    print("Testing model loader...")
    validation_results = validate_models()
    
    print("\nValidation Results:")
    print(f"Emotion Model: {'✓' if validation_results['emotion_model'] else '✗'}")
    print(f"Human Detection Model: {'✓' if validation_results['human_detection_model'] else '✗'}")
    print(f"CLIP Model: {'✓' if validation_results['clip_model'] else '✗'}")
    print(f"Device: {validation_results['device_info']['device_name']}")