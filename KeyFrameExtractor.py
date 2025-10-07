import os
import cv2
import torch
import clip
import logging
import numpy as np
from PIL import Image
from pathlib import Path
import json
import time
from typing import List, Tuple, Dict, Optional
from ultralytics import YOLO

class KeyFrameExtractor:
    def __init__(self, output_dir: str = "./keyframes"):
        """
        初始化关键帧提取器，不使用数据库。
        
        Args:
            output_dir: 关键帧保存目录
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # 初始化模型
        self._init_models()
        
        # 提取参数
        self.brightness_threshold = 80  # 亮度阈值，低于此值认为是暗场景
        self.human_confidence_threshold = 0.5  # 人物检测置信度阈值
        self.frame_interval = 30  # 每30帧检测一次，避免过于密集
        
        logging.info(f"KeyFrameExtractor initialized, output dir: {self.output_dir}")

    def _init_models(self):
        """初始化所需的模型"""
        try:
            # 初始化CLIP模型
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=self.device)
            logging.info(f"CLIP model loaded on {self.device}")
            
            # 初始化YOLO人物检测模型
            self.yolo_model = YOLO("yolov8n.pt")
            logging.info("YOLO model loaded successfully")
            
        except Exception as e:
            logging.error(f"Error initializing models: {e}")
            raise

    def _detect_humans_in_frame(self, frame: np.ndarray) -> Tuple[int, float]:
        """
        检测帧中的人物数量和最高置信度
        
        Args:
            frame: 输入帧
            
        Returns:
            (human_count, max_confidence)
        """
        try:
            results = self.yolo_model(frame, verbose=False)
            
            human_count = 0
            max_confidence = 0.0
            
            if results and len(results) > 0:
                result = results[0]
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes
                    classes = boxes.cls.cpu().numpy()
                    confidences = boxes.conf.cpu().numpy()
                    
                    # YOLO中人物的类别ID通常是0
                    human_mask = classes == 0
                    human_confidences = confidences[human_mask]
                    
                    # 只统计置信度大于阈值的人物
                    valid_humans = human_confidences[human_confidences >= self.human_confidence_threshold]
                    human_count = len(valid_humans)
                    max_confidence = float(np.max(human_confidences)) if len(human_confidences) > 0 else 0.0
            
            return human_count, max_confidence
            
        except Exception as e:
            logging.warning(f"Error in human detection: {e}")
            return 0, 0.0

    def _calculate_brightness(self, frame: np.ndarray) -> float:
        """
        计算帧的平均亮度
        
        Args:
            frame: 输入帧
            
        Returns:
            亮度值 (0-255)
        """
        try:
            # 转换为灰度图像
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            # 计算平均亮度
            brightness = np.mean(gray)
            return float(brightness)
        except Exception as e:
            logging.warning(f"Error calculating brightness: {e}")
            return 0.0

    def _extract_clip_embedding(self, frame: np.ndarray) -> np.ndarray:
        """
        提取帧的CLIP embedding
        
        Args:
            frame: 输入帧 (BGR格式)
            
        Returns:
            CLIP embedding向量
        """
        try:
            # BGR转RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)
            
            # 预处理并获取embedding
            preprocessed = self.clip_preprocess(pil_image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                image_features = self.clip_model.encode_image(preprocessed)
                # 归一化
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                return image_features.squeeze(0).cpu().numpy()
                
        except Exception as e:
            logging.warning(f"Error extracting CLIP embedding: {e}")
            return np.zeros(512)

    def _save_frame(self, frame: np.ndarray, video_name: str, frame_idx: int) -> str:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time() * 1000)
        filename = f"{Path(video_name).stem}_{frame_idx}_{timestamp}.jpg"
        frame_path = self.output_dir / filename
        cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"Saved frame to: {frame_path}")
        return str(frame_path)

    def extract_keyframes(self, video_path: str, max_frames: int = 20) -> List[Dict]:
        """
        从视频中提取关键帧。
        
        Args:
            video_path: 视频文件路径
            max_frames: 最大处理帧数（避免视频过长处理时间太久）
            
        Returns:
            包含所有关键帧信息的列表
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        video_name = Path(video_path).stem
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise Exception(f"Cannot open video file: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        keyframes = []
        frame_count = 0
        processed_frames = 0

        try:
            while cap.isOpened() and processed_frames < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                # 每隔一定帧数处理一次
                if frame_count % self.frame_interval != 0:
                    frame_count += 1
                    continue

                timestamp = frame_count / fps if fps > 0 else 0
                human_count, human_confidence = self._detect_humans_in_frame(frame)
                brightness = self._calculate_brightness(frame)

                # 判断是否满足关键帧条件：有检测到人物且亮度合格
                if human_count > 0 and brightness < self.brightness_threshold:
                    embedding = self._extract_clip_embedding(frame)
                    
                    frame_path = self._save_frame(frame, video_name, frame_count)
                    file_size = os.path.getsize(frame_path)
                    
                    keyframe_data = {
                        'frame_number': frame_count,
                        'timestamp': timestamp,
                        'brightness': brightness,
                        'human_count': human_count,
                        'human_confidence': human_confidence,
                        'frame_path': frame_path,
                        'file_size': file_size,
                        'embedding_dim': embedding.shape[0],
                        'embedding': embedding.tolist()  # 确保返回的是列表，便于JSON序列化
                    }
                    keyframes.append(keyframe_data)
                    logging.info(f"Keyframe extracted at frame {frame_count}")

                frame_count += 1
                processed_frames += 1

        finally:
            cap.release()
        
        return keyframes

# 使用示例
if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    # 初始化提取器
    # 确保这个路径正确
    extractor = KeyFrameExtractor(output_dir=r"C:\Users\rick1\Desktop\app\re-plan-api\media\cover")
    
    # 替换为你的视频文件的实际路径
    video_path = r"C:\Users\rick1\Desktop\my_video.mp4" 
    
    try:
        # 你可以适当增加 max_frames 来处理更长的视频
        keyframes = extractor.extract_keyframes(video_path, max_frames=200) 
        
        if keyframes:
            print(f"Successfully extracted {len(keyframes)} keyframes.")
            # 打印包含嵌入向量的完整数据
            for kf in keyframes:
                print(json.dumps(kf, indent=2))
        else:
            print("No keyframes found matching the criteria.")
            
    except FileNotFoundError as e:
        print(f"错误：{e}")
    except Exception as e:
        logging.error(f"Error: {e}")
