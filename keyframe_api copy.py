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
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 初始化 Flask 应用
app = Flask(__name__)
# 定义一个安全的临时上传目录，用于存放原始视频文件
UPLOAD_FOLDER = './uploads'
# 定义最终保存关键帧图片的目录
SAVE_FOLDER = 'C:/Users/rick1/Desktop/app/re-plan-api/media/cover'

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SAVE_FOLDER'] = SAVE_FOLDER

# 确保上传和保存目录存在，并创建所有父目录
Path(app.config['UPLOAD_FOLDER']).mkdir(parents=True, exist_ok=True)
Path(app.config['SAVE_FOLDER']).mkdir(parents=True, exist_ok=True)


class KeyFrameExtractor:
    def __init__(self):
        """
        初始化关键帧提取器，不使用数据库。
        """
        # 初始化模型
        self._init_models()
        
        # 提取参数
        self.brightness_threshold = 80  # 亮度阈值，低于此值认为是暗场景
        self.human_confidence_threshold = 0.5  # 人物检测置信度阈值
        self.frame_interval = 3  # 每3帧检测一次，避免过于密集
        
        logging.info("KeyFrameExtractor initialized without database functionality.")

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

    def _save_frame(self, frame: np.ndarray, video_name: str, frame_idx: int, save_dir: str) -> str:
        """
        将帧保存到指定的目录。
        """
        self.output_dir = Path(save_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = int(time.time() * 1000)
        filename = f"{Path(video_name).stem}_{frame_idx}_{timestamp}.jpg"
        frame_path = self.output_dir / filename
        cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        logging.info(f"Saved keyframe to: {frame_path}")
        return str(frame_path)

    def extract_keyframes(self, video_path: str, save_dir: str, max_frames: int = 200) -> List[Dict]:
        """
        从视频中提取最优秀的单个关键帧。
        
        Args:
            video_path: 视频文件路径
            save_dir: 关键帧的保存目录
            max_frames: 最大处理帧数（避免视频过长处理时间太久）
            
        Returns:
            包含单个最佳关键帧信息的列表，如果没有找到则返回空列表。
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        video_name = Path(video_path).stem
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise Exception(f"Cannot open video file: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        best_score = -1
        best_frame_data = None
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
                    # 评分公式
                    score = human_count * human_confidence * (1 - brightness / 255)

                    if score > best_score:
                        embedding = self._extract_clip_embedding(frame)
                        best_score = score
                        best_frame_data = {
                            'frame_number': frame_count,
                            'timestamp': timestamp,
                            'brightness': brightness,
                            'human_count': human_count,
                            'human_confidence': human_confidence,
                            'embedding': embedding,
                            'frame_array': frame
                        }

                frame_count += 1
                processed_frames += 1

        finally:
            cap.release()

        extracted_frames = []
        if best_frame_data:
            # 保存最佳帧到指定的 SAVE_FOLDER
            frame_path = self._save_frame(best_frame_data['frame_array'], video_name, best_frame_data['frame_number'], save_dir)
            file_size = os.path.getsize(frame_path)
            
            # 生成返回数据
            extracted_frames.append({
                'frame_number': best_frame_data['frame_number'],
                'timestamp': best_frame_data['timestamp'],
                'brightness': best_frame_data['brightness'],
                'human_count': best_frame_data['human_count'],
                'human_confidence': best_frame_data['human_confidence'],
                'frame_path': frame_path,
                'file_size': file_size,
                'embedding_dim': best_frame_data['embedding'].shape[0],
                'embedding': best_frame_data['embedding'].tolist()
            })

        return extracted_frames

# 初始化关键帧提取器
extractor = KeyFrameExtractor()

@app.route('/extract_keyframes', methods=['POST'])
def extract_keyframes_endpoint():
    """
    处理视频上传和关键帧提取的API接口。
    
    该接口现在支持一次性上传多个视频文件。
    """
    if 'videos' not in request.files:
        return jsonify({"success": False, "error": "No video files found. Please use the 'videos' key for uploading multiple files."}), 400

    files = request.files.getlist('videos')
    if not files or files[0].filename == '':
        return jsonify({"success": False, "error": "No selected files"}), 400

    results = []
    
    for file in files:
        video_path = None
        
        try:
            # 保存上传的视频文件到临时目录
            filename = secure_filename(file.filename)
            video_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(video_path)
            
            # 提取关键帧，并传入指定的保存目录
            keyframes = extractor.extract_keyframes(video_path, save_dir=app.config['SAVE_FOLDER'], max_frames=200)

            # 构造每个视频的响应数据
            results.append({
                "video_filename": filename,
                "extracted_count": len(keyframes),
                "keyframes": keyframes
            })
            
        except FileNotFoundError as e:
            logging.error(f"File not found: {e}")
            results.append({"video_filename": filename, "error": f"File not found: {e}"})
        except Exception as e:
            logging.error(f"An error occurred with file {filename}: {e}", exc_info=True)
            results.append({"video_filename": filename, "error": "An internal server error occurred"})
        finally:
            # 确保删除所有临时视频文件，无论是否发生错误
            if video_path and os.path.exists(video_path):
                os.remove(video_path)
                logging.info(f"Removed temporary video file: {video_path}")

    # 构造最终的批量响应数据
    response_data = {
        "success": True,
        "results": results
    }
    
    return jsonify(response_data)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5002, debug=True)
