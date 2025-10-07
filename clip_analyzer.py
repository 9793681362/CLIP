import torch
import clip
import logging
import numpy as np
from PIL import Image
from utils.model_loader import load_emotion_model, load_human_detection_model

class ClipAnalyzer:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info(f"Using device: {self.device}")
        
        try:
            self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
            logging.info("CLIP model loaded successfully")
        except Exception as e:
            logging.error(f"Failed to load CLIP model: {e}")
            raise
        
        try:
            self.emotion_model = load_emotion_model()
            logging.info("Emotion model loaded successfully.")
        except Exception as e:
            logging.warning(f"Failed to load emotion model: {e}. Emotion analysis will be skipped.")
            self.emotion_model = None

        try:
            self.human_detector = load_human_detection_model()
            logging.info("Human detection model loaded successfully.")
        except Exception as e:
            logging.warning(f"Failed to load human detection model: {e}. Human detection will be skipped.")
            self.human_detector = None
        
        # 预定义标签
        self.scene_labels = [
            "indoor scene", "outdoor scene", "nature landscape", "urban environment",
            "beach scene", "mountain view", "office interior", "home interior",
            "street view", "park scene", "building exterior", "room interior"
        ]
        
        self.action_labels = [
            "walking", "running", "sitting", "standing",
            "dancing", "talking", "playing", "working",
            "eating", "sleeping", "reading", "driving"
        ]
        
        self.general_tags = [
            "person", "people", "animal", "car", "building", "tree", "water",
            "food", "technology", "sports", "music", "art", "nature", "city",
            "indoor", "outdoor", "day", "night", "sunny", "cloudy"
        ]

    def analyze_frame(self, pil_image: Image.Image):
        """分析视频帧并返回CLIP相关结果"""
        try:
            # 预处理图像（只做一次）
            preprocessed = self.preprocess(pil_image).unsqueeze(0).to(self.device)
            
            # 提取图像embedding
            image_embedding = self._extract_image_embedding(preprocessed)
            if image_embedding is None:
                image_embedding = np.zeros(512)  # 如果提取失败，使用零向量
                
            # 获取顶部标签（用于后续的描述生成）
            top_tags = self._get_top_tags(preprocessed)
            
            # 执行其他分析
            human_count, character_desc = self._detect_humans(pil_image)
            
            return {
                "scene": self._classify_scene(preprocessed),
                "emotion": self._analyze_emotion(pil_image),
                "character": character_desc,
                "human_count": human_count,
                "main_action": self._classify_action(preprocessed),
                "subject_desc": self._generate_description(top_tags),  # 使用已经计算好的top_tags
                "top_tags": top_tags,
                "image_embedding": image_embedding.tolist(),  # 转换为列表以便JSON序列化
                "embedding_dim": image_embedding.shape[0],
            }
            
        except Exception as e:
            logging.error(f"Error in analyze_frame: {e}", exc_info=True)
            return self._get_default_results()

    def _classify_scene(self, preprocessed_image):
        """场景分类"""
        try:
            scene_texts = clip.tokenize(self.scene_labels).to(self.device)
            with torch.no_grad():
                logits_per_image, _ = self.model(preprocessed_image, scene_texts)
                probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]
                scene_idx = probs.argmax()
                confidence = probs[scene_idx]
                
                if confidence > 0.3:  # 置信度阈值
                    return self.scene_labels[scene_idx]
                else:
                    return "general scene"
        except Exception as e:
            logging.error(f"Error in scene classification: {e}")
            return "unknown scene"

    def _classify_action(self, preprocessed_image):
        """动作分类"""
        try:
            action_texts = clip.tokenize(self.action_labels).to(self.device)
            with torch.no_grad():
                logits_per_image, _ = self.model(preprocessed_image, action_texts)
                probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]
                action_idx = probs.argmax()
                confidence = probs[action_idx]
                
                if confidence > 0.2:  # 动作识别的置信度阈值可以低一些
                    return self.action_labels[action_idx]
                else:
                    return "general activity"
        except Exception as e:
            logging.error(f"Error in action classification: {e}")
            return "unknown action"

    def _analyze_emotion(self, pil_image):
        """情感分析"""
        try:
            if self.emotion_model is None:
                logging.debug("Emotion model not available, returning neutral.")
                return "neutral"
            
            # 使用图像分类模型进行情感分析
            results = self.emotion_model(pil_image)
            if results and len(results) > 0:
                # 将通用分类结果映射到情感
                emotion_mapping = {
                    "happy": "positive", "sad": "negative", "angry": "negative",
                    "surprised": "positive", "fear": "negative", "neutral": "neutral"
                }
                label = results[0].get('label', 'neutral').lower()
                return emotion_mapping.get(label, "neutral")
            return "neutral"
        except Exception as e:
            logging.error(f"Error in emotion analysis: {e}", exc_info=True)
            return "neutral"

    def _detect_humans(self, pil_image):
        """检测人物并生成描述"""
        try:
            if self.human_detector is None:
                logging.debug("Human detection model not available, returning no detection.")
                return 0, "no detection model available"
            
            # 转换PIL Image为numpy array
            img_array = np.array(pil_image)
            results = self.human_detector(img_array)
            
            # 统计人数
            human_count = 0
            descriptors = []
            
            # 处理检测结果
            if hasattr(results[0], 'boxes') and results[0].boxes is not None:
                boxes = results[0].boxes.xyxy.cpu().numpy()
                classes = results[0].boxes.cls.cpu().numpy()
                confidences = results[0].boxes.conf.cpu().numpy()
                
                for i, (box, cls, conf) in enumerate(zip(boxes, classes, confidences)):
                    # 假设人物类别ID为0
                    if int(cls) == 0 and conf > 0.5:  
                        human_count += 1
                        x1, y1, x2, y2 = box
                        height = y2 - y1
                        width = x2 - x1
                        
                        # 位置描述
                        center_x = (x1 + x2) / 2
                        img_width = pil_image.width
                        
                        if center_x < img_width / 3:
                            position = "left"
                        elif center_x > 2 * img_width / 3:
                            position = "right"
                        else:
                            position = "center"
                        
                        # 大小描述
                        img_height = pil_image.height
                        relative_height = height / img_height
                        
                        if relative_height > 0.6:
                            size_desc = "large"
                        elif relative_height > 0.3:
                            size_desc = "medium"
                        else:
                            size_desc = "small"
                        
                        descriptors.append(f"{size_desc} person at {position}")
            
            character_desc = ", ".join(descriptors) if descriptors else "no humans detected"
            return human_count, character_desc
            
        except Exception as e:
            logging.error(f"Error in human detection: {e}", exc_info=True)
            return 0, "detection failed"

    def _generate_description(self, top_tags):
        """生成图像描述，基于已经计算好的top_tags"""
        try:
            if len(top_tags) >= 3:
                return f"A scene containing {top_tags[0]}, {top_tags[1]} and {top_tags[2]}"
            elif len(top_tags) >= 2:
                return f"A scene with {top_tags[0]} and {top_tags[1]}"
            elif len(top_tags) >= 1:
                return f"A scene featuring {top_tags[0]}"
            else:
                return "A general scene"
        except Exception as e:
            logging.error(f"Error generating description: {e}", exc_info=True)
            return "analysis failed"

    def _extract_image_embedding(self, preprocessed_image):
        """提取图像的CLIP embedding向量"""
        try:
            with torch.no_grad():
                image_features = self.model.encode_image(preprocessed_image)
                # 归一化embedding向量
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                return image_features.squeeze(0).cpu().numpy()
        except Exception as e:
            logging.error(f"Error extracting image embedding: {e}", exc_info=True)
            return None

    def analyze_multiple_frames(self, pil_images):
        """分析多个帧并返回平均embedding"""
        try:
            embeddings = []
            for pil_image in pil_images:
                preprocessed = self.preprocess(pil_image).unsqueeze(0).to(self.device)
                embedding = self._extract_image_embedding(preprocessed)
                
                # 检查嵌入是否成功生成
                if embedding is not None:
                    embeddings.append(embedding)
            
            if embeddings:
                # 计算所有成功提取的帧的平均embedding
                avg_embedding = np.mean(embeddings, axis=0)
                # 重新归一化
                norm = np.linalg.norm(avg_embedding)
                if norm == 0:
                    # 如果平均后仍是零向量，则返回零向量，并记录警告
                    logging.warning("All extracted embeddings were zero vectors.")
                    return np.zeros(512)
                else:
                    avg_embedding = avg_embedding / norm
                    return avg_embedding
            else:
                # 如果没有任何帧成功提取嵌入，则返回全零向量并记录警告
                logging.warning("No embeddings could be extracted for any frames.")
                return np.zeros(512)
                
        except Exception as e:
            # 捕获异常后，记录错误并返回全零向量
            logging.error(f"Error in analyze_multiple_frames: {e}", exc_info=True)
            return np.zeros(512)

    def get_text_embedding(self, text):
        """获取文本的CLIP embedding，用于文本-视频相似度搜索"""
        try:
            text_tokens = clip.tokenize([text]).to(self.device)
            with torch.no_grad():
                text_features = self.model.encode_text(text_tokens)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                return text_features.squeeze(0).cpu().numpy()
        except Exception as e:
            logging.error(f"Error getting text embedding: {e}", exc_info=True)
            return np.zeros(512)  # 返回零向量

    def compute_similarity(self, embedding1, embedding2):
        """计算两个embedding之间的余弦相似度"""
        try:
            # 转换为numpy数组（如果不是的话）
            if isinstance(embedding1, list):
                embedding1 = np.array(embedding1)
            if isinstance(embedding2, list):
                embedding2 = np.array(embedding2)
            
            # 计算余弦相似度
            # 确保embedding不是全零向量，否则会除以零
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            if norm1 == 0 or norm2 == 0:
                logging.warning("One or both embeddings are zero vectors, similarity cannot be computed.")
                return 0.0

            similarity = np.dot(embedding1, embedding2) / (norm1 * norm2)
            return float(similarity)
        except Exception as e:
            logging.error(f"Error computing similarity: {e}", exc_info=True)
            return 0.0

    def _get_top_tags(self, preprocessed_image, top_k=5):
        """获取顶部标签"""
        try:
            if not isinstance(preprocessed_image, torch.Tensor):
                raise ValueError("preprocessed_image must be a torch Tensor")
                
            text_tokens = clip.tokenize(self.general_tags).to(self.device)
            
            with torch.no_grad():
                logits_per_image, _ = self.model(preprocessed_image, text_tokens)
                probs = logits_per_image.softmax(dim=-1).cpu().numpy()[0]
            
            # 获取top_k个标签
            top_indices = probs.argsort()[-top_k:][::-1]
            top_tags = []
            
            for idx in top_indices:
                if probs[idx] > 0.1:  # 置信度阈值
                    top_tags.append(self.general_tags[idx])
            
            return top_tags if top_tags else ["general"]
            
        except Exception as e:
            logging.error(f"Error getting top tags: {e}", exc_info=True)
            return ["general"]

    def _get_default_results(self):
        """返回默认结果"""
        return {
            "scene": "unknown",
            "emotion": "neutral",
            "character": "no detection",
            "human_count": 0,
            "main_action": "unknown",
            "subject_desc": "analysis failed",
            "top_tags": ["general"],
            "image_embedding": [0.0] * 512,  # 使用全零列表
            "embedding_dim": 512,
        }