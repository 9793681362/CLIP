import logging
import os
import time
import cv2
import numpy as np
from PIL import Image
from utils.ffmpeg_utils import get_video_metadata, extract_key_frame
from utils.image_utils import (
    get_dominant_colors,
    calculate_brightness,
    calculate_saturation,
    estimate_color_temperature,
)
from clip_analyzer import ClipAnalyzer
import uuid
import shutil
import tempfile
from sklearn.cluster import KMeans
from scipy.spatial.distance import cosine

class VideoProcessor:
    def __init__(self):
        try:
            self.analyzer = ClipAnalyzer()
            logging.info("ClipAnalyzer initialized successfully")
        except Exception as e:
            logging.error(f"Failed to initialize ClipAnalyzer: {e}")
            raise
        
        # 创建图片保存目录
        self.image_save_dir = os.path.join(os.getcwd(), "image")
        os.makedirs(self.image_save_dir, exist_ok=True)
        logging.info(f"Image save directory created at: {self.image_save_dir}")

    def _convert_numpy_types(self, obj):
        """递归转换NumPy类型为Python原生类型"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._convert_numpy_types(item) for item in obj)
        else:
            return obj

    def _adaptive_frame_sampling(self, video_path, target_frames=3, save_frames=True):
        """
        自适应帧采样：基于视觉内容变化来选择关键帧
        新增参数 save_frames: 是否保存采样的帧到磁盘
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Failed to open video file.")
            
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        logging.info(f"Video info: total_frames={total_frames}, fps={fps}, target_frames={target_frames}")
        
        # 创建此视频专用的文件夹
        video_basename = os.path.splitext(os.path.basename(video_path))[0]
        video_frame_dir = os.path.join(self.image_save_dir, f"{video_basename}_{int(time.time())}")
        if save_frames:
            os.makedirs(video_frame_dir, exist_ok=True)
            logging.info(f"Created frame directory: {video_frame_dir}")
        
        selected_frames = []
        selected_indices = []
        saved_frame_paths = []
        
        # 策略1：如果视频帧数很少，直接均匀采样
        if total_frames <= target_frames:
            step = max(1, total_frames // target_frames)
            candidate_indices = list(range(0, total_frames, step))[:target_frames]
            logging.info(f"Short video: using uniform sampling with step={step}")
        else:
            # 策略2：均匀分布采样，确保覆盖整个视频
            candidate_indices = np.linspace(0, total_frames-1, target_frames, dtype=int).tolist()
            logging.info(f"Long video: using uniform distribution sampling")
        
        logging.info(f"Candidate frame indices: {candidate_indices[:10]}...")  # 只显示前10个
        
        prev_hist = None
        similarity_threshold = 0.85  # 提高相似度阈值，更容易选择不同的帧
        
        for i, idx in enumerate(candidate_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                logging.warning(f"Failed to read frame at index {idx}")
                continue
                
            # 计算直方图来判断帧间差异
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
            
            should_select = False
            
            if prev_hist is None:
                # 第一帧总是选择
                should_select = True
                logging.info(f"Selecting first frame at index {idx}")
            else:
                # 计算直方图相似度
                similarity = cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL)
                logging.debug(f"Frame {idx}: similarity={similarity:.3f}")
                
                # 如果相似度低于阈值，说明场景有变化，选择这一帧
                if similarity < similarity_threshold:
                    should_select = True
                    logging.info(f"Selecting frame at index {idx} due to low similarity: {similarity:.3f}")
                else:
                    # 即使相似度高，也要保证最少的帧间隔
                    if len(selected_frames) == 0 or (i - len(selected_frames)) >= (len(candidate_indices) // target_frames):
                        should_select = True
                        logging.info(f"Selecting frame at index {idx} due to interval requirement")
            
            if should_select:
                selected_frames.append(frame)
                selected_indices.append(int(idx))
                prev_hist = hist
                
                # 保存帧到磁盘
                if save_frames:
                    frame_filename = f"frame_{len(selected_frames):03d}_idx_{idx}.jpg"
                    frame_path = os.path.join(video_frame_dir, frame_filename)
                    success = cv2.imwrite(frame_path, frame)
                    if success:
                        saved_frame_paths.append(frame_path)
                        logging.info(f"Saved frame {len(selected_frames)}: {frame_path}")
                    else:
                        logging.warning(f"Failed to save frame: {frame_path}")
                
                if len(selected_frames) >= target_frames:
                    logging.info(f"Reached target frame count: {target_frames}")
                    break
        
        cap.release()
        
        logging.info(f"Frame sampling complete: selected {len(selected_frames)} frames from {total_frames} total frames")
        
        # 返回帧数据、帧索引和保存的文件路径
        if save_frames:
            logging.info(f"Total frames saved: {len(saved_frame_paths)} in {video_frame_dir}")
            return selected_frames, selected_indices, saved_frame_paths, video_frame_dir
        else:
            return selected_frames, selected_indices

    def _weighted_embedding_aggregation(self, embeddings, weights=None):
        """
        加权embedding聚合，保持更多的特征多样性
        """
        if not embeddings:
            return [0.0] * 512
            
        embeddings = np.array(embeddings)
        
        if weights is None:
            # 如果没有权重，使用基于embedding差异度的权重
            weights = self._calculate_diversity_weights(embeddings)
        
        # 加权平均
        weighted_avg = np.average(embeddings, axis=0, weights=weights)
        
        # 归一化
        norm = np.linalg.norm(weighted_avg)
        if norm != 0:
            weighted_avg = weighted_avg / norm
            
        return weighted_avg.tolist()

    def _calculate_diversity_weights(self, embeddings):
        """
        基于embedding的多样性计算权重
        """
        if len(embeddings) == 1:
            return [1.0]
            
        weights = []
        for i, emb in enumerate(embeddings):
            # 计算该embedding与其他embedding的平均距离
            distances = []
            for j, other_emb in enumerate(embeddings):
                if i != j:
                    dist = cosine(emb, other_emb)
                    distances.append(dist)
            
            # 距离越大，权重越高（更独特的内容权重更高）
            avg_distance = np.mean(distances) if distances else 0
            weights.append(1.0 + avg_distance)
        
        # 归一化权重
        weights = np.array(weights)
        weights = weights / np.sum(weights)
        return weights

    def _cluster_based_aggregation(self, embeddings, n_clusters=3):
        """
        基于聚类的embedding聚合：保留主要的几个场景特征
        """
        if len(embeddings) < n_clusters:
            return self._weighted_embedding_aggregation(embeddings)
            
        # 使用K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(embeddings)
        
        # 计算每个簇的中心和权重
        cluster_centers = []
        cluster_weights = []
        
        for i in range(n_clusters):
            cluster_mask = cluster_labels == i
            if np.any(cluster_mask):
                cluster_embeddings = np.array(embeddings)[cluster_mask]
                cluster_center = np.mean(cluster_embeddings, axis=0)
                cluster_weight = len(cluster_embeddings) / len(embeddings)  # 按簇大小加权
                
                cluster_centers.append(cluster_center)
                cluster_weights.append(cluster_weight)
        
        if not cluster_centers:
            return self._weighted_embedding_aggregation(embeddings)
            
        # 加权聚合簇中心
        final_embedding = np.average(cluster_centers, axis=0, weights=cluster_weights)
        norm = np.linalg.norm(final_embedding)
        if norm != 0:
            final_embedding = final_embedding / norm
            
        return final_embedding.tolist()

    def process_video(self, video_path, target_frames=3, aggregation_method='weighted', save_frames=True):
        """
        改进的视频处理方法
        
        Args:
            video_path (str): 视频文件路径
            target_frames (int): 目标采样帧数
            aggregation_method (str): 聚合方法 ('weighted', 'cluster', 'simple')
            save_frames (bool): 是否保存关键帧图片到磁盘
        """
        logging.info(f"Start processing video stream: {video_path}")
        
        try:
            if not os.path.exists(video_path):
                logging.error(f"Video file not found: {video_path}")
                raise FileNotFoundError(f"Video file not found: {video_path}")
            
            video_id = str(uuid.uuid4())
            metadata = get_video_metadata(video_path)
            motion_type = self._detect_motion(video_path)

            # 使用自适应帧采样（包含保存帧的功能）
            if save_frames:
                selected_frames, frame_indices, saved_frame_paths, frame_save_dir = self._adaptive_frame_sampling(
                    video_path, target_frames, save_frames=True)
                logging.info(f"Saved {len(saved_frame_paths)} frames to {frame_save_dir}")
            else:
                selected_frames, frame_indices = self._adaptive_frame_sampling(
                    video_path, target_frames, save_frames=False)
                saved_frame_paths = []
                frame_save_dir = None
            
            if not selected_frames:
                logging.warning("No frames could be extracted.")
                return None

            all_results = []
            
            for i, (frame, frame_idx) in enumerate(zip(selected_frames, frame_indices)):
                try:
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(frame_rgb)
                    
                    # 调用 ClipAnalyzer 分析该帧
                    clip_results = self.analyzer.analyze_frame(pil_img)
                    image_features = self._calculate_image_features(frame)
                    
                    # 收集该帧的完整分析结果
                    frame_analysis = {
                        "frame_number": int(frame_idx),  # 确保是Python int
                        "clip_results": clip_results,
                        "image_features": image_features,
                        # 新增：如果保存了帧，记录对应的文件路径
                        "saved_frame_path": saved_frame_paths[i] if i < len(saved_frame_paths) else None,
                    }
                    all_results.append(frame_analysis)
                    logging.info(f"Analyzed frame {i+1}/{len(selected_frames)} (original frame {frame_idx})")
                    
                except Exception as e:
                    logging.warning(f"Failed to analyze frame {frame_idx}: {e}")
            
            if not all_results:
                logging.warning("No frames could be successfully analyzed.")
                return None

            # --- 改进的聚合策略 ---
            # 收集所有有效的embedding
            embeddings = []
            valid_results = []
            
            for res in all_results:
                if res['clip_results']['image_embedding'] is not None:
                    embeddings.append(res['clip_results']['image_embedding'])
                    valid_results.append(res)
            
            if not embeddings:
                logging.warning("No valid embeddings found.")
                return None
                
            # 根据选择的聚合方法处理embedding
            if aggregation_method == 'cluster':
                final_embedding = self._cluster_based_aggregation(embeddings)
            elif aggregation_method == 'weighted':
                final_embedding = self._weighted_embedding_aggregation(embeddings)
            else:  # 'simple'
                avg_embedding = np.mean(embeddings, axis=0)
                norm = np.linalg.norm(avg_embedding)
                if norm != 0:
                    avg_embedding = avg_embedding / norm
                final_embedding = avg_embedding.tolist()
            
            # 聚合其他语义信息（使用多数投票或加权方式）
            aggregated_semantics = self._aggregate_semantic_info(valid_results)
            
            # 聚合图像特征
            aggregated_image_features = self._aggregate_image_features(valid_results)
            
            # 构建结果，确保所有类型都是JSON可序列化的
            result = {
                "video_id": str(video_id),
                "video_filepath": str(video_path),
                "video_duration": float(metadata.get("duration", 0)),
                "video_resolution": str(metadata.get("resolution", "unknown")),
                "video_upload_time": int(time.time()),
                "video_format": str(metadata.get("format", "unknown")),
                "video_size": int(os.path.getsize(video_path)),
                "clip_scene": str(aggregated_semantics["scene"]),
                "clip_emotion": str(aggregated_semantics["emotion"]),
                "clip_character": str(aggregated_semantics["character"]),
                "dominant_color_desc": str(aggregated_image_features["dominant_color_desc"]),
                "avg_brightness": float(aggregated_image_features["avg_brightness"]),
                "avg_saturation": float(aggregated_image_features["avg_saturation"]),
                "avg_temperature": float(aggregated_image_features["avg_temperature"]),
                "clip_top_tags": [str(tag) for tag in aggregated_semantics["top_tags"]],
                "clip_human_count": int(aggregated_semantics["human_count"]),
                "clip_main_action": str(aggregated_semantics["main_action"]),
                "clip_motion_type": str(motion_type),
                "clip_subject_desc": str(aggregated_semantics["subject_desc"]),
                "video_embedding": [float(x) for x in final_embedding],
                "embedding_dim": int(len(final_embedding)),
                "analyzed_frame_count": int(len(valid_results)),
                "aggregation_method": str(aggregation_method),
                "sampled_frame_indices": [int(idx) for idx in frame_indices],
                # 新增：记录保存的帧信息
                "frames_saved": bool(save_frames),
                "saved_frames_dir": str(frame_save_dir) if frame_save_dir else None,
                "saved_frame_paths": [str(path) for path in saved_frame_paths] if saved_frame_paths else [],
                "saved_frame_count": int(len(saved_frame_paths)) if saved_frame_paths else 0,
            }
            
            # 使用转换方法确保所有嵌套的NumPy类型都被转换
            result = self._convert_numpy_types(result)
            
            logging.info(f"Video processing complete for: {video_path}")
            logging.info(f"Final embedding norm: {np.linalg.norm(final_embedding):.4f}")
            if save_frames:
                logging.info(f"Frames saved to: {frame_save_dir}")
            return result

        except Exception as e:
            logging.error(f"Error processing video {video_path}: {e}", exc_info=True)
            raise

    # 其余方法保持不变...
    def _aggregate_semantic_info(self, valid_results):
        """聚合语义信息 - 确保返回Python原生类型"""
        scenes = [res['clip_results']['scene'] for res in valid_results]
        emotions = [res['clip_results']['emotion'] for res in valid_results]
        characters = [res['clip_results']['character'] for res in valid_results]
        actions = [res['clip_results']['main_action'] for res in valid_results]
        subject_descs = [res['clip_results']['subject_desc'] for res in valid_results]
        human_counts = [res['clip_results']['human_count'] for res in valid_results]
        
        # 收集所有tags
        all_tags = []
        for res in valid_results:
            if res['clip_results']['top_tags']:
                all_tags.extend(res['clip_results']['top_tags'])
        
        # 统计tag频率
        from collections import Counter
        tag_counter = Counter(all_tags)
        top_tags = [tag for tag, count in tag_counter.most_common(5)]
        
        return {
            "scene": str(max(set(scenes), key=scenes.count) if scenes else "unknown"),
            "emotion": str(max(set(emotions), key=emotions.count) if emotions else "neutral"),
            "character": str(max(set(characters), key=characters.count) if characters else "unknown"),
            "main_action": str(max(set(actions), key=actions.count) if actions else "unknown"),
            "subject_desc": str(max(set(subject_descs), key=subject_descs.count) if subject_descs else "unknown"),
            "human_count": int(np.mean(human_counts)) if human_counts else 0,
            "top_tags": [str(tag) for tag in top_tags],
        }
    
    def _aggregate_image_features(self, valid_results):
        """聚合图像特征 - 确保返回Python原生类型"""
        brightnesses = [res['image_features']['avg_brightness'] for res in valid_results]
        saturations = [res['image_features']['avg_saturation'] for res in valid_results]
        temperatures = [res['image_features']['avg_temperature'] for res in valid_results]
        colors = [res['image_features']['dominant_color_desc'] for res in valid_results]
        
        return {
            "avg_brightness": float(np.mean(brightnesses)) if brightnesses else 0.0,
            "avg_saturation": float(np.mean(saturations)) if saturations else 0.0,
            "avg_temperature": float(np.mean(temperatures)) if temperatures else 6500.0,
            "dominant_color_desc": str(max(set(colors), key=colors.count) if colors else "unknown"),
        }

    def _calculate_image_features(self, frame):
        """计算图像特征"""
        try:
            features = {
                "dominant_color_desc": get_dominant_colors(frame),
                "avg_brightness": calculate_brightness(frame),
                "avg_saturation": calculate_saturation(frame),
                "avg_temperature": estimate_color_temperature(frame),
            }
            return features
        except Exception as e:
            logging.error(f"Error calculating image features: {e}")
            return {
                "dominant_color_desc": "unknown",
                "avg_brightness": 0.0,
                "avg_saturation": 0.0,
                "avg_temperature": 6500,
            }

    def _detect_motion(self, video_path):
        """检测视频中的运动"""
        logging.info(f"Starting motion detection for video: {video_path}")
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                logging.warning("Failed to open video for motion detection")
                return "unknown"

            ret, prev_frame = cap.read()
            if not ret:
                logging.warning("Failed to read first frame for motion detection")
                cap.release()
                return "static"

            prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
            prev_gray = cv2.GaussianBlur(prev_gray, (21, 21), 0)

            motion_scores = []
            frame_count = 0
            max_frames = 30

            while cap.isOpened() and frame_count < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.GaussianBlur(gray, (21, 21), 0)

                frame_diff = cv2.absdiff(prev_gray, gray)
                thresh = cv2.threshold(frame_diff, 25, 255, cv2.THRESH_BINARY)[1]
                
                motion_score = np.sum(thresh) / (thresh.shape[0] * thresh.shape[1])
                motion_scores.append(motion_score)

                prev_gray = gray
                frame_count += 1

            cap.release()

            if not motion_scores:
                return "static"

            avg_motion = float(np.mean(motion_scores))  # 确保是Python float
            max_motion = float(np.max(motion_scores))   # 确保是Python float

            logging.info(f"Motion analysis - avg: {avg_motion:.2f}, max: {max_motion:.2f}")

            if avg_motion > 50 or max_motion > 100:
                return "dynamic"
            elif avg_motion > 20:
                return "moderate"
            else:
                return "static"

        except Exception as e:
            logging.error(f"Error in motion detection: {e}")
            return "unknown"