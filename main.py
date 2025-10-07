import logging
import os
from flask import Flask, request, jsonify
from video_processor import VideoProcessor

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("clip_api.log"),
        logging.StreamHandler()
    ]
)

app = Flask(__name__)

# 初始化视频处理器
try:
    processor = VideoProcessor()
    logging.info("VideoProcessor initialized successfully")
except Exception as e:
    logging.error(f"Failed to initialize VideoProcessor: {e}")
    processor = None

@app.route("/health", methods=["GET"])
def health_check():
    """健康检查接口"""
    return jsonify({
        "status": "healthy",
        "processor_ready": processor is not None
    })

@app.route("/get_text_embedding", methods=["POST"])
def get_text_embedding():
    """获取文本的CLIP embedding"""
    logging.info("Received request for /get_text_embedding")
    
    if processor is None:
        return jsonify({"error": "Video processor not initialized"}), 500
    
    try:
        if not request.json:
            return jsonify({"error": "Expected JSON payload"}), 400
        
        data = request.json
        text = data.get("text")
        
        if not text:
            return jsonify({"error": "Missing text parameter"}), 400
        
        logging.info(f"Getting embedding for text: {text}")
        embedding = processor.analyzer.get_text_embedding(text)
        
        return jsonify({
            "success": True,
            "data": {
                "text": text,
                "embedding": embedding.tolist(),
                "embedding_dim": len(embedding)
            }
        })
    
    except Exception as e:
        logging.error(f"Error getting text embedding: {e}", exc_info=True)
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/compute_similarity", methods=["POST"])
def compute_similarity():
    """计算两个embedding之间的相似度"""
    logging.info("Received request for /compute_similarity")
    
    if processor is None:
        return jsonify({"error": "Video processor not initialized"}), 500
    
    try:
        if not request.json:
            return jsonify({"error": "Expected JSON payload"}), 400
        
        data = request.json
        embedding1 = data.get("embedding1")
        embedding2 = data.get("embedding2")
        
        if not embedding1 or not embedding2:
            return jsonify({"error": "Missing embedding1 or embedding2 parameter"}), 400
        
        similarity = processor.analyzer.compute_similarity(embedding1, embedding2)
        
        return jsonify({
            "success": True,
            "data": {
                "similarity": similarity
            }
        })
    
    except Exception as e:
        logging.error(f"Error computing similarity: {e}", exc_info=True)
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.route("/analyze_video", methods=["POST"])
def analyze_video():
    """视频分析接口"""
    logging.info("Received request for /analyze_video")
    
    if processor is None:
        return jsonify({"error": "Video processor not initialized"}), 500
    
    try:
        # 检查请求数据
        if not request.json:
            logging.error("No JSON payload in request")
            return jsonify({"error": "Expected JSON payload"}), 400
        
        data = request.json
        video_path = data.get("video_path")
        
        if not video_path:
            logging.error("Missing video_path parameter")
            return jsonify({"error": "Missing video_path parameter"}), 400
        
        # 检查文件是否存在
        if not os.path.exists(video_path):
            logging.error(f"Video file not found: {video_path}")
            return jsonify({"error": f"Video file not found: {video_path}"}), 404
        
        logging.info(f"Processing video: {video_path}")
        result = processor.process_video(video_path)
        logging.info(f"Processing finished for video: {video_path}")
        
        return jsonify({
            "success": True,
            "data": result
        })
    
    except Exception as e:
        logging.error(f"Error processing video: {e}", exc_info=True)
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    logging.info("Starting CLIP API server...")
    app.run(host="0.0.0.0", port=5001, debug=False, threaded=True)