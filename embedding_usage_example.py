#!/usr/bin/env python3
"""
视频Embedding使用示例
演示如何使用CLIP embedding进行视频相似度搜索
"""

import requests
import numpy as np
import json

class VideoEmbeddingClient:
    def __init__(self, base_url="http://localhost:5001"):
        self.base_url = base_url
    
    def analyze_video(self, video_path):
        """分析视频并获取embedding"""
        response = requests.post(
            f"{self.base_url}/analyze_video",
            json={"video_path": video_path},
            timeout=300
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get("success"):
            return result["data"]
        else:
            raise Exception(f"Analysis failed: {result.get('error')}")
    
    def get_text_embedding(self, text):
        """获取文本embedding"""
        response = requests.post(
            f"{self.base_url}/get_text_embedding",
            json={"text": text},
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get("success"):
            return result["data"]["embedding"]
        else:
            raise Exception(f"Text embedding failed: {result.get('error')}")
    
    def compute_similarity(self, embedding1, embedding2):
        """计算两个embedding的相似度"""
        response = requests.post(
            f"{self.base_url}/compute_similarity",
            json={"embedding1": embedding1, "embedding2": embedding2},
            timeout=30
        )
        response.raise_for_status()
        result = response.json()
        
        if result.get("success"):
            return result["data"]["similarity"]
        else:
            raise Exception(f"Similarity computation failed: {result.get('error')}")

def main():
    """使用示例"""
    client = VideoEmbeddingClient()
    
    # 示例1: 分析视频并获取embedding
    print("=== 视频分析示例 ===")
    video_path = "/path/to/your/video.mp4"  # 替换为实际视频路径
    
    try:
        result = client.analyze_video(video_path)
        video_embedding = result["video_embedding"]
        
        print(f"视频: {result['video_title']}")
        print(f"场景: {result['clip_scene']}")
        print(f"Embedding维度: {result['embedding_dim']}")
        print(f"Embedding (前10个值): {video_embedding[:10]}")
        
    except Exception as e:
        print(f"视频分析失败: {e}")
        return
    
    # 示例2: 获取文本embedding
    print("\n=== 文本Embedding示例 ===")
    search_texts = [
        "a person walking outdoors",
        "indoor office scene",
        "nature landscape with trees",
        "people dancing at a party"
    ]
    
    text_embeddings = {}
    for text in search_texts:
        try:
            embedding = client.get_text_embedding(text)
            text_embeddings[text] = embedding
            print(f"文本: '{text}' -> Embedding维度: {len(embedding)}")
        except Exception as e:
            print(f"获取文本embedding失败 '{text}': {e}")
    
    # 示例3: 计算视频与文本的相似度
    print("\n=== 相似度计算示例 ===")
    for text, text_embedding in text_embeddings.items():
        try:
            similarity = client.compute_similarity(video_embedding, text_embedding)
            print(f"视频 vs '{text}': {similarity:.4f}")
        except Exception as e:
            print(f"相似度计算失败: {e}")
    
    # 示例4: 视频相似度搜索模拟
    print("\n=== 视频相似度搜索模拟 ===")
    
    # 假设我们有多个视频的embedding
    video_database = {
        "video1.mp4": video_embedding,  # 当前分析的视频
        # 这里可以添加更多视频的embedding
    }
    
    # 用户搜索查询
    search_query = "outdoor scene with person"
    try:
        query_embedding = client.get_text_embedding(search_query)
        
        print(f"搜索查询: '{search_query}'")
        results = []
        
        for video_name, v_embedding in video_database.items():
            similarity = client.compute_similarity(query_embedding, v_embedding)
            results.append((video_name, similarity))
        
        # 按相似度排序
        results.sort(key=lambda x: x[1], reverse=True)
        
        print("搜索结果 (按相似度排序):")
        for video_name, similarity in results:
            print(f"  {video_name}: {similarity:.4f}")
            
    except Exception as e:
        print(f"搜索失败: {e}")

def django_integration_example():
    """Django集成示例"""
    print("\n=== Django集成示例代码 ===")
    
    django_code = '''
# Django模型示例
from django.db import models
import json

class Video(models.Model):
    title = models.CharField(max_length=200)
    file_path = models.CharField(max_length=500)
    duration = models.FloatField()
    scene = models.CharField(max_length=100)
    embedding = models.JSONField()  # 存储embedding向量
    created_at = models.DateTimeField(auto_now_add=True)
    
    def save_clip_analysis(self, analysis_result):
        """保存CLIP分析结果"""
        self.duration = analysis_result['video_duration']
        self.scene = analysis_result['clip_scene']
        self.embedding = analysis_result['video_embedding']
        self.save()
    
    @classmethod
    def search_similar_videos(cls, query_text, top_k=10):
        """搜索相似视频"""
        from your_app.utils import VideoEmbeddingClient
        
        client = VideoEmbeddingClient()
        query_embedding = client.get_text_embedding(query_text)
        
        results = []
        for video in cls.objects.all():
            similarity = client.compute_similarity(
                query_embedding, 
                video.embedding
            )
            results.append((video, similarity))
        
        # 返回相似度最高的top_k个视频
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

# Django视图示例
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json

@csrf_exempt
def upload_and_analyze_video(request):
    if request.method == 'POST':
        video_file = request.FILES['video']
        
        # 保存视频文件
        video_path = save_uploaded_video(video_file)
        
        # 调用CLIP分析
        client = VideoEmbeddingClient()
        analysis_result = client.analyze_video(video_path)
        
        # 保存到数据库
        video = Video.objects.create(
            title=video_file.name,
            file_path=video_path
        )
        video.save_clip_analysis(analysis_result)
        
        return JsonResponse({
            'success': True,
            'video_id': video.id,
            'analysis': analysis_result
        })

@csrf_exempt
def search_videos(request):
    if request.method == 'POST':
        data = json.loads(request.body)
        query = data.get('query', '')
        
        # 搜索相似视频
        similar_videos = Video.search_similar_videos(query, top_k=10)
        
        results = []
        for video, similarity in similar_videos:
            results.append({
                'id': video.id,
                'title': video.title,
                'scene': video.scene,
                'similarity': similarity
            })
        
        return JsonResponse({
            'query': query,
            'results': results
        })
    '''
    
    print(django_code)

if __name__ == "__main__":
    main()
    django_integration_example()