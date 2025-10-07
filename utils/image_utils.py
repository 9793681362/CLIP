import cv2
import numpy as np
import logging
from sklearn.cluster import KMeans

def get_dominant_colors(image, k=3):
    """获取图像主色调描述"""
    try:
        # 将图像转换为RGB并重塑为像素列表
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pixels = image_rgb.reshape(-1, 3)
        
        # 使用K-means聚类找到主要颜色
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(pixels)
        
        colors = kmeans.cluster_centers_.astype(int)
        labels = kmeans.labels_
        
        # 计算每个颜色的占比
        color_counts = np.bincount(labels)
        color_percentages = color_counts / len(labels)
        
        # 根据占比排序
        sorted_indices = np.argsort(color_percentages)[::-1]
        dominant_colors = colors[sorted_indices]
        
        # 将RGB值转换为颜色名称描述
        color_descriptions = []
        for color in dominant_colors:
            desc = rgb_to_color_name(color)
            color_descriptions.append(desc)
        
        return ", ".join(color_descriptions[:2])  # 返回前两个主要颜色
        
    except Exception as e:
        logging.error(f"Error getting dominant colors: {e}")
        return "unknown colors"

def rgb_to_color_name(rgb):
    """将RGB值转换为颜色名称"""
    r, g, b = rgb
    
    # 简单的颜色映射
    if r > 200 and g > 200 and b > 200:
        return "white"
    elif r < 50 and g < 50 and b < 50:
        return "black"
    elif r > 150 and g < 100 and b < 100:
        return "red"
    elif r < 100 and g > 150 and b < 100:
        return "green"
    elif r < 100 and g < 100 and b > 150:
        return "blue"
    elif r > 150 and g > 150 and b < 100:
        return "yellow"
    elif r > 150 and g < 100 and b > 150:
        return "purple"
    elif r < 100 and g > 150 and b > 150:
        return "cyan"
    elif r > 150 and g > 100 and b < 100:
        return "orange"
    elif r > 100 and g > 100 and b > 100:
        if r > g and r > b:
            return "reddish"
        elif g > r and g > b:
            return "greenish"
        else:
            return "bluish"
    else:
        return "gray"

def calculate_brightness(image):
    """计算图像平均亮度"""
    try:
        # 转换为灰度图
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # 计算平均亮度 (0-255范围)
        brightness = np.mean(gray)
        
        # 转换为0-1范围
        return float(brightness / 255.0)
        
    except Exception as e:
        logging.error(f"Error calculating brightness: {e}")
        return 0.5  # 默认中等亮度

def calculate_saturation(image):
    """计算图像平均饱和度"""
    try:
        # 转换为HSV色彩空间
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # 提取饱和度通道 (S通道)
        saturation_channel = hsv[:, :, 1]
        
        # 计算平均饱和度 (0-255范围)
        avg_saturation = np.mean(saturation_channel)
        
        # 转换为0-1范围
        return float(avg_saturation / 255.0)
        
    except Exception as e:
        logging.error(f"Error calculating saturation: {e}")
        return 0.5  # 默认中等饱和度

def estimate_color_temperature(image):
    """估计图像色温"""
    try:
        # 转换为RGB
        if image.shape[2] == 3:
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            rgb_image = image
        
        # 计算RGB平均值
        r_avg = np.mean(rgb_image[:, :, 0])
        g_avg = np.mean(rgb_image[:, :, 1])  
        b_avg = np.mean(rgb_image[:, :, 2])
        
        # 简化的色温估计算法
        # 基于蓝色和红色的比值
        if r_avg == 0:
            r_avg = 1  # 避免除零
        
        ratio = b_avg / r_avg
        
        # 映射到色温范围 (2000K - 10000K)
        if ratio > 1.2:
            temperature = 7000 + (ratio - 1.2) * 1500  # 偏冷
        elif ratio < 0.8:
            temperature = 3000 - (0.8 - ratio) * 1000   # 偏暖
        else:
            temperature = 5500  # 中性
        
        # 限制在合理范围内
        temperature = max(2000, min(10000, temperature))
        
        return int(temperature)
        
    except Exception as e:
        logging.error(f"Error estimating color temperature: {e}")
        return 6500  # 默认日光色温

def analyze_image_composition(image):
    """分析图像构图特征"""
    try:
        height, width = image.shape[:2]
        
        # 计算图像的方向
        if width > height * 1.3:
            orientation = "landscape"
        elif height > width * 1.3:
            orientation = "portrait"
        else:
            orientation = "square"
        
        # 简单的对比度计算
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contrast = np.std(gray)
        
        # 边缘密度
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (height * width)
        
        return {
            "orientation": orientation,
            "contrast": float(contrast),
            "edge_density": float(edge_density),
            "aspect_ratio": float(width / height)
        }
        
    except Exception as e:
        logging.error(f"Error analyzing image composition: {e}")
        return {
            "orientation": "unknown",
            "contrast": 0.0,
            "edge_density": 0.0,
            "aspect_ratio": 1.0
        }