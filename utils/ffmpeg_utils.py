import subprocess
import json
import os
import logging
import tempfile
import shlex

def get_video_metadata(video_path):
    """使用 ffprobe 获取视频元数据"""
    try:
        cmd = [
            'ffprobe',
            '-v', 'quiet',
            '-print_format', 'json',
            '-show_format',
            '-show_streams',
            video_path
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)

        video_stream = None
        for stream in data.get('streams', []):
            if stream.get('codec_type') == 'video':
                video_stream = stream
                break

        if not video_stream:
            raise ValueError("No video stream found")

        metadata = {
            'duration': float(data.get('format', {}).get('duration', 0)),
            'format': data.get('format', {}).get('format_name', 'unknown'),
            'resolution': f"{video_stream.get('width', 0)}x{video_stream.get('height', 0)}",
            'fps': eval(video_stream.get('r_frame_rate', '0/1')),
            'codec': video_stream.get('codec_name', 'unknown'),
            'bitrate': int(data.get('format', {}).get('bit_rate', 0))
        }
        return metadata

    except subprocess.CalledProcessError as e:
        logging.error(f"FFprobe command failed: {e}")
        raise ValueError(f"Failed to get video metadata: {e}")
    except json.JSONDecodeError as e:
        logging.error(f"Failed to parse ffprobe output: {e}")
        raise ValueError(f"Invalid ffprobe output: {e}")
    except Exception as e:
        logging.error(f"Error getting video metadata: {e}")
        return {
            'duration': 0,
            'format': 'unknown',
            'resolution': '0x0',
            'fps': 0,
            'codec': 'unknown',
            'bitrate': 0
        }

def check_ffmpeg_available():
    """检查 ffmpeg 和 ffprobe 是否可用"""
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        subprocess.run(['ffprobe', '-version'], capture_output=True, check=True)
        logging.info("FFmpeg and FFprobe are available")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        logging.error(f"FFmpeg or FFprobe not available: {e}")
        return False

def extract_key_frame(video_path, time_offset=None):
    """提取视频关键帧"""
    temp_dir = tempfile.gettempdir()
    frame_filename = f"keyframe_{os.path.basename(video_path)}_{int(os.path.getmtime(video_path))}.jpg"
    output_path = os.path.join(temp_dir, frame_filename)

    if os.path.exists(output_path):
        logging.info(f"Key frame already exists: {output_path}")
        return output_path

    if not check_ffmpeg_available():
        logging.warning("FFmpeg not available, using OpenCV fallback")
        return extract_key_frame_opencv(video_path, output_path, time_offset)

    try:
        if time_offset is None:
            try:
                metadata = get_video_metadata(video_path)
                duration = metadata.get('duration', 10)
                time_offset = max(1, duration * 0.25)
            except:
                time_offset = 1

        cmd = [
            'ffmpeg',
            '-i', video_path,
            '-ss', str(time_offset),
            '-vframes', '1',
            '-y',
            '-q:v', '2',
            output_path
        ]
        logging.info(f"Extracting key frame at {time_offset}s from {video_path} using FFmpeg")
        subprocess.run(cmd, capture_output=True, text=True, check=True)

        if os.path.exists(output_path):
            return output_path
        else:
            raise ValueError("Key frame extraction failed - output file not created")

    except Exception as e:
        logging.error(f"Error extracting key frame: {e}")
        return extract_key_frame_opencv(video_path, output_path, time_offset)

def extract_key_frame_opencv(video_path, output_path, time_offset=None):
    """使用 OpenCV 提取关键帧"""
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if time_offset is None:
            target_frame = int(frame_count * 0.25)
        else:
            target_frame = int(time_offset * fps)

        target_frame = max(0, min(target_frame, frame_count - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        ret, frame = cap.read()
        if not ret:
            raise ValueError("Failed to read frame from video")

        success = cv2.imwrite(output_path, frame)
        cap.release()

        if success and os.path.exists(output_path):
            return output_path
        else:
            raise ValueError("Failed to save key frame")

    except Exception as e:
        logging.error(f"Error extracting key frame with OpenCV: {e}")
        raise ValueError(f"Failed to extract key frame: {e}")

def extract_multiple_frames(video_path, num_frames=5):
    """批量提取多个关键帧（优化版，一次调用 FFmpeg）"""
    try:
        metadata = get_video_metadata(video_path)
        duration = metadata.get('duration', 10)
        if duration <= 0:
            duration = 10

        temp_dir = tempfile.gettempdir()
        frame_paths = []

        # 计算抽帧时间点
        timestamps = [(duration / (num_frames + 1)) * (i + 1) for i in range(num_frames)]

        # 逐时间点调用 FFmpeg（兼顾兼容性和灵活性）
        for idx, t in enumerate(timestamps):
            frame_filename = f"frame_{idx}_{os.path.basename(video_path)}_{int(t)}.jpg"
            output_path = os.path.join(temp_dir, frame_filename)

            cmd = [
                'ffmpeg',
                '-i', video_path,
                '-ss', f"{t:.3f}",
                '-vframes', '1',
                '-y',
                '-q:v', '2',
                output_path
            ]
            subprocess.run(cmd, capture_output=True, text=True, check=True)

            if os.path.exists(output_path):
                frame_paths.append(output_path)

        return frame_paths

    except Exception as e:
        logging.error(f"Error extracting multiple frames: {e}")
        return []

def get_video_info_simple(video_path):
    """获取视频基本信息的简化版本"""
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None

        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        cap.release()

        return {
            'duration': duration,
            'format': os.path.splitext(video_path)[1][1:],
            'resolution': f"{width}x{height}",
            'fps': fps,
            'codec': 'unknown',
            'bitrate': 0
        }
    except Exception as e:
        logging.error(f"Error getting video info with OpenCV: {e}")
        return {
            'duration': 0,
            'format': 'unknown',
            'resolution': '0x0',
            'fps': 0,
            'codec': 'unknown',
            'bitrate': 0
        }
