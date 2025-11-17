"""
将Unitree的JSON数据集转换为LeRobot数据集

使用示例:
    python unitree_lerobot/utils/convert_unitree_json_to_lerobot.py \
        --raw-dir /Users/zzz/Desktop/unitree/xr_teleoperate/teleop/utils/data/ \
        --repo-id zty/test_1115 \
        --robot-type Unitree_G1_Dex3_ThreeCam
"""
import os
import cv2  
import tqdm  
import tyro  
import json  
import glob  
import dataclasses  
import shutil  
import numpy as np  
from pathlib import Path  
from collections import defaultdict  
from typing import Literal, List, Dict, Optional  

# ===== 自定义LeRobot数据集保存路径 =====
# 在终端运行脚本前执行: export HF_LEROBOT_HOME="/Users/zzz/Desktop/unitree/lerobot_datasets"


from lerobot.constants import HF_LEROBOT_HOME  
from lerobot.datasets.lerobot_dataset import LeRobotDataset  
from lerobot.datasets.utils import write_stats
from unitree_lerobot.utils.constants import ROBOT_CONFIGS  


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = True
    tolerance_s: float = 0.0001
    image_writer_processes: int = 10
    image_writer_threads: int = 5
    video_backend: str | None = None


# 默认数据集配置
DEFAULT_DATASET_CONFIG = DatasetConfig()


class JsonDataset:
    def __init__(self, data_dirs: Path, robot_type: str) -> None:
        assert data_dirs is not None, "Data directory cannot be None"
        assert robot_type is not None, "Robot type cannot be None"
        self.data_dirs = data_dirs
        self.json_file = "data.json"  

        self._init_paths() 
        self._init_cache()  
        
        # 从机器人配置中获取数据字段映射
        self.json_state_data_name = ROBOT_CONFIGS[robot_type].json_state_data_name
        self.json_action_data_name = ROBOT_CONFIGS[robot_type].json_action_data_name
        self.camera_to_image_key = ROBOT_CONFIGS[robot_type].camera_to_image_key

    def _init_paths(self) -> None:
        self.episode_paths = []  
        self.task_paths = []    

        for task_path in glob.glob(os.path.join(self.data_dirs, "*")):
            if os.path.isdir(task_path):
                episode_paths = glob.glob(os.path.join(task_path, "*"))
                if episode_paths:
                    self.task_paths.append(task_path)
                    self.episode_paths.extend(episode_paths)
        self.episode_paths = sorted(self.episode_paths)
        self.episode_ids = list(range(len(self.episode_paths)))

    def __len__(self) -> int:
        return len(self.episode_paths)

    def _init_cache(self) -> List:
        self.episodes_data_cached = []
        # 遍历所有episode路径，读取JSON文件
        for episode_path in tqdm.tqdm(self.episode_paths, desc="Loading Cache Json"):
            json_path = os.path.join(episode_path, self.json_file)
            with open(json_path, "r", encoding="utf-8") as jsonf:
                self.episodes_data_cached.append(json.load(jsonf))

        print(f"==> Cached {len(self.episodes_data_cached)} episodes")

        return self.episodes_data_cached

    def _extract_data(self, episode_data: Dict, key: str, parts: List[str]) -> np.ndarray:
        result = []
        # 遍历episode中的每一帧
        for sample_data in episode_data["data"]:
            data_array = np.array([], dtype=np.float32)
            # 按照parts顺序拼接数据
            for part in parts:
                # 检查该部分是否存在且非空
                if part in sample_data[key] and sample_data[key][part] is not None:
                    # 提取qpos（关节位置）
                    qpos = np.array(sample_data[key][part]["qpos"], dtype=np.float32)
                    # 拼接到当前帧数据
                    data_array = np.concatenate([data_array, qpos])
            result.append(data_array)
        return np.array(result)

    def _parse_images(self, episode_path: str, episode_data) -> dict[str, list[np.ndarray]]:
        images = defaultdict(list)

        # 获取所有相机名称（排除深度相机）
        keys = episode_data["data"][0]["colors"].keys()
        cameras = [key for key in keys if "depth" not in key]

        # 遍历每个相机
        for camera in cameras:
            # 从配置中获取相机名称到LeRobot图像键的映射
            # 例如："head_camera_0" -> "head_camera"
            image_key = self.camera_to_image_key.get(camera)
            if image_key is None:
                continue

            # 遍历该相机的每一帧图像
            for sample_data in episode_data["data"]:
                # 获取图像相对路径（如"colors/head_camera_0_frame_000000.jpg"）
                relative_path = sample_data["colors"].get(camera)
                if not relative_path:
                    continue

                # 构建完整路径
                image_path = os.path.join(episode_path, relative_path)
                if not os.path.exists(image_path):
                    raise FileNotFoundError(f"Image path does not exist: {image_path}")

                # 读取图像（OpenCV默认BGR格式）
                image = cv2.imread(image_path)
                if image is None:
                    raise RuntimeError(f"Failed to read image: {image_path}")

                # 转换为RGB格式（LeRobot标准）
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                images[image_key].append(image_rgb)

        return images

    def get_item(
        self,
        index: Optional[int] = None,
    ) -> Dict:
        """
        获取指定索引的episode数据
        
        功能:
            提取完整的episode数据，包括state、action、图像和任务描述
            
        参数:
            index: episode索引（None表示随机选择）
        
        返回:
            包含以下键的字典:
            - episode_index: episode索引号
            - episode_length: episode的帧数
            - state: 状态数据，形状 (num_frames, state_dim)
            - action: 动作数据，形状 (num_frames, action_dim)
            - cameras: 相机图像字典，键为相机名，值为图像列表
            - task: 任务描述文本
            - data_cfg: 数据配置信息（维度、相机信息等）
        """
        # 获取episode路径（随机或指定）
        file_path = np.random.choice(self.episode_paths) if index is None else self.episode_paths[index]
        # 从缓存中获取episode数据
        episode_data = self.episodes_data_cached[index]

        # ===== 提取状态和动作数据 =====
        # 根据机器人配置，从JSON中提取并拼接动作数据
        action = self._extract_data(episode_data, "actions", self.json_action_data_name)
        # 提取状态数据
        state = self._extract_data(episode_data, "states", self.json_state_data_name)
        
        # 计算episode长度和维度
        episode_length = len(state)
        state_dim = state.shape[1] if len(state.shape) == 2 else state.shape[0]
        action_dim = action.shape[1] if len(action.shape) == 2 else action.shape[0]

        # ===== 加载任务描述 =====
        # 从JSON的"text"字段提取任务目标描述
        task = episode_data.get("text", {}).get("goal", "")

        # ===== 加载相机图像 =====
        cameras = self._parse_images(file_path, episode_data)

        # ===== 提取相机配置信息 =====
        # 从第一张图像获取分辨率（假设所有图像分辨率相同）
        cam_height, cam_width = next(img for imgs in cameras.values() if imgs for img in imgs).shape[:2]
        data_cfg = {
            "camera_names": list(cameras.keys()),  # 相机名称列表
            "cam_height": cam_height,              # 图像高度
            "cam_width": cam_width,                # 图像宽度
            "state_dim": state_dim,                # 状态维度
            "action_dim": action_dim,              # 动作维度
        }

        return {
            "episode_index": index,
            "episode_length": episode_length,
            "state": state,
            "action": action,
            "cameras": cameras,
            "task": task,
            "data_cfg": data_cfg,
        }


def create_empty_dataset(
    repo_id: str,
    robot_type: str,
    mode: Literal["video", "image"] = "video",
    *,
    has_velocity: bool = False,
    has_effort: bool = False,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> LeRobotDataset:
    """
    创建空的LeRobot数据集
    
    功能:
        根据机器人配置生成数据集结构（schema），包括：
        - observation.state: 关节位置（必需）
        - observation.velocity: 关节速度（可选）
        - observation.effort: 关节力矩（可选）
        - observation.images.*: 相机图像（根据相机配置自动生成）
        - action: 动作（必需）
    
    参数:
        repo_id: 数据集仓库ID（格式：username/dataset_name）
        robot_type: 机器人类型（如Unitree_G1_Dex3）
        mode: 图像存储模式（"video"=MP4视频, "image"=PNG图像）
        has_velocity: 是否包含速度信息
        has_effort: 是否包含力矩信息
        dataset_config: 数据集配置（视频编码参数等）
    
    返回:
        创建的空LeRobot数据集对象
    """
    # 从机器人配置中获取电机和相机列表
    motors = ROBOT_CONFIGS[robot_type].motors      # 所有关节名称列表
    cameras = ROBOT_CONFIGS[robot_type].cameras    # 所有相机名称列表

    # ===== 定义数据集特征（schema）=====
    features = {
        # 观测：关节位置（state）
        "observation.state": {
            "dtype": "float32",
            "shape": (len(motors),),  # 维度=关节数
            "names": [
                motors,  # 关节名称列表
            ],
        },
        # 动作（action）
        "action": {
            "dtype": "float32",
            "shape": (len(motors),),  # 动作维度通常等于状态维度
            "names": [
                motors,
            ],
        },
    }

    # 可选：添加速度信息
    if has_velocity:
        features["observation.velocity"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [
                motors,
            ],
        }

    # 可选：添加力矩信息
    if has_effort:
        features["observation.effort"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [
                motors,
            ],
        }

    # 为每个相机添加图像特征
    for cam in cameras:
        features[f"observation.images.{cam}"] = {
            "dtype": mode,  # "video"或"image"
            "shape": (480, 640, 3),  # 默认分辨率：480p
            "names": [
                "height",
                "width",
                "channel",  # RGB 3通道
            ],
        }

    # 如果数据集已存在，删除旧数据
    if Path(HF_LEROBOT_HOME / repo_id).exists():
        shutil.rmtree(HF_LEROBOT_HOME / repo_id)

    # 创建LeRobot数据集
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=30,  # 数据采集频率：30Hz
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


def populate_dataset(
    dataset: LeRobotDataset,
    raw_dir: Path,
    robot_type: str,
) -> LeRobotDataset:
    """
    填充LeRobot数据集
    
    功能:
        从JSON数据集中读取数据，逐帧添加到LeRobot数据集
        每个episode完成后保存（触发视频编码等后处理）
    
    参数:
        dataset: 空的LeRobot数据集对象
        raw_dir: JSON数据集根目录
        robot_type: 机器人类型
    
    返回:
        填充完成的LeRobot数据集
    """
    # 创建JSON数据集加载器
    json_dataset = JsonDataset(raw_dir, robot_type)
    
    # 遍历所有episode
    for i in tqdm.tqdm(range(len(json_dataset))):
        # 获取episode数据
        episode = json_dataset.get_item(i)

        state = episode["state"]
        action = episode["action"]
        cameras = episode["cameras"]
        task = episode["task"]
        episode_length = episode["episode_length"]

        # 逐帧添加到LeRobot数据集
        num_frames = episode_length
        for i in range(num_frames):
            # 构建帧数据字典
            frame = {
                "observation.state": state[i],  # 当前帧的状态
                "action": action[i],            # 当前帧的动作
            }

            # 添加所有相机的图像
            for camera, img_array in cameras.items():
                frame[f"observation.images.{camera}"] = img_array[i]

            # 添加帧到数据集（内部缓存）
            dataset.add_frame(frame, task=task)

        # 保存episode（触发视频编码、写入磁盘）
        dataset.save_episode()

    # ===== 步骤4: 处理剩余的batch encoding（如果有）=====
    # 如果使用batch encoding，确保所有剩余的episode都被编码
    if dataset.meta.video_keys and dataset.batch_encoding_size > 1:
        if dataset.episodes_since_last_encoding > 0:
            start_ep = dataset.num_episodes - dataset.episodes_since_last_encoding
            end_ep = dataset.num_episodes
            print(f"==> Encoding remaining {dataset.episodes_since_last_encoding} episodes ({start_ep} to {end_ep - 1})")
            dataset.batch_encode_videos(start_ep, end_ep)

    # ===== 步骤5: 清理所有剩余的临时图像文件夹 =====
    # 在使用video模式时，临时图像应该已被编码为视频并删除
    # 但为了确保没有遗留，我们清理任何剩余的images文件夹
    if len(dataset.meta.video_keys) > 0:  # 如果使用video模式
        images_dir = dataset.root / "images"
        if images_dir.exists():
            # 检查是否有任何图像文件（可能在某些异常情况下遗留）
            image_files = list(images_dir.rglob("*.png"))
            if image_files:
                print(f"==> Warning: Found {len(image_files)} temporary image files, cleaning up...")
            shutil.rmtree(images_dir)
            print(f"==> Cleaned up temporary images directory")

    # ===== 步骤6: 生成全局统计信息 stats.json =====
    # 在所有episode添加完成后，从episodes_stats.jsonl聚合生成stats.json
    # 注意：dataset.meta.stats 已经在每个save_episode时被更新为聚合后的全局stats
    if dataset.meta.stats:
        write_stats(dataset.meta.stats, dataset.root)
        print(f"==> Generated stats.json with aggregated statistics")

    return dataset


def json_to_lerobot(
    raw_dir: Path,
    repo_id: str,
    robot_type: str,  # 支持的类型见文件头部注释
    *,
    push_to_hub: bool = False,
    mode: Literal["video", "image"] = "video",
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
):    
    # ===== 步骤1: 清理旧数据 =====
    if (HF_LEROBOT_HOME / repo_id).exists():
        shutil.rmtree(HF_LEROBOT_HOME / repo_id)

    # ===== 步骤2: 创建空数据集 =====
    dataset = create_empty_dataset(
        repo_id,
        robot_type=robot_type,
        mode=mode,
        has_effort=False,   # 目前不包含力矩信息
        has_velocity=False, # 目前不包含速度信息
        dataset_config=dataset_config,
    )
    
    # ===== 步骤3: 填充数据 =====
    dataset = populate_dataset(
        dataset,
        raw_dir,
        robot_type=robot_type,
    )

    if push_to_hub:
        dataset.push_to_hub(upload_large_folder=True)


def local_push_to_hub(
    repo_id: str,
    root_path: Path,
):
    dataset = LeRobotDataset(repo_id=repo_id, root=root_path)
    dataset.push_to_hub(upload_large_folder=True)


if __name__ == "__main__":
    tyro.cli(json_to_lerobot)
