import h5py
import numpy as np

file_path = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/collected_data_tomato_bbq_memer_v2/subtask_data/pick_bbq_seed0.hdf5"

def print_structure(name, obj):
    print(name)
    if isinstance(obj, h5py.Dataset):
        print(f"  Shape: {obj.shape}, Dtype: {obj.dtype}")

with h5py.File(file_path, "r") as f:
    print("=== HDF5 Structure ===")
    f.visititems(print_structure)
    
    # 尝试读取一下关键帧和动作
    try:
        keyframes = f['data/demo_0/keyframe_indices'][:]
        print(f"\nKeyframe Indices: {keyframes}")
    except Exception as e:
        print(f"\nCould not read keyframes: {e}")
        
    try:
        # 查看图像数据集的名字
        obs = f['data/demo_0/obs']
        print(f"\nObservation keys: {list(obs.keys())}")
    except Exception as e:
        print(f"\nCould not read obs: {e}")
