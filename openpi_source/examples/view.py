import h5py
import numpy as np

def explore_hdf5(file_path):
    """
    读取并探索HDF5文件的结构和数据
    """
    def print_structure(name, obj):
        """递归打印HDF5文件结构"""
        if isinstance(obj, h5py.Dataset):
            print(f"Dataset: {name}")
            print(f"  Shape: {obj.shape}")
            print(f"  Data type: {obj.dtype}")
            print(f"  Size: {obj.size}")
            # 如果数据不太大，显示一些样本数据
            if obj.size < 100:
                print(f"  Data: {obj[()]}")
            else:
                print(f"  Sample data: {obj.flat[:5]}...")
            print()
        elif isinstance(obj, h5py.Group):
            print(f"Group: {name}")
            print()

    try:
        with h5py.File(file_path, 'r') as f:
            print(f"HDF5 file: {file_path}")
            print("=" * 50)
            
            # 打印文件结构
            f.visititems(print_structure)
            
            # 列出根组的所有键
            print("Root level keys:")
            for key in f.keys():
                print(f"  {key}")
            
    except FileNotFoundError:
        print(f"文件 {file_path} 不存在")
    except Exception as e:
        print(f"读取文件时出错: {e}")

def read_specific_dataset(file_path, dataset_path):
    """
    读取指定的数据集
    """
    try:
        with h5py.File(file_path, 'r') as f:
            data = f[dataset_path][()]
            print(f"Dataset: {dataset_path}")
            print(f"Shape: {data.shape}")
            print(f"Data:\n{data}")
            return data
    except Exception as e:
        print(f"读取数据集 {dataset_path} 时出错: {e}")
        return None

if __name__ == "__main__":
    # 使用你提供的HDF5文件路径
    file_path = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench/Ideal/case1/demo.hdf5"
    
    # 探索文件结构
    explore_hdf5(file_path)
    
    # 读取特定数据集（根据实际数据集路径修改）
    # data = read_specific_dataset(file_path, "dataset_name")