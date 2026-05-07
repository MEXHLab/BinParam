import torch
import numpy as np
from typing import Union, Tuple
import math

class QSURCalculator:
    """
    量化空间利用率（Quantization Space Utilization Rate）计算器
    
    根据定义：QSUR_X = V_X / V_S_X
    其中：
    - V_X 是数据X占用的超体积
    - V_S_X 是对应于X的量化空间S的超体积
    """
    
    def __init__(self):
        pass
    
    def calculate_data_volume(self, X: Union[torch.Tensor, np.ndarray]) -> float:
        """
        计算数据X占用的超体积 V_X
        
        Args:
            X: 输入数据，形状为 (n, d) 其中n是样本数，d是维度
            
        Returns:
            V_X: 数据占用的超体积
        """
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
        
        # 计算每个维度的范围
        min_vals = torch.min(X, dim=0)[0]
        max_vals = torch.max(X, dim=0)[0]
        
        # 计算每个维度的长度
        ranges = max_vals - min_vals
        
        # 超体积 = 各维度长度的乘积
        volume = torch.prod(ranges).item()
        
        return volume
    
    def calculate_quantization_space_volume(self, X: Union[torch.Tensor, np.ndarray], 
                                          quantization_bits: int = 8) -> float:
        """
        计算量化空间S的超体积 V_S_X
        
        Args:
            X: 输入数据，形状为 (n, d)
            quantization_bits: 量化位数
            
        Returns:
            V_S_X: 量化空间的超体积
        """
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
        
        # 计算量化范围
        min_vals = torch.min(X, dim=0)[0]
        max_vals = torch.max(X, dim=0)[0]
        
        # 量化空间的范围（考虑量化精度）
        quantization_levels = 2 ** quantization_bits
        quantization_step = (max_vals - min_vals) / (quantization_levels - 1)
        
        # 量化空间的超体积
        quantization_volume = torch.prod(max_vals - min_vals).item()
        
        return quantization_volume
    
    def calculate_qsur(self, X: Union[torch.Tensor, np.ndarray], 
                      quantization_bits: int = 8) -> float:
        """
        计算量化空间利用率 QSUR_X = V_X / V_S_X
        
        Args:
            X: 输入数据，形状为 (n, d)
            quantization_bits: 量化位数
            
        Returns:
            QSUR_X: 量化空间利用率
        """
        V_X = self.calculate_data_volume(X)
        V_S_X = self.calculate_quantization_space_volume(X, quantization_bits)
        
        if V_S_X == 0:
            raise ValueError("量化空间体积为0，无法计算QSUR")
        
        qsur = V_X / V_S_X
        return qsur
    
    def calculate_qsur_with_density(self, X: Union[torch.Tensor, np.ndarray], 
                                  quantization_bits: int = 8,
                                  grid_resolution: int = 100) -> Tuple[float, float]:
        """
        使用密度估计方法计算QSUR
        
        Args:
            X: 输入数据，形状为 (n, d)
            quantization_bits: 量化位数
            grid_resolution: 网格分辨率
            
        Returns:
            (qsur, density): 量化空间利用率和数据密度
        """
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
        
        # 计算数据范围
        min_vals = torch.min(X, dim=0)[0]
        max_vals = torch.max(X, dim=0)[0]
        
        # 创建网格
        grid_points = []
        for i in range(X.shape[1]):
            grid_points.append(torch.linspace(min_vals[i], max_vals[i], grid_resolution))
        
        # 计算数据密度
        occupied_cells = 0
        total_cells = grid_resolution ** X.shape[1]
        
        # 简化的密度计算（实际应用中可能需要更复杂的核密度估计）
        for i in range(0, len(X), max(1, len(X) // 1000)):  # 采样计算
            point = X[i]
            cell_indices = []
            for j, coord in enumerate(point):
                idx = int((coord - min_vals[j]) / (max_vals[j] - min_vals[j]) * (grid_resolution - 1))
                idx = max(0, min(idx, grid_resolution - 1))
                cell_indices.append(idx)
            occupied_cells += 1
        
        density = occupied_cells / total_cells
        
        # 计算QSUR
        V_X = self.calculate_data_volume(X)
        V_S_X = self.calculate_quantization_space_volume(X, quantization_bits)
        qsur = V_X / V_S_X if V_S_X > 0 else 0
        
        return qsur, density
    
    def analyze_distribution_impact(self, X: Union[torch.Tensor, np.ndarray],
                                 quantization_bits: int = 8) -> dict:
        """
        分析数据分布对QSUR的影响
        
        Args:
            X: 输入数据
            quantization_bits: 量化位数
            
        Returns:
            包含分析结果的字典
        """
        if isinstance(X, np.ndarray):
            X = torch.from_numpy(X)
        
        # 计算基本统计信息
        mean = torch.mean(X, dim=0)
        std = torch.std(X, dim=0)
        skewness = self._calculate_skewness(X)
        kurtosis = self._calculate_kurtosis(X)
        
        # 计算QSUR
        qsur = self.calculate_qsur(X, quantization_bits)
        
        # 计算各维度的贡献
        dimension_contributions = []
        for i in range(X.shape[1]):
            X_single_dim = X[:, i:i+1]
            qsur_single = self.calculate_qsur(X_single_dim, quantization_bits)
            dimension_contributions.append(qsur_single)
        
        return {
            'qsur': qsur,
            'mean': mean.tolist(),
            'std': std.tolist(),
            'skewness': skewness.tolist(),
            'kurtosis': kurtosis.tolist(),
            'dimension_contributions': dimension_contributions,
            'data_shape': X.shape,
            'quantization_bits': quantization_bits
        }
    
    def _calculate_skewness(self, X: torch.Tensor) -> torch.Tensor:
        """计算偏度"""
        mean = torch.mean(X, dim=0)
        std = torch.std(X, dim=0)
        skewness = torch.mean(((X - mean) / std) ** 3, dim=0)
        return skewness
    
    def _calculate_kurtosis(self, X: torch.Tensor) -> torch.Tensor:
        """计算峰度"""
        mean = torch.mean(X, dim=0)
        std = torch.std(X, dim=0)
        kurtosis = torch.mean(((X - mean) / std) ** 4, dim=0) - 3
        return kurtosis


def demo_qsur_calculation():
    """演示QSUR计算"""
    calculator = QSURCalculator()
    
    # 生成示例数据
    torch.manual_seed(42)
    
    # 情况1：均匀分布的数据
    X_uniform = torch.rand(1000, 3) * 2 - 1  # 在[-1, 1]范围内均匀分布
    
    # 情况2：正态分布的数据
    X_normal = torch.randn(1000, 3) * 0.5  # 正态分布
    
    # 情况3：稀疏分布的数据
    X_sparse = torch.zeros(1000, 3)
    X_sparse[:100] = torch.randn(100, 3) * 0.1  # 只有10%的数据非零
    
    datasets = {
        'uniform': X_uniform,
        'normal': X_normal,
        'sparse': X_sparse
    }
    
    print("QSUR分析结果：")
    print("=" * 50)
    
    for name, X in datasets.items():
        print(f"\n数据集: {name}")
        print(f"数据形状: {X.shape}")
        
        # 计算不同量化位数下的QSUR
        for bits in [4, 8, 16]:
            qsur = calculator.calculate_qsur(X, bits)
            print(f"  量化位数 {bits}: QSUR = {qsur:.4f}")
        
        # 详细分析
        analysis = calculator.analyze_distribution_impact(X, quantization_bits=8)
        print(f"  详细分析 (8位量化):")
        print(f"    QSUR: {analysis['qsur']:.4f}")
        print(f"    标准差: {[f'{std:.3f}' for std in analysis['std']]}")
        print(f"    偏度: {[f'{skew:.3f}' for skew in analysis['skewness']]}")
        print(f"    峰度: {[f'{kurt:.3f}' for kurt in analysis['kurtosis']]}")


if __name__ == "__main__":
    demo_qsur_calculation() 