import numpy as np
import matplotlib.pyplot as plt

def generate_normal_vector(size=100, mean=0, std=1, seed=42):
    """
    生成正态分布的向量
    
    Args:
        size: 向量长度
        mean: 均值
        std: 标准差
        seed: 随机种子
        
    Returns:
        正态分布的向量
    """
    np.random.seed(seed)
    return np.random.normal(mean, std, size)

def visualize_normal_distribution(vector, title="正态分布向量"):
    """可视化正态分布"""
    plt.figure(figsize=(12, 4))
    
    # 子图1：向量值
    plt.subplot(1, 3, 1)
    plt.plot(vector)
    plt.title(f"{title} - 向量值")
    plt.xlabel("索引")
    plt.ylabel("值")
    plt.grid(True, alpha=0.3)
    
    # 子图2：直方图
    plt.subplot(1, 3, 2)
    plt.hist(vector, bins=30, density=True, alpha=0.7, color='skyblue')
    plt.title("分布直方图")
    plt.xlabel("值")
    plt.ylabel("密度")
    plt.grid(True, alpha=0.3)
    
    # 子图3：Q-Q图（检验正态性）
    plt.subplot(1, 3, 3)
    from scipy import stats
    stats.probplot(vector, dist="norm", plot=plt)
    plt.title("Q-Q图（正态性检验）")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def main():
    """主函数：演示正态分布向量的生成"""
    
    print("=== 正态分布向量生成演示 ===")
    
    # 1. 标准正态分布 (均值=0, 标准差=1)
    print("\n1. 标准正态分布向量 (N(0,1))")
    normal_vector = generate_normal_vector(size=1000, mean=0, std=1)
    print(f"向量长度: {len(normal_vector)}")
    print(f"均值: {np.mean(normal_vector):.4f}")
    print(f"标准差: {np.std(normal_vector):.4f}")
    print(f"最小值: {np.min(normal_vector):.4f}")
    print(f"最大值: {np.max(normal_vector):.4f}")
    
    # 2. 自定义参数的正态分布
    print("\n2. 自定义正态分布向量 (N(5, 2))")
    custom_vector = generate_normal_vector(size=500, mean=5, std=2, seed=123)
    print(f"向量长度: {len(custom_vector)}")
    print(f"均值: {np.mean(custom_vector):.4f}")
    print(f"标准差: {np.std(custom_vector):.4f}")
    
    # 3. 多维正态分布向量
    print("\n3. 多维正态分布向量")
    dims = [3, 5, 10]
    for dim in dims:
        multi_vector = generate_normal_vector(size=dim, mean=0, std=1, seed=42)
        print(f"{dim}维向量: {multi_vector}")
        print(f"  均值: {np.mean(multi_vector):.4f}, 标准差: {np.std(multi_vector):.4f}")
    
    # 4. 批量生成正态分布向量
    print("\n4. 批量生成正态分布向量")
    batch_size = 5
    batch_vectors = []
    for i in range(batch_size):
        vector = generate_normal_vector(size=100, mean=0, std=1, seed=42+i)
        batch_vectors.append(vector)
        print(f"向量 {i+1}: 均值={np.mean(vector):.4f}, 标准差={np.std(vector):.4f}")
    
    # 5. 统计信息
    print("\n5. 统计信息")
    all_values = np.concatenate(batch_vectors)
    print(f"所有值的均值: {np.mean(all_values):.4f}")
    print(f"所有值的标准差: {np.std(all_values):.4f}")
    print(f"所有值的偏度: {stats.skew(all_values):.4f}")
    print(f"所有值的峰度: {stats.kurtosis(all_values):.4f}")
    
    # 6. 可视化（如果安装了matplotlib）
    try:
        print("\n6. 生成可视化图表...")
        visualize_normal_distribution(normal_vector, "标准正态分布向量")
        visualize_normal_distribution(custom_vector, "自定义正态分布向量")
    except ImportError:
        print("注意: 需要安装matplotlib和scipy来生成可视化图表")
        print("安装命令: pip install matplotlib scipy")

if __name__ == "__main__":
    main() 