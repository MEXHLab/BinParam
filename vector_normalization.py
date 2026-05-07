import numpy as np

def normalize_l2(vector):
    """
    L2归一化（欧几里得范数归一化）
    将向量归一化为单位向量，即 ||v|| = 1
    
    Args:
        vector: 输入向量
        
    Returns:
        归一化后的向量
    """
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector  # 避免除零
    return vector / norm

def normalize_l1(vector):
    """
    L1归一化（曼哈顿范数归一化）
    使向量元素绝对值和为1
    
    Args:
        vector: 输入向量
        
    Returns:
        归一化后的向量
    """
    norm = np.sum(np.abs(vector))
    if norm == 0:
        return vector
    return vector / norm

def normalize_min_max(vector, min_val=0, max_val=1):
    """
    最小-最大归一化
    将向量映射到指定范围 [min_val, max_val]
    
    Args:
        vector: 输入向量
        min_val: 目标最小值
        max_val: 目标最大值
        
    Returns:
        归一化后的向量
    """
    v_min = np.min(vector)
    v_max = np.max(vector)
    
    if v_max == v_min:
        return np.full_like(vector, (min_val + max_val) / 2)
    
    normalized = (vector - v_min) / (v_max - v_min)
    return normalized * (max_val - min_val) + min_val

def normalize_z_score(vector):
    """
    Z-score标准化（零均值单位方差）
    使向量均值为0，标准差为1
    
    Args:
        vector: 输入向量
        
    Returns:
        标准化后的向量
    """
    mean = np.mean(vector)
    std = np.std(vector)
    
    if std == 0:
        return vector - mean  # 如果标准差为0，只减去均值
    
    return (vector - mean) / std

def normalize_robust(vector):
    """
    鲁棒归一化（使用中位数和四分位距）
    对异常值不敏感的归一化方法
    
    Args:
        vector: 输入向量
        
    Returns:
        归一化后的向量
    """
    median = np.median(vector)
    q75, q25 = np.percentile(vector, [75, 25])
    iqr = q75 - q25
    
    if iqr == 0:
        return vector - median
    
    return (vector - median) / iqr

def normalize_decimal_scaling(vector):
    """
    小数缩放归一化
    将向量缩放到 [-1, 1] 范围
    
    Args:
        vector: 输入向量
        
    Returns:
        归一化后的向量
    """
    max_abs = np.max(np.abs(vector))
    if max_abs == 0:
        return vector
    
    return vector / max_abs

def normalize_batch(vectors, method='l2'):
    """
    批量归一化
    
    Args:
        vectors: 向量数组，形状为 (n_vectors, vector_dim)
        method: 归一化方法 ('l2', 'l1', 'min_max', 'z_score', 'robust', 'decimal')
        
    Returns:
        归一化后的向量数组
    """
    if method == 'l2':
        return np.array([normalize_l2(v) for v in vectors])
    elif method == 'l1':
        return np.array([normalize_l1(v) for v in vectors])
    elif method == 'min_max':
        return np.array([normalize_min_max(v) for v in vectors])
    elif method == 'z_score':
        return np.array([normalize_z_score(v) for v in vectors])
    elif method == 'robust':
        return np.array([normalize_robust(v) for v in vectors])
    elif method == 'decimal':
        return np.array([normalize_decimal_scaling(v) for v in vectors])
    else:
        raise ValueError(f"未知的归一化方法: {method}")

def compare_normalization_methods(vector):
    """
    比较不同归一化方法的效果
    
    Args:
        vector: 输入向量
        
    Returns:
        包含各种归一化结果的字典
    """
    results = {
        'original': vector,
        'l2': normalize_l2(vector),
        'l1': normalize_l1(vector),
        'min_max': normalize_min_max(vector),
        'z_score': normalize_z_score(vector),
        'robust': normalize_robust(vector),
        'decimal': normalize_decimal_scaling(vector)
    }
    
    return results

def print_normalization_stats(vector, name="向量"):
    """
    打印向量的统计信息
    
    Args:
        vector: 输入向量
        name: 向量名称
    """
    print(f"\n{name}统计信息:")
    print(f"  形状: {vector.shape}")
    print(f"  均值: {np.mean(vector):.4f}")
    print(f"  标准差: {np.std(vector):.4f}")
    print(f"  最小值: {np.min(vector):.4f}")
    print(f"  最大值: {np.max(vector):.4f}")
    print(f"  L2范数: {np.linalg.norm(vector):.4f}")
    print(f"  L1范数: {np.sum(np.abs(vector)):.4f}")

def main():
    """主函数：演示各种归一化方法"""
    
    print("=== 向量归一化方法演示 ===")
    
    # 创建测试向量
    np.random.seed(42)
    test_vector = np.random.normal(5, 2, 10)
    print(f"原始向量: {test_vector}")
    
    # 打印原始向量统计信息
    print_normalization_stats(test_vector, "原始")
    
    # 比较不同归一化方法
    print("\n=== 不同归一化方法比较 ===")
    results = compare_normalization_methods(test_vector)
    
    for method, normalized_vector in results.items():
        if method == 'original':
            continue
        print(f"\n{method.upper()}归一化:")
        print(f"  结果: {normalized_vector}")
        print_normalization_stats(normalized_vector, f"{method.upper()}")
    
    # 批量归一化演示
    print("\n=== 批量归一化演示 ===")
    batch_vectors = np.random.randn(5, 4)  # 5个4维向量
    print("原始批量向量:")
    print(batch_vectors)
    
    l2_normalized = normalize_batch(batch_vectors, 'l2')
    print("\nL2归一化后的批量向量:")
    print(l2_normalized)
    
    # 验证L2归一化效果
    print("\n验证L2归一化效果:")
    for i, vector in enumerate(l2_normalized):
        norm = np.linalg.norm(vector)
        print(f"  向量{i+1}的L2范数: {norm:.6f}")

if __name__ == "__main__":
    main() 