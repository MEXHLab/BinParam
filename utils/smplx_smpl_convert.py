import os
import os.path as osp
import numpy as np
import pickle


_DEFAULT_MODEL_TRANSFER_DIR = \
    '/data/cyj/code/PyMAFX/data/dataset/model_transfer'
_DEFAULT_SMPLX2SMPL_PKL = osp.join(_DEFAULT_MODEL_TRANSFER_DIR, 'smplx_to_smpl.pkl')


class _LinearMap:
    """通用线性映射封装：
    支持两种常见形式：
      1) 稠密/稀疏矩阵 M: (V_out, V_in)，输出 = M @ 输入
      2) 索引+权重 lists: indices.shape=(V_out, K), weights.shape=(V_out, K)
    """
    def __init__(self, matrix=None, indices=None, weights=None):
        self.matrix = matrix  # numpy.ndarray or scipy.sparse
        self.indices = indices
        self.weights = weights

    def apply(self, vertices_in):
        # vertices_in: (V_in, 3)
        if self.matrix is not None:
            if hasattr(self.matrix, 'dot'):
                out = self.matrix.dot(vertices_in)
            else:
                out = self.matrix @ vertices_in
            return np.asarray(out, dtype=np.float32)
        elif self.indices is not None and self.weights is not None:
            v_in = np.asarray(vertices_in, dtype=np.float32)
            idx = np.asarray(self.indices, dtype=np.int64)
            w = np.asarray(self.weights, dtype=np.float32)
            # gather + weighted sum, vectorized
            gathered = v_in[idx]  # (V_out, K, 3)
            w_exp = w[..., None]  # (V_out, K, 1)
            out = (gathered * w_exp).sum(axis=1)
            return out.astype(np.float32)
        else:
            raise RuntimeError('Invalid mapping: neither matrix nor (indices, weights) provided.')


def _load_linear_map(pkl_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1') if hasattr(pickle, 'load') else pickle.load(f)

    # Try common schemas
    # 1) {'matrix': np.ndarray or scipy.sparse}
    if isinstance(data, dict) and ('matrix' in data):
        return _LinearMap(matrix=data['matrix'])

    # 2) {'indices': np.ndarray, 'weights': np.ndarray}
    if isinstance(data, dict) and ('indices' in data and 'weights' in data):
        return _LinearMap(indices=data['indices'], weights=data['weights'])

    # 3) {'vert_indices':..., 'vert_weights':...}
    if isinstance(data, dict) and ('vert_indices' in data and 'vert_weights' in data):
        return _LinearMap(indices=data['vert_indices'], weights=data['vert_weights'])

    # 4) direct ndarray (matrix)
    if isinstance(data, np.ndarray):
        return _LinearMap(matrix=data)

    raise RuntimeError(f'Unsupported mapping schema in {pkl_path}. Keys: {list(data.keys()) if isinstance(data, dict) else type(data)}')


_SMPLX2SMPL_MAP = None


def _get_smplx2smpl_map(custom_pkl_path=None):
    global _SMPLX2SMPL_MAP
    if _SMPLX2SMPL_MAP is None:
        pkl_path = custom_pkl_path if custom_pkl_path is not None else _DEFAULT_SMPLX2SMPL_PKL
        if not osp.exists(pkl_path):
            raise FileNotFoundError(f'SMPLX->SMPL 映射文件不存在: {pkl_path}')
        _SMPLX2SMPL_MAP = _load_linear_map(pkl_path)
    return _SMPLX2SMPL_MAP


def smplx_to_smpl(vertices_smplx, pkl_path=None):
    """将 SMPL-X 顶点映射为 SMPL 顶点。
    vertices_smplx: (Vx, 3) numpy
    返回: (Vs, 3) numpy
    """
    linmap = _get_smplx2smpl_map(pkl_path)
    return linmap.apply(np.asarray(vertices_smplx, dtype=np.float32))


def smpl_to_smplx(vertices_smpl, pkl_path=None):
    """将 SMPL 顶点近似映射回 SMPL-X 顶点（若可）。
    若映射为矩阵 M(Vs, Vx)，此处尝试最小二乘反解：min ||M X - Y||。
    如果 pkl 不包含矩阵而是 (indices, weights)，则不可逆，抛出异常。
    """
    linmap = _get_smplx2smpl_map(pkl_path)
    if linmap.matrix is None:
        raise NotImplementedError('当前映射为 (indices, weights) 形式，无法稳定求逆以获得 SMPL->SMPLX。')
    M = np.asarray(linmap.matrix)
    # Solve X in min ||M X - Y|| for each coordinate separately
    # M: (Vs, Vx); X: (Vx,3); Y: (Vs,3)
    Y = np.asarray(vertices_smpl, dtype=np.float32)
    if Y.ndim != 2 or Y.shape[1] != 3:
        raise ValueError('vertices_smpl must be (Vs,3)')
    # Use least squares per coordinate
    X = []
    for c in range(3):
        sol, *_ = np.linalg.lstsq(M, Y[:, c], rcond=None)
        X.append(sol)
    X = np.stack(X, axis=1).astype(np.float32)
    return X



