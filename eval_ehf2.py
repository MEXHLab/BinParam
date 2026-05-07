import os
import os.path as osp
import argparse
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import cv2

from core.cfgs import parse_args
from core import path_config
from models import pymaf_net, hmr, SMPL


def _imread_rgb(path):
    img = Image.open(path).convert('RGB')
    return img


def _build_transform(img_res=224):
    # 延迟导入，避免全局依赖
    import torchvision.transforms as T
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    return T.Compose([
        T.Resize((img_res, img_res)),
        T.ToTensor(),
        T.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])


class EHFDataset(Dataset):
    """最小化的 EHF 评测数据集读取器。
    期望目录结构：
      ehf_root/
        data/
          EHF.json           # COCO风格注释，包含 file_name 与 body_bbox 等
          <images and meshes>

    每个样本提供：
      - 图像 tensor (3xH'xW')
      - GT 网格顶点 (SMPL-X, Vx3)，从与图像同名前缀的 *_align.ply 中读取
    """

    def __init__(self, ehf_root, img_res=224):
        self.ehf_root = ehf_root
        # 兼容两种目录结构：ehf_root/EHF.json 或 ehf_root/data/EHF.json
        cand1 = osp.join(ehf_root, 'EHF.json')
        cand2 = osp.join(ehf_root, 'data', 'EHF.json')
        if osp.exists(cand1):
            self.data_root = ehf_root
            self.ann_path = cand1
        elif osp.exists(cand2):
            self.data_root = osp.join(ehf_root, 'data')
            self.ann_path = cand2
        else:
            raise FileNotFoundError(f"未找到 EHF.json，检查路径: {cand1} 或 {cand2}")
        with open(self.ann_path, 'r') as f:
            self.coco = json.load(f)
        # 构建 image_id -> file_name/size
        self.image_dict = {img['id']: img for img in self.coco['images']}
        self.anns = self.coco['annotations']
        self.transform = _build_transform(img_res)

    def __len__(self):
        return len(self.anns)

    def _load_ply_vertices(self, ply_path):
        # 简易PLY读取：假设为ascii/二进制的标准顶点格式，优先用opencv/自写不便，使用trimesh更简单
        try:
            import trimesh
            mesh = trimesh.load(ply_path, process=False)
            verts = np.asarray(mesh.vertices, dtype=np.float32)
            return verts
        except Exception as e:
            raise RuntimeError(f"读取PLY失败: {ply_path}, {e}")

    def __getitem__(self, idx):
        ann = self.anns[idx]
        img_info = self.image_dict[ann['image_id']]
        img_path = osp.join(self.data_root, img_info['file_name'])
        # GT mesh 路径：与HumanX/EHF约定一致：<prefix>_align.ply
        mesh_gt_path = osp.join(self.data_root, img_info['file_name'].split('_')[0] + '_align.ply')

        img = _imread_rgb(img_path)
        img_t = self.transform(img)

        mesh_gt = self._load_ply_vertices(mesh_gt_path)

        # 相机旋转矩阵，参考原 EHF 评测实现
        cam_rvec = np.array([-2.98747896, 0.01172457, -0.05704687], dtype=np.float32)
        R, _ = cv2.Rodrigues(cam_rvec)

        sample = {
            'img': img_t,
            'imgname': img_path,
            'mesh_gt_smplx': mesh_gt.astype(np.float32),
            'cam_R': R.astype(np.float32),
        }
        return sample


def rigid_align(src_np, dst_np):
    """Procrustes对齐: 返回对齐后的 src。
    src_np, dst_np: (N,3) numpy
    """
    src = src_np.astype(np.float64)
    dst = dst_np.astype(np.float64)
    src_mean = src.mean(axis=0, keepdims=True)
    dst_mean = dst.mean(axis=0, keepdims=True)
    src_c = src - src_mean
    dst_c = dst - dst_mean
    H = src_c.T @ dst_c
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    s = np.trace(R @ H) / (np.linalg.norm(src_c) ** 2 + 1e-9)
    aligned = s * (src_c @ R.T) + dst_mean
    return aligned.astype(np.float32)


def compute_vertex_errors(pred_vertices, gt_vertices):
    """返回 (mpvpe, pa_mpvpe)，单位: 毫米
    输入/输出: numpy, 形状 (V,3)
    """
    assert pred_vertices.shape == gt_vertices.shape
    diff = pred_vertices - gt_vertices
    mpvpe = np.sqrt((diff * diff).sum(axis=1)).mean() * 1000.0
    pred_pa = rigid_align(pred_vertices, gt_vertices)
    diff_pa = pred_pa - gt_vertices
    pa_mpvpe = np.sqrt((diff_pa * diff_pa).sum(axis=1)).mean() * 1000.0
    return mpvpe, pa_mpvpe

def print_params():
    model=pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=True)
    device = torch.device('cpu')
    # model.to(device)
    # from ptflops import get_model_complexity_info
    # flops, params = get_model_complexity_info(model, (3, 224, 224), as_strings=True, print_per_layer_stat=True)
    # print('Flops:  ' + flops)
    # print('Params: ' + params)  
    # from torchstat import stat

    # stat(model.to(device), (3,224,224))
    from thop import profile
    input = torch.randn(1, 3, 224, 224)
    flops, params = profile(model, inputs=(input, ))    
    print('Flops:  ' + str(flops))
    print('Params: ' + str(params))

def load_smplx_smpl_converter(module_path, func_name):
    """动态加载 SMPL↔SMPL-X 转换函数。
    module_path: Python模块路径(可为文件路径 .py 或模块名)
    func_name: 函数名，比如 'smpl_to_smplx' 或 'smplx_to_smpl'
    返回: 可调用对象 f(verts) -> verts_converted
    """
    import importlib.util
    if module_path.endswith('.py') and osp.exists(module_path):
        spec = importlib.util.spec_from_file_location('smplx_smpl_converter', module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore
    else:
        mod = __import__(module_path, fromlist=['*'])
    assert hasattr(mod, func_name), f"在模块 {module_path} 中未找到函数 {func_name}"
    return getattr(mod, func_name)


def run_ehf_eval(args):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    # 模型
    if args.regressor == 'pymaf_net':
        model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=True)
    else:
        model = hmr(path_config.SMPL_MEAN_PARAMS)
    if args.checkpoint is not None and osp.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location='cpu')
        model.load_state_dict(ckpt['model'], strict=(args.regressor != 'hmr'))
    model.eval().to(device)



    # SMPL用于从旋转/shape生成顶点（与PyMAF一致）
    smpl_neutral = SMPL(path_config.SMPL_MODEL_DIR, create_transl=False).to(device)

    # 转换函数（两种方向择一）
    convert_pred_smpl_to_smplx = None
    convert_gt_smplx_to_smpl = None
    if args.converter_module is not None:
        if args.convert_direction == 'smpl_to_smplx':
            convert_pred_smpl_to_smplx = load_smplx_smpl_converter(args.converter_module, args.converter_func)
        else:
            convert_gt_smplx_to_smpl = load_smplx_smpl_converter(args.converter_module, args.converter_func)
    else:
        # 默认内置：使用 PyMAFX 的权重映射，走 SMPL-X -> SMPL 方向
        from utils.smplx_smpl_convert import smplx_to_smpl
        convert_gt_smplx_to_smpl = lambda v: smplx_to_smpl(v)

    # 数据
    dataset = EHFDataset(args.ehf_root, img_res=args.img_res)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    all_mpvpe = []
    all_pa_mpvpe = []
    all_mpjpe = []
    all_pa_mpjpe = []

    # 加载 SMPL 的 H36M 关节回归器用于骨盆对齐（pelvis index = 0）
    J_regressor_h36m = torch.from_numpy(np.load(path_config.JOINT_REGRESSOR_H36M)).float()  # (17, 6890)

    with torch.no_grad():
        for batch in loader:
            images = batch['img'].to(device)
            gt_mesh_smplx = batch['mesh_gt_smplx'].numpy()  # (B,V,3)
            cam_R = batch['cam_R'].numpy()  # (B,3,3)

            # forward
            if args.regressor == 'pymaf_net':
                preds_dict, _ = model(images)
                pred_rotmat = preds_dict['smpl_out'][-1]['rotmat'].contiguous().view(-1, 24, 3, 3)
                pred_betas = preds_dict['smpl_out'][-1]['theta'][:, 3:13].contiguous()
            else:
                pred_rotmat, pred_betas, _ = model(images)

            smpl_out = smpl_neutral(
                betas=pred_betas,
                body_pose=pred_rotmat[:, 1:],
                global_orient=pred_rotmat[:, 0].unsqueeze(1),
                pose2rot=False,
            )
            pred_vertices_smpl = smpl_out.vertices  # (B, 6890, 3)

            for b in range(pred_vertices_smpl.shape[0]):
                pred_v = pred_vertices_smpl[b].detach().cpu().numpy()
                gt_v_smplx = gt_mesh_smplx[b]
                R = cam_R[b]

                # 统一拓扑后比较
                if convert_pred_smpl_to_smplx is not None:
                    pred_v_cmp = convert_pred_smpl_to_smplx(pred_v)
                    gt_v_cmp = gt_v_smplx
                elif convert_gt_smplx_to_smpl is not None:
                    gt_v_cmp = convert_gt_smplx_to_smpl(gt_v_smplx)
                    pred_v_cmp = pred_v
                else:
                    raise RuntimeError(
                        '未提供SMPL↔SMPL-X转换方法。请通过 --converter_module 与 --converter_func 指定。')

                # 将 GT 网格旋转到相机坐标系（与官方 EHF 评测一致）
                gt_v_cmp = (R @ gt_v_cmp.T).T

                # 尺寸校验
                if pred_v_cmp.shape != gt_v_cmp.shape:
                    raise RuntimeError(f'预测与GT顶点数不一致: pred {pred_v_cmp.shape}, gt {gt_v_cmp.shape}')

                # 1) PA-MPVPE（Procrustes 对齐）
                _, pa_mpvpe = compute_vertex_errors(pred_v_cmp, gt_v_cmp)

                # 2) MPVPE（非PA）：骨盆对齐（使用 H36M 17关节回归器 pelvis=0）
                # J_regressor: (17,6890); vertices: (6890,3)
                J = J_regressor_h36m.numpy()
                pelvis_pred = (J @ pred_v_cmp) [0]   # (3,)
                pelvis_gt   = (J @ gt_v_cmp)   [0]   # (3,)
                pred_v_pelvis_aligned = pred_v_cmp - pelvis_pred[None, :] + pelvis_gt[None, :]
                diff = pred_v_pelvis_aligned - gt_v_cmp
                mpvpe = float(np.sqrt((diff * diff).sum(axis=1)).mean() * 1000.0)

                all_mpvpe.append(mpvpe)
                all_pa_mpvpe.append(pa_mpvpe)

                # 3) MPJPE（非PA，根对齐）
                pred_j = J @ pred_v_cmp        # (17,3)
                gt_j   = J @ gt_v_cmp          # (17,3)
                pred_j_ra = pred_j - pred_j[0:1, :]
                gt_j_ra   = gt_j   - gt_j[0:1, :]
                mpjpe = float(np.sqrt(((pred_j_ra - gt_j_ra) ** 2).sum(axis=1)).mean() * 1000.0)
                all_mpjpe.append(mpjpe)

                # 4) PA-MPJPE（Procrustes 关节级对齐）
                pred_j_pa = rigid_align(pred_j, gt_j)
                pa_mpjpe = float(np.sqrt(((pred_j_pa - gt_j) ** 2).sum(axis=1)).mean() * 1000.0)
                all_pa_mpjpe.append(pa_mpjpe)

    mpvpe_mean = float(np.mean(all_mpvpe)) if len(all_mpvpe) > 0 else float('nan')
    pa_mpvpe_mean = float(np.mean(all_pa_mpvpe)) if len(all_pa_mpvpe) > 0 else float('nan')

    print('*** EHF 评测 (单位: mm) ***')
    print(f'MPVPE (All): {mpvpe_mean:.2f}')
    print(f'PA-MPVPE (All): {pa_mpvpe_mean:.2f}')
    if len(all_mpjpe) > 0:
        print(f'MPJPE (Body-17, pelvis aligned): {float(np.mean(all_mpjpe)):.2f}')
    if len(all_pa_mpjpe) > 0:
        print(f'PA-MPJPE (Body-17): {float(np.mean(all_pa_mpjpe)):.2f}')


def build_argparser():
    parser = argparse.ArgumentParser(description='Evaluate PyMAF on EHF (SMPL-X GT).')
    parser.add_argument('--checkpoint', type=str, default=None, help='模型权重路径')
    parser.add_argument('--regressor', type=str, choices=['hmr', 'pymaf_net'], default='pymaf_net')
    parser.add_argument('--cfg_file', type=str, default='configs/pymaf_config.yaml')

    parser.add_argument('--ehf_root', type=str, default='/data/cyj/code/PyMAFX/data/dataset/human/EHF', help='EHF根目录，包含 data/EHF.json')
    parser.add_argument('--img_res', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--misc', default=None, type=str, nargs='*', help='额外参数（与 parse_args 兼容）')

    # 转换设置：
    # 二选一：
    #  - 将SMPL预测转换为SMPL-X后与GT比较：  --convert_direction smpl_to_smplx --converter_module <module> --converter_func smpl_to_smplx
    #  - 将SMPL-X GT转换为SMPL后与预测比较： --convert_direction smplx_to_smpl --converter_module <module> --converter_func smplx_to_smpl
    parser.add_argument('--convert_direction', type=str, choices=['smpl_to_smplx', 'smplx_to_smpl'], default='smplx_to_smpl')
    parser.add_argument('--converter_module', type=str, default=None, help='转换实现的模块路径(.py文件或模块名)，默认使用内置 smplx->smpl')
    parser.add_argument('--converter_func', type=str, default=None, help='转换函数名，如 smpl_to_smplx 或 smplx_to_smpl')

    return parser


if __name__ == '__main__':
    parser = build_argparser()
    args = parser.parse_args()
    parse_args(args)
    run_ehf_eval(args)
    print_params()


