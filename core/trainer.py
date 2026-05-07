# This script is borrowed and extended from https://github.com/nkolot/SPIN/blob/master/train/trainer.py

LAMBDA_ENTROPY=0.01
import time
import torch
import numpy as np
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
from skimage.transform import resize
from torch.utils.data import DataLoader
import os

import torch.backends.cudnn as cudnn
import torch.optim
import torch.distributed as dist
import torch.utils.data
import torch.utils.data.distributed

from .base_trainer import BaseTrainer
from datasets import MixedDataset, BaseDataset
from models import hmr, pymaf_net, SMPL, teacher_pymaf_net
from utils.pose_utils import compute_similarity_transform_batch
from utils.geometry import batch_rodrigues, perspective_projection, estimate_translation
from core import path_config, constants
from .fits_dict import FitsDict
from .cfgs import cfg
from utils.train_utils import print_args
from utils.iuvmap import iuv_img2map, iuv_map2img
from utils.distillation_loss import create_distillation_loss
from utils.renderer import PyRenderer, IUV_Renderer
try:
    from utils.renderer import PyRenderer, IUV_Renderer
except:
    print('fail to import Renderer.')

import logging
logger = logging.getLogger(__name__)

class Trainer(BaseTrainer):

    def init_fn(self):
        # 如果当前进程是主进程（rank=0），则在summary_writer中记录命令行参数
        if self.options.rank == 0:
            self.summary_writer.add_text('command_args', print_args())

        # 根据配置选择不同的回归器模型，并初始化相应的SMPL模型
        if self.options.regressor == 'hmr':
            # 如果选择的是HMR或SPIN模型，初始化HMR模型并SMPL模型
            self.model = hmr(path_config.SMPL_MEAN_PARAMS, pretrained=True)  # 初始化HMR模型
            self.smpl = SMPL(model_path=path_config.SMPL_MODEL_DIR,  # 初始化SMPL模型
                             batch_size=cfg.TRAIN.BATCH_SIZE,
                             create_transl=False).to(self.device)
        elif self.options.regressor == 'pymaf_net':
            # 如果选择的是PyMAF模型，分别初始化male和female的SMPL模型
            self.smpl_male = SMPL(model_path=path_config.SMPL_MODEL_DIR,
                                  gender='male',
                                  create_transl=False).to(self.device)  # 初始化male SMPL模型
            self.smpl_female = SMPL(model_path=path_config.SMPL_MODEL_DIR,
                                    gender='female',
                                    create_transl=False).to(self.device)  # 初始化female SMPL模型
            self.model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=True)  # 初始化PyMAF模型

            self.smpl = self.model.regressor[0].smpl  # 将模型中的SMPL部分赋值给self.smpl

        # 如果分布式训练被启用，则对模型进行分布式处理
        if self.options.distributed:
            # 对于分布式多进程，DistributedDataParallel构造函数应始终设置单个设备范围
            if self.options.gpu is not None:
                torch.cuda.set_device(self.options.gpu)  # 设置当前使用的GPU设备
                self.model.cuda(self.options.gpu)  # 将模型加载到指定的GPU上
                # 当每个进程使用单个GPU时，我们需要根据GPU总数手动划分批次大小
                self.options.batch_size = int(self.options.batch_size / self.options.ngpus_per_node)  # 调整每个GPU的批次大小
                self.options.workers = int((self.options.workers + self.options.ngpus_per_node - 1) / self.options.ngpus_per_node)  # 调整每个GPU的工作线程数
                self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)  # 将BatchNorm层转换为同步BatchNorm层以适应分布式训练
                self.model = torch.nn.parallel.DistributedDataParallel(self.model, device_ids=[self.options.gpu], output_device=self.options.gpu, find_unused_parameters=True)  # 使用DistributedDataParallel封装模型
            else:
                self.model.cuda()  # 如果未指定GPU，则默认使用第一个GPU
                # 如果device_ids未设置，DistributedDataParallel会自动划分批次大小到所有可用的GPU
                self.model = torch.nn.parallel.DistributedDataParallel(self.model, find_unused_parameters=True)  # 使用DistributedDataParallel封装模型，允许未使用的参数
            self.models_dict = {'model': self.model.module}  # 保存模型字典，使用.module属性以访问原始模型
        else:
            self.model = self.model.to(self.device)  # 如果未启用分布式训练，则将模型加载到指定的设备上
            self.models_dict = {'model': self.model}  # 保存模型字典

        cudnn.benchmark = True  # 启用cuDNN的自动优化

        # 定义不同的损失函数
        # 计算形状的顶点损失，使用L1损失
        self.criterion_shape = nn.L1Loss().to(self.device)
        # 计算二维和三维关键点的损失，使用均方误差损失，不进行降维以便应用置信度加权
        self.criterion_keypoints = nn.MSELoss(reduction='none').to(self.device)
        # 计算SMPL参数回归的损失，使用均方误差损失
        self.criterion_regr = nn.MSELoss().to(self.device)
        # 设置相机的焦距
        self.focal_length = constants.FOCAL_LENGTH

        # 如果配置中指定了预训练模型的检查点，则加载预训练模型
        if self.options.pretrained_checkpoint is not None:
            self.load_pretrained(checkpoint_file=self.options.pretrained_checkpoint)

        # 定义优化器
        self.optimizer = torch.optim.Adam(params=self.model.parameters(),  # 优化模型参数
                                        lr=cfg.SOLVER.BASE_LR,  # 设置学习率
                                        weight_decay=0)  # 设置权重衰减

        self.optimizers_dict = {'optimizer': self.optimizer}  # 保存优化器字典

        # 根据配置选择训练数据集
        if self.options.single_dataset:
            self.train_ds = BaseDataset(self.options, self.options.single_dataname, is_train=True)  # 如果使用单个数据集，则初始化该数据集
        else:
            self.train_ds = MixedDataset(self.options, is_train=True)  # 如果使用混合数据集，则初始化混合数据集

        # 初始化验证数据集
        self.valid_ds = BaseDataset(self.options, self.options.eval_dataset, is_train=False)

        # 根据配置选择是否使用分布式训练
        if self.options.distributed:
            train_sampler = torch.utils.data.distributed.DistributedSampler(self.train_ds)  # 创建训练数据的分布式采样器
            val_sampler = None  # 验证数据不使用分布式采样器
        else:
            train_sampler = None  # 如果不是分布式训练，则训练数据不使用采样器
            val_sampler = None  # 验证数据也不使用采样器

        # 创建训练数据加载器
        self.train_data_loader = DataLoader(
            self.train_ds,  # 使用训练数据集
            batch_size=self.options.batch_size,  # 设置批次大小
            num_workers=self.options.workers,  # 设置工作线程数
            pin_memory=cfg.TRAIN.PIN_MEMORY,  # 设置是否将数据加载到固定内存
            shuffle=(train_sampler is None),  # 如果未使用分布式采样器，则对数据进行洗牌
            sampler=train_sampler,  # 设置训练数据的采样器
            prefetch_factor=4,  # 设置预取因子，即每个worker预取的批次数
            persistent_workers=True,  # 保持worker进程存活
            drop_last=True,  # 丢弃最后一个不完整的批次
            timeout=60  # 设置超时时间，避免无限等待
        )

        # 创建验证数据加载器
        self.valid_loader = DataLoader(
            dataset=self.valid_ds,  # 使用验证数据集
            batch_size=cfg.TEST.BATCH_SIZE,  # 设置验证批次大小
            shuffle=False,  # 验证数据不进行洗牌
            num_workers=cfg.TRAIN.NUM_WORKERS,  # 设置工作线程数
            pin_memory=cfg.TRAIN.PIN_MEMORY,  # 设置是否将数据加载到固定内存
            sampler=val_sampler,  # 设置验证数据的采样器
            prefetch_factor=4  # 设置预取因子，即每个worker预取的批次数
        )

        # 初始化评估累加器字典，用于存储评估过程中的预测值和目标值
        self.evaluation_accumulators = dict.fromkeys(['pred_j3d', 'target_j3d', 'target_theta', 'pred_verts', 'target_verts'])

        # 创建用于可视化的渲染器
        try:
            self.renderer = PyRenderer()  # 初始化渲染器
        except:
            print('No renderer for visualization.')  # 如果渲染器初始化失败，则打印错误信息
            self.renderer = None  # 将渲染器设置为None

        # 如果辅助监督开启，则初始化IUV渲染器
        if cfg.MODEL.PyMAF.AUX_SUPV_ON:
            self.iuv_maker = IUV_Renderer(output_size=cfg.MODEL.PyMAF.DP_HEATMAP_SIZE)  # 初始化IUV渲染器

        # 初始化蒸馏损失函数
        self.distillation_loss = create_distillation_loss(cfg)
        if self.distillation_loss is not None:
            print('蒸馏损失已启用')
            # 加载教师模型
            if hasattr(cfg.LOSS.DISTILLATION, 'TEACHER_MODEL_PATH') and cfg.LOSS.DISTILLATION.TEACHER_MODEL_PATH:
                self.teacher_model = self._load_teacher_model(
                    cfg.LOSS.DISTILLATION.TEACHER_MODEL_PATH,
                    cfg.LOSS.DISTILLATION.TEACHER_MODEL_TYPE,
                    cfg.LOSS.DISTILLATION.FLEXIBLE_LOADING
                )
                if self.teacher_model is not None:
                    self.teacher_model.eval()  # 设置为评估模式
                    print('教师模型加载成功，蒸馏功能已启用')
                else:
                    print('警告：教师模型加载失败，蒸馏功能将不可用')
            else:
                print('警告：未指定教师模型路径，蒸馏功能将不可用')
                self.teacher_model = None
        else:
            self.teacher_model = None

        # 初始化学习率衰减的步数和周期索引
        self.decay_steps_ind = 1
        self.decay_epochs_ind = 1
        
        # 验证SPIN风格数据处理配置
        self._validate_spin_dataset_config()

    def _validate_spin_dataset_config(self):
        """验证SPIN风格数据处理配置是否正确"""
        if not self.options.single_dataset and hasattr(self.train_ds, 'dataset_list'):
            expected_datasets = ['h36m', 'lsp-orig', 'mpii', 'lspet', 'coco', 'mpi-inf-3dhp']
            actual_datasets = self.train_ds.dataset_list
            
            # 检查是否包含所有SPIN数据集
            if set(expected_datasets) == set(actual_datasets):
                logger.info("✓ 使用SPIN风格数据处理：包含所有6个数据集")
                logger.info(f"数据集分布: H36M({self.train_ds.partition[0]:.1%}) - "
                           f"ITW({self.train_ds.partition[4] - self.train_ds.partition[0]:.1%}) - "
                           f"MPI({self.train_ds.partition[5] - self.train_ds.partition[4]:.1%})")
            else:
                missing = set(expected_datasets) - set(actual_datasets)
                extra = set(actual_datasets) - set(expected_datasets)
                if missing:
                    logger.warning(f"缺少SPIN数据集: {missing}")
                if extra:
                    logger.info(f"额外数据集: {extra}")

    def _load_teacher_model(self, teacher_model_path, teacher_model_type='pymaf_net', flexible_loading=True):
        """加载教师模型 - 支持不同架构的模型"""
        try:
            if not os.path.exists(teacher_model_path):
                print(f'教师模型路径不存在: {teacher_model_path}')
                return None
                
            print(f'正在加载教师模型: {teacher_model_path}')
            print(f'教师模型类型: {teacher_model_type}, 灵活加载: {flexible_loading}')
            
            # 加载检查点
            checkpoint = torch.load(teacher_model_path, map_location=self.device)
            print(f'检查点类型: {type(checkpoint)}')
            print(f'检查点键: {list(checkpoint.keys()) if isinstance(checkpoint, dict) else "非字典类型"}')
            
            # 尝试不同的加载方式
            if isinstance(checkpoint, dict):
                if 'model' in checkpoint:
                    state_dict = checkpoint['model']
                    print('检测到标准检查点格式')
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                    print('检测到state_dict格式')
                elif 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    print('检测到model_state_dict格式')
                else:
                    # 显示所有可能的键
                    print(f'可用的键: {list(checkpoint.keys())}')
                    # 尝试找到包含模型权重的键
                    for key in checkpoint.keys():
                        if isinstance(checkpoint[key], dict) and len(checkpoint[key]) > 0:
                            first_key = list(checkpoint[key].keys())[0]
                            if 'weight' in first_key or 'bias' in first_key:
                                state_dict = checkpoint[key]
                                print(f'使用键 {key} 作为state_dict')
                                break
                    else:
                        state_dict = checkpoint
                        print('检测到直接state_dict格式')
            else:
                state_dict = checkpoint
                print('检测到直接state_dict格式')
            
            # 根据配置创建教师模型
            if teacher_model_type == 'auto':
                # 自动选择与学生模型相同的架构
                teacher_model_type = self.options.regressor
            
            if teacher_model_type == 'hmr':
                from models import hmr
                teacher_model = hmr(path_config.SMPL_MEAN_PARAMS, pretrained=False)
                print('创建HMR教师模型')
            elif teacher_model_type == 'pymaf_net':
                from models import teacher_pymaf_net
                teacher_model = teacher_pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=False)
                print('创建PyMAF教师模型')
            else:
                raise ValueError(f"不支持的教师模型类型: {teacher_model_type}")
            
            # 加载权重
            if flexible_loading:
                # 灵活加载：只加载匹配的键
                model_dict = teacher_model.state_dict()
                print(f'学生模型参数数量: {len(model_dict)}')
                print(f'教师模型检查点参数数量: {len(state_dict)}')
                
                # 显示一些示例键
                print(f'学生模型示例键: {list(model_dict.keys())[:5]}')
                print(f'教师模型示例键: {list(state_dict.keys())[:5]}')
                
                pretrained_dict = {k: v for k, v in state_dict.items() 
                                 if k in model_dict and v.shape == model_dict[k].shape}
                
                if pretrained_dict:
                    model_dict.update(pretrained_dict)
                    teacher_model.load_state_dict(model_dict)
                    print(f'灵活加载成功，加载了 {len(pretrained_dict)}/{len(state_dict)} 个参数')
                    
                    # 显示未加载的参数
                    unloaded_keys = [k for k in state_dict.keys() if k not in pretrained_dict]
                    if unloaded_keys:
                        print(f'未加载的参数数量: {len(unloaded_keys)}')
                        if len(unloaded_keys) <= 10:  # 只显示前10个
                            print(f'未加载的参数: {unloaded_keys}')
                else:
                    print('警告：没有找到匹配的参数，将使用随机初始化的权重')
            else:
                # 严格加载
                try:
                    teacher_model.load_state_dict(state_dict)
                    print('教师模型权重完全加载成功')
                except RuntimeError as e:
                    print(f'严格加载失败: {e}')
                    print('建议启用灵活加载 (FLEXIBLE_LOADING=True)')
                    return None
            
            teacher_model = teacher_model.to(self.device)
            
            # 冻结教师模型参数
            for param in teacher_model.parameters():
                param.requires_grad = False
            
            print('教师模型加载完成')
            return teacher_model
                
        except Exception as e:
            print(f'加载教师模型失败: {e}')
            import traceback
            traceback.print_exc()
            return None

    # def finalize(self):
    #     self.fits_dict.save()

    def keypoint_loss(self, pred_keypoints_2d, gt_keypoints_2d, openpose_weight, gt_weight):
        """ 计算二维关键点的重投影损失。
        损失根据置信度加权。
        不同的数据集可能包含不同的关键点。
        """
        conf = gt_keypoints_2d[:, :, -1].unsqueeze(-1).clone()  # 获取关键点的置信度
        conf[:, :25] *= openpose_weight  # 对openpose的关键点应用权重
        conf[:, 25:] *= gt_weight  # 对gt的关键点应用权重
        loss = (conf * self.criterion_keypoints(pred_keypoints_2d, gt_keypoints_2d[:, :, :-1])).mean()  # 计算加权均方误差损失并取平均值
        return loss

    def keypoint_3d_loss(self, pred_keypoints_3d, gt_keypoints_3d, has_pose_3d):
        """ 计算三维关键点损失，仅对那些提供三维关键点标注的样本进行计算。
        损失根据置信度加权。
        """
        pred_keypoints_3d = pred_keypoints_3d[:, 25:, :]  # 仅使用预测的三维关键点的后25个
        conf = gt_keypoints_3d[:, :, -1].unsqueeze(-1).clone()  # 获取关键点的置信度
        gt_keypoints_3d = gt_keypoints_3d[:, :, :-1].clone()  # 仅使用真实关键点的三维坐标
        gt_keypoints_3d = gt_keypoints_3d[has_pose_3d]  # 过滤出有三维关键点标注的样本
        conf = conf[has_pose_3d]  # 过滤出有三维关键点标注的置信度
        pred_keypoints_3d = pred_keypoints_3d[has_pose_3d]  # 过滤出有三维关键点标注的预测关键点
        if len(gt_keypoints_3d) > 0:
            gt_pelvis = (gt_keypoints_3d[:, 2,:] + gt_keypoints_3d[:, 3,:]) / 2  # 计算真实关键点中骨盆的位置
            gt_keypoints_3d = gt_keypoints_3d - gt_pelvis[:, None, :]  # 将真实关键点相对于骨盆进行归一化
            pred_pelvis = (pred_keypoints_3d[:, 2,:] + pred_keypoints_3d[:, 3,:]) / 2  # 计算预测关键点中骨盆的位置
            pred_keypoints_3d = pred_keypoints_3d - pred_pelvis[:, None, :]  # 将预测关键点相对于骨盆进行归一化
            return (conf * self.criterion_keypoints(pred_keypoints_3d, gt_keypoints_3d)).mean()  # 计算加权均方误差损失并取平均值
        else:
            return torch.FloatTensor(1).fill_(0.).to(self.device)  # 如果没有三维关键点标注的样本，则返回零损失

    def shape_loss(self, pred_vertices, gt_vertices, has_smpl):
        """ 计算形状的顶点损失，仅对那些提供SMPL标注的样本进行计算。"""
        pred_vertices_with_shape = pred_vertices[has_smpl]  # 过滤出有SMPL标注的预测顶点
        gt_vertices_with_shape = gt_vertices[has_smpl]  # 过滤出有SMPL标注的真实顶点
        if len(gt_vertices_with_shape) > 0:  # 如果有SMPL标注的样本
            return self.criterion_shape(pred_vertices_with_shape, gt_vertices_with_shape)  # 计算L1损失
        else:
            return torch.FloatTensor(1).fill_(0.).to(self.device)  # 如果没有SMPL标注的样本，则返回零损失

    def smpl_losses(self, pred_rotmat, pred_betas, gt_pose, gt_betas, has_smpl):
        # 过滤出有SMPL标注的预测旋转矩阵
        pred_rotmat_valid = pred_rotmat[has_smpl]
        # 将真实姿态转换为旋转矩阵并过滤出有SMPL标注的姿态
        gt_rotmat_valid = batch_rodrigues(gt_pose.view(-1,3)).view(-1, 24, 3, 3)[has_smpl]
        # 过滤出有SMPL标注的预测Beta参数
        pred_betas_valid = pred_betas[has_smpl]
        # 过滤出有SMPL标注的真实Beta参数
        gt_betas_valid = gt_betas[has_smpl]
        # 计算姿态和Beta参数的回归损失
        if len(pred_rotmat_valid) > 0:
            loss_regr_pose = self.criterion_regr(pred_rotmat_valid, gt_rotmat_valid)  # 计算姿态的均方误差损失
            loss_regr_betas = self.criterion_regr(pred_betas_valid, gt_betas_valid)  # 计算Beta参数的均方误差损失
        else:
            loss_regr_pose = torch.FloatTensor(1).fill_(0.).to(self.device)  # 如果没有SMPL标注的样本，则返回零姿态损失
            loss_regr_betas = torch.FloatTensor(1).fill_(0.).to(self.device)  # 如果没有SMPL标注的样本，则返回零Beta损失
        return loss_regr_pose, loss_regr_betas  # 返回姿态和Beta参数的损失

    def body_uv_losses(self, u_pred, v_pred, index_pred, ann_pred, uvia_list, has_iuv=None):
        # 获取批次大小
        batch_size = index_pred.size(0)
        # 获取设备（CPU或GPU）
        device = index_pred.device

        # 从uvia_list中提取Umap, Vmap, Imap, Annmap
        Umap, Vmap, Imap, Annmap = uvia_list

        # 如果传入了has_iuv参数
        if has_iuv is not None:
            # 检查has_iuv中是否包含True值
            if torch.sum(has_iuv.float()) > 0:
                # 根据has_iuv筛选u_pred, v_pred, index_pred, ann_pred
                u_pred = u_pred[has_iuv] if u_pred is not None else u_pred
                v_pred = v_pred[has_iuv] if v_pred is not None else v_pred
                index_pred = index_pred[has_iuv] if index_pred is not None else index_pred
                ann_pred = ann_pred[has_iuv] if ann_pred is not None else ann_pred
                # 根据has_iuv筛选Umap, Vmap, Imap, Annmap
                Umap, Vmap, Imap = Umap[has_iuv], Vmap[has_iuv], Imap[has_iuv]
                Annmap = Annmap[has_iuv] if Annmap is not None else Annmap
            else:
                # 如果has_iuv中没有True值，返回四个零张量
                return (torch.zeros(1).to(device), torch.zeros(1).to(device), torch.zeros(1).to(device), torch.zeros(1).to(device))

        # 计算标签的索引，即预测的分割索引
        Itarget = torch.argmax(Imap, dim=1)
        # 将Itarget转化为一维张量，并设置数据类型为int64
        Itarget = Itarget.view(-1).to(torch.int64)

        # 调整index_pred的维度以适应交叉熵损失函数的输入格式
        index_pred = index_pred.permute([0, 2, 3, 1]).contiguous()
        # 将index_pred转化为一维张量
        index_pred = index_pred.view(-1, Imap.size(1))

        # 计算分割索引损失
        loss_IndexUV = F.cross_entropy(index_pred, Itarget)

        # 如果cfg.LOSS.POINT_REGRESSION_WEIGHTS大于0，则计算u和v的平滑L1损失
        if cfg.LOSS.POINT_REGRESSION_WEIGHTS > 0:
            # 计算u的平滑L1损失
            loss_U = F.smooth_l1_loss(u_pred[Imap > 0], Umap[Imap > 0], reduction='sum') / batch_size
            # 计算v的平滑L1损失
            loss_V = F.smooth_l1_loss(v_pred[Imap > 0], Vmap[Imap > 0], reduction='sum') / batch_size

            # 根据cfg.LOSS.POINT_REGRESSION_WEIGHTS调整loss_U和loss_V的权重
            loss_U *= cfg.LOSS.POINT_REGRESSION_WEIGHTS
            loss_V *= cfg.LOSS.POINT_REGRESSION_WEIGHTS
        else:
            # 如果cfg.LOSS.POINT_REGRESSION_WEIGHTS为0，则不计算loss_U和loss_V，直接返回零张量
            loss_U, loss_V = torch.zeros(1).to(device), torch.zeros(1).to(device)

        # 如果ann_pred为None，则不计算loss_segAnn
        if ann_pred is None:
            loss_segAnn = None
        else:
            # 计算标签的索引，即预测的分割标签
            Anntarget = torch.argmax(Annmap, dim=1)
            # 将Anntarget转化为一维张量，并设置数据类型为int64
            Anntarget = Anntarget.view(-1).to(torch.int64)
            # 调整ann_pred的维度以适应交叉熵损失函数的输入格式
            ann_pred = ann_pred.permute([0, 2, 3, 1]).contiguous()
            # 将ann_pred转化为一维张量
            ann_pred = ann_pred.view(-1, Annmap.size(1))
            # 计算分割标签损失
            loss_segAnn = F.cross_entropy(ann_pred, Anntarget)

        # 返回所有计算得到的损失
        return loss_U, loss_V, loss_IndexUV, loss_segAnn

    def train(self, epoch):
        """训练过程."""
        # 如果使用分布式训练，设置当前epoch
        if self.options.distributed:
            self.train_data_loader.sampler.set_epoch(epoch)

        # 将模型设置为训练模式
        self.model.train()

        # 学习率衰减
        if self.decay_epochs_ind < len(cfg.SOLVER.EPOCHS) and epoch == cfg.SOLVER.EPOCHS[self.decay_epochs_ind]:
            # 获取当前学习率
            lr = self.optimizer.param_groups[0]['lr']
            # 计算新的学习率
            lr_new = lr * cfg.SOLVER.GAMMA
            # 打印学习率衰减信息
            print('Decay the learning on epoch {} from {} to {}'.format(epoch, lr, lr_new))
            # 更新所有参数组的学习率
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr_new
            # 再次获取学习率以确保更新成功
            lr = self.optimizer.param_groups[0]['lr']
            assert lr == lr_new
            # 更新衰减索引
            self.decay_epochs_ind += 1
        
        # 如果rank为0，设置进度条
        if self.options.rank == 0:
            pbar = tqdm(desc=self.options.log_name + ' Epoch ' + str(epoch),
                                            total=len(self.train_ds) // cfg.TRAIN.BATCH_SIZE,
                                            initial=self.checkpoint_batch_idx)

        # 遍历一个epoch中的所有批次
        for step, batch in enumerate(self.train_data_loader, self.checkpoint_batch_idx):
            try:
                if self.options.rank == 0:
                    # 更新进度条
                    pbar.update(1)

                # 增加训练步数计数
                self.step_count += 1
                # 将batch中的所有Tensor数据移动到指定设备
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k,v in batch.items()}
                # 进行训练步骤
                out = self.train_step(batch)
            except Exception as e:
                logger.error(f'Error in training step {step}: {str(e)}')
                # 跳过这个批次，继续下一个
                continue

            # 每5000步保存一次模型（仅rank为0的进程执行）
            if self.step_count % 5000 == 0 and self.options.rank == 0:
                if self.options.single_dataset and self.options.single_dataname == 'surreal':
                    # 进行验证
                    self.validate()
                    # 评估性能
                    performance = self.evaluate()
                    # 判断是否为最佳性能
                    is_best = performance < self.best_performance
                    if is_best:
                        # 记录最佳性能，保存模型
                        logger.info('Best performance achived, saved it!')
                        self.best_performance = performance
                    # 保存检查点
                    self.saver.save_checkpoint(self.models_dict, self.optimizers_dict, epoch+1, 0, cfg.TRAIN.BATCH_SIZE,
                                                self.step_count, is_best, save_by_step=True)

            # 每summary_steps步记录一次tensorboard日志（仅rank为0的进程执行）
            if self.step_count % cfg.TRAIN_VIS_ITER_FERQ == 0 and self.options.rank == 0:
                # 设置模型为评估模式
                self.model.eval()
                # 可视化训练过程
                self.visualize(self.step_count, batch, 'train', **out)
                # 设置模型回训练模式
                self.model.train()

        # 关闭进度条（仅rank为0的进程执行）
        if self.options.rank == 0:
            pbar.close()

        # 训练完成后，清除检查点信息（仅在下一个epoch开始前执行一次）
        self.checkpoint = None
        # 返回
        return
    def train_step(self, input_batch):
        # 将模型设置为训练模式
        self.model.train()

        # 从批次中获取数据
        images = input_batch['img']  # 输入图像
        gt_keypoints_2d = input_batch['keypoints']  # 2D 关键点
        gt_pose = input_batch['pose']  # SMPL 姿态参数
        gt_betas = input_batch['betas']  # SMPL beta 参数
        gt_joints = input_batch['pose_3d']  # 3D 姿态
        has_smpl = input_batch['has_smpl'].to(torch.bool)  # 标志，指示 SMPL 参数是否有效
        has_pose_3d = input_batch['has_pose_3d'].to(torch.bool)  # 标志，指示 3D 姿态是否有效
        is_flipped = input_batch['is_flipped']  # 标志，指示图像是否在数据增强期间被翻转
        rot_angle = input_batch['rot_angle']  # 数据增强期间使用的旋转角度
        dataset_name = input_batch['dataset_name']  # 图像所属的数据集名称
        indices = input_batch['sample_index']  # 示例在数据集中的索引
        batch_size = images.shape[0]  # 批次大小

        # 获取 GT 顶点和模型关节
        # 注意 gt_model_joints 与 gt_joints 不同，因为它是从 SMPL 得到的
        gt_out = self.smpl(betas=gt_betas, body_pose=gt_pose[:,3:], global_orient=gt_pose[:,:3])
        gt_model_joints = gt_out.joints
        gt_vertices = gt_out.vertices
        opt_pose, opt_betas = gt_pose, gt_betas

        # 使用优化后的参数生成模型输出
        opt_output = self.smpl(betas=opt_betas, body_pose=opt_pose[:,3:], global_orient=opt_pose[:,:3])
        opt_vertices = opt_output.vertices
        opt_joints = opt_output.joints

        # 将优化后的顶点添加到输入批次中
        input_batch['verts'] = opt_vertices

        # 将 2D 关键点从 [-1,1] 反归一化到像素空间
        gt_keypoints_2d_orig = gt_keypoints_2d.clone()
        gt_keypoints_2d_orig[:, :, :-1] = 0.5 * self.options.img_res * (gt_keypoints_2d_orig[:, :, :-1] + 1)

        # 估计相机平移，给定模型关节和2D关键点
        # 通过对加权最小二乘损失的最小化来实现
        gt_cam_t = estimate_translation(gt_model_joints, gt_keypoints_2d_orig, focal_length=self.focal_length, img_size=self.options.img_res)
        opt_cam_t = estimate_translation(opt_joints, gt_keypoints_2d_orig, focal_length=self.focal_length, img_size=self.options.img_res)

        # 获取拟合的 SMPL 参数作为伪真实值
        valid_fit = has_smpl

        # 渲染密集对应关系
        if self.options.regressor == 'pymaf_net' and cfg.MODEL.PyMAF.AUX_SUPV_ON:
            gt_cam_t_nr = opt_cam_t.detach().clone()
            gt_camera = torch.zeros(gt_cam_t_nr.shape).to(gt_cam_t_nr.device)
            gt_camera[:, 1:] = gt_cam_t_nr[:, :2]
            gt_camera[:, 0] = (2. * self.focal_length / self.options.img_res) / gt_cam_t_nr[:, 2]
            iuv_image_gt = torch.zeros((batch_size, 3, cfg.MODEL.PyMAF.DP_HEATMAP_SIZE, cfg.MODEL.PyMAF.DP_HEATMAP_SIZE)).to(self.device)
            if torch.sum(valid_fit.float()) > 0:
                iuv_image_gt[valid_fit] = self.iuv_maker.verts2iuvimg(opt_vertices[valid_fit], cam=gt_camera[valid_fit])  # [B, 3, 56, 56]
            input_batch['iuv_image_gt'] = iuv_image_gt

            uvia_list = iuv_img2map(iuv_image_gt)

        # 将图像输入网络以预测相机和平移参数
        if self.options.regressor == 'hmr':
            pred_rotmat, pred_betas, pred_camera = self.model(images)
            # torch.Size([32, 24, 3, 3]) torch.Size([32, 10]) torch.Size([32, 3])
        elif self.options.regressor == 'pymaf_net':
            preds_dict, _ = self.model(images)

        output = preds_dict
        loss_dict = {}

        # 如果使用 PyMAF 网络且启用辅助监督，计算密集对应关系损失
        if self.options.regressor == 'pymaf_net' and cfg.MODEL.PyMAF.AUX_SUPV_ON:
            dp_out = preds_dict['dp_out']
            for i in range(len(dp_out)):
                r_i = i - len(dp_out)

                u_pred, v_pred, index_pred, ann_pred = dp_out[r_i]['predict_u'], dp_out[r_i]['predict_v'], dp_out[r_i]['predict_uv_index'], dp_out[r_i]['predict_ann_index']
                if index_pred.shape[-1] == iuv_image_gt.shape[-1]:
                    uvia_list_i = uvia_list
                else:
                    iuv_image_gt_i = F.interpolate(iuv_image_gt, u_pred.shape[-1], mode='nearest')
                    uvia_list_i = iuv_img2map(iuv_image_gt_i)

                loss_U, loss_V, loss_IndexUV, loss_segAnn = self.body_uv_losses(u_pred, v_pred, index_pred, ann_pred,
                                                                                uvia_list_i, valid_fit)
                loss_dict[f'loss_U{r_i}'] = loss_U
                loss_dict[f'loss_V{r_i}'] = loss_V
                loss_dict[f'loss_IndexUV{r_i}'] = loss_IndexUV
                loss_dict[f'loss_segAnn{r_i}'] = loss_segAnn

        # 设置循环长度，根据不同的回归器
        len_loop = len(preds_dict['smpl_out']) if self.options.regressor == 'pymaf_net' else 1

        # 对于每个循环，计算不同类型的损失
        for l_i in range(len_loop):
            if self.options.regressor == 'pymaf_net':
                if l_i == 0:
                    # 跳过初始参数（平均姿态）
                    continue
                pred_rotmat = preds_dict['smpl_out'][l_i]['rotmat']
                pred_betas = preds_dict['smpl_out'][l_i]['theta'][:, 3:13]
                pred_camera = preds_dict['smpl_out'][l_i]['theta'][:, :3]

            # 使用预测的参数生成!模型输出
            pred_output = self.smpl(betas=pred_betas, body_pose=pred_rotmat[:,1:],
                                    global_orient=pred_rotmat[:,0].unsqueeze(1), pose2rot=False)
            pred_vertices = pred_output.vertices
            pred_joints = pred_output.joints

            # 将弱透视相机 [s, tx, ty] 转换为 3D 中的相机平移 [tx, ty, tz]，给定边界框大小
            # 这个相机平移可以用于完全透视投影
            pred_cam_t = torch.stack([pred_camera[:,1],
                                    pred_camera[:,2],
                                    2*self.focal_length/(self.options.img_res * pred_camera[:,0]+1e-9)], dim=-1)

            camera_center = torch.zeros(batch_size, 2, device=self.device)
            # 计算预测的2D关键点
            pred_keypoints_2d = perspective_projection(pred_joints,
                                                    rotation=torch.eye(3, device=self.device).unsqueeze(0).expand(batch_size, -1, -1),
                                                    translation=pred_cam_t,
                                                    focal_length=self.focal_length,
                                                    camera_center=camera_center)
            # 归一化关键点到 [-1,1]
            pred_keypoints_2d = pred_keypoints_2d / (self.options.img_res / 2.)

            # 计算 SMPL 参数的回归损失
            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas, opt_pose, opt_betas, valid_fit)
            loss_regr_pose *= cfg.LOSS.POSE_W
            loss_regr_betas *= cfg.LOSS.SHAPE_W
            loss_dict['loss_regr_pose_{}'.format(l_i)] = loss_regr_pose
            loss_dict['loss_regr_betas_{}'.format(l_i)] = loss_regr_betas

            # 计算2D关键点的重投影损失
            if cfg.LOSS.KP_2D_W > 0:
                loss_keypoints = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d,
                                                    self.options.openpose_train_weight,
                                                    self.options.gt_train_weight) * cfg.LOSS.KP_2D_W
                loss_dict['loss_keypoints_{}'.format(l_i)] = loss_keypoints

            # 计算3D关键点损失
            loss_keypoints_3d = self.keypoint_3d_loss(pred_joints, gt_joints, has_pose_3d) * cfg.LOSS.KP_3D_W
            loss_dict['loss_keypoints_3d_{}'.format(l_i)] = loss_keypoints_3d

            # 计算每个顶点的形状损失
            if cfg.LOSS.VERT_W > 0:
                loss_shape = self.shape_loss(pred_vertices, opt_vertices, valid_fit) * cfg.LOSS.VERT_W
                loss_dict['loss_shape_{}'.format(l_i)] = loss_shape

            # 计算相机损失，强制网络预测正值深度
            loss_cam = ((torch.exp(-pred_camera[:,0]*10)) ** 2 ).mean()
            loss_dict['loss_cam_{}'.format(l_i)] = loss_cam

        # 对于字典中的每个损失值，如果其形状大于0，则取第一个元素
        for key in loss_dict:
            if len(loss_dict[key].shape) > 0:
                loss_dict[key] = loss_dict[key][0]

        #todo# ========== 信息熵正则loss集成 =============
        if self.options.regressor == 'pymaf_net':
            # 检查所有regressor的entropy loss
            for i, reg in enumerate(self.model.regressor):
                # 检查新的entropy loss (TEST_NUM==44)
                if hasattr(reg, 'last_entropy_loss'):
                    lambda_entropy = LAMBDA_ENTROPY  # 推荐初始值，可根据实验调整
                    loss_dict[f'entropy_loss_{i}'] = lambda_entropy * reg.last_entropy_loss
                
                # 检查旧的entropy loss (兼容之前的实现)
                elif hasattr(reg, 'last_entropy_pose'):
                    lambda_entropy = LAMBDA_ENTROPY  # 推荐初始值，可根据实验调整
                    entropy_loss = -(
                        reg.last_entropy_pose +
                        reg.last_entropy_shape +
                        reg.last_entropy_cam
                    )
                    loss_dict[f'entropy_loss_{i}'] = lambda_entropy * entropy_loss
                
                # 检查olproj_loss
                if hasattr(reg, 'olproj_loss'):
                    loss_dict[f'olproj_loss_{i}'] = reg.olproj_loss
                                    # 检查olproj_loss
                if hasattr(reg, 'ent_loss'):
                    loss_dict[f'ent_loss_{i}'] = reg.ent_loss
        # ========== END =============

        # 计算蒸馏损失
        if self.distillation_loss is not None and self.teacher_model is not None:
            with torch.no_grad():
                teacher_outputs, _ = self.teacher_model(images)
            
            distillation_losses = self.distillation_loss(output, teacher_outputs)
            
            # 将蒸馏损失添加到损失字典中
            for loss_name, loss_value in distillation_losses.items():
                loss_dict[f'distill_{loss_name}'] = loss_value * cfg.LOSS.DISTILLATION.ALPHA
            
            # 计算总的损失（包括蒸馏损失）
            total_loss = torch.stack(list(loss_dict.values())).sum()
        else:
            # 计算总的损失
            total_loss = torch.stack(list(loss_dict.values())).sum()

        # 反向传播和优化
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        # 为 tensorboard 日志打包输出参数
        output.update({'pred_vertices': pred_vertices.detach(),
                        'opt_vertices': opt_vertices,
                        'pred_cam_t': pred_cam_t.detach(),
                        'opt_cam_t': opt_cam_t})
        loss_dict['loss'] = total_loss.detach().item()

        # 每100步记录一次损失到 tensorboard
        #todo ------每一百步变为当前步数是记录频率的倍数------
        if self.step_count % cfg.TRAIN.LOG_FERQ == 0:
        #todo------------------------------------------------
            if self.options.multiprocessing_distributed:
                for loss_name, val in loss_dict.items():
                    val = val / self.options.world_size
                    if not torch.is_tensor(val):
                        val = torch.Tensor([val]).to(self.device)
                    dist.all_reduce(val)
                    loss_dict[loss_name] = val
            if self.options.rank == 0:
                for loss_name, val in loss_dict.items():
                    self.summary_writer.add_scalar('losses/{}'.format(loss_name), val, self.step_count)
                # 单独记录正则损失到tensorboard
                for loss_name, val in loss_dict.items():
                    if 'entropy_loss' in loss_name:
                        self.summary_writer.add_scalar('reg_loss/{}'.format(loss_name), val, self.step_count)
                    elif 'olproj_loss' in loss_name:
                        self.summary_writer.add_scalar('reg_loss/{}'.format(loss_name), val, self.step_count)

        return {'preds': output, 'losses': loss_dict}

    def fit(self):
        # 运行训练，迭代次数为num_epochs轮次
        for epoch in tqdm(range(self.epoch_count, self.options.num_epochs), total=self.options.num_epochs, initial=self.epoch_count):
            self.epoch_count = epoch
            self.train(epoch)  # 调用train方法进行一轮训练

            self.validate()  # 调用validate方法进行验证

            if self.options.rank == 0:
                performance = self.evaluate()  # 调用evaluate方法评估性能
                # 记录学习率
                for param_group in self.optimizer.param_groups:
                    print(f'Learning rate {param_group["lr"]}')  # 打印当前学习率
                    self.summary_writer.add_scalar('lr/model_lr', param_group['lr'], global_step=self.epoch_count)  # 将学习率写入日志

                is_best = performance < self.best_performance  # 如果当前性能优于最好性能
                if is_best:
                    logger.info('Best performance achived, saved it!')  # 打印信息
                    self.best_performance = performance  # 更新最好性能
                self.saver.save_checkpoint(self.models_dict, self.optimizers_dict, epoch+1, 0, cfg.TRAIN.BATCH_SIZE, self.step_count, is_best)  # 保存模型和优化器的状态

        return

    @torch.no_grad()
    def validate(self):
        self.model.eval()  # 将模型设置为验证模式
        start = time.time()
        logger.info('Start Validation.')  # 打印开始验证信息

        # 初始化评估累加器
        for k, v in self.evaluation_accumulators.items():
            self.evaluation_accumulators[k] = []

        # 加载H36m关节的回归器
        J_regressor = torch.from_numpy(np.load(path_config.JOINT_REGRESSOR_H36M)).float()

        # 根据评估数据集选择不同的关节映射表
        joint_mapper_h36m = constants.H36M_TO_J17 if self.options.eval_dataset == 'mpi-inf-3dhp' else constants.H36M_TO_J14
        joint_mapper_gt = constants.J24_TO_J17 if self.options.eval_dataset == 'mpi-inf-3dhp' else constants.J24_TO_J14

        # 如果rank为0，则显示进度条
        if self.options.rank == 0:
            pbar = tqdm(desc='Eval', total=len(self.valid_ds) // cfg.TEST.BATCH_SIZE)

        # 遍历验证数据加载器中的每个批次
        for i, target in enumerate(self.valid_loader):
            if self.options.rank == 0:
                pbar.update(1)  # 更新进度条

            inp = target['img'].to(self.device, non_blocking=True)  # 将输入图像移动到设备
            J_regressor_batch = J_regressor[None, :].expand(inp.shape[0], -1, -1).contiguous().to(self.device, non_blocking=True)  # 扩展J_regressor以适应当前批次

            # 根据数据集获取GT顶点和模型关节
            gt_betas = target['betas'].to(self.device)  # 将GT beta参数移动到设备
            gt_pose = target['pose'].to(self.device)  # 将GT pose参数移动到设备

            if 'h36m' in self.options.eval_dataset:  # 如果当前验证数据集为H36m
                gt_out = self.mesh_model(betas=gt_betas, body_pose=gt_pose[:, 3:], global_orient=gt_pose[:, :3])  # 使用mesh_model获取GT输出
                gt_model_joints = gt_out.joints  # 获取GT关节
                gt_vertices = gt_out.vertices  # 获取GT顶点
                target['verts'] = gt_vertices  # 将GT顶点保存到target字典

            elif '3dpw' in self.options.eval_dataset:  # 如果当前验证数据集为3DPW
                # 获取渲染形状的14个公共关节
                gender = target['gender'].to(self.device)  # 将性别信息移动到设备
                gt_vertices = self.smpl_male(global_orient=gt_pose[:, :3], body_pose=gt_pose[:, 3:], betas=gt_betas).vertices  # 使用男性SMPL模型获取GT顶点
                gt_vertices_female = self.smpl_female(global_orient=gt_pose[:, :3], body_pose=gt_pose[:, 3:], betas=gt_betas).vertices  # 使用女性SMPL模型获取GT顶点
                gt_vertices[gender == 1, :, :] = gt_vertices_female[gender == 1, :, :]  # 根据性别信息选择相应的顶点
                gt_keypoints_3d = torch.matmul(J_regressor_batch, gt_vertices)  # 计算3D关键点
                gt_pelvis = gt_keypoints_3d[:, [0], :].clone()  # 获取骨盆位置
                #todo-------增强可阅读性-
                gt_keypoints_3d = gt_keypoints_3d[:, joint_mapper_h36m, :] 
                target_j3d = gt_keypoints_3d - gt_pelvis    
                target['target_j3d'] = target_j3d  # 将归一化后的3D关键点保存到target字典
                target['verts'] = gt_vertices  # 将GT顶点保存到target字典

            # 在设备上加载输入图像和J_regressor_batch
            inp = target['img'].to(self.device, non_blocking=True)
            J_regressor_batch = J_regressor[None, :].expand(inp.shape[0], -1, -1).contiguous().to(self.device, non_blocking=True)

            pred_dict, _ = self.model(inp, J_regressor=J_regressor_batch)  # 使用模型进行预测

            if self.options.rank == 0:
                if cfg.TRAIN.VAL_LOOP:
                    preds_list = pred_dict['smpl_out']  # 如果训练过程中使用多次循环，获取所有预测结果
                else:
                    preds_list = pred_dict['smpl_out'][-1:]  # 否则，只获取最后一次预测结果

                # 对每个预测结果进行处理
                for preds in preds_list:
                    # 将预测的3D关键点转换为14个关键点格式
                    n_kp = preds['kp_3d'].shape[-2]  # 获取关键点的数量
                    pred_j3d = preds['kp_3d'].view(-1, n_kp, 3).cpu().numpy()  # 将预测的3D关键点转换为numpy数组

                    # 根据数据集获取目标3D关键点
                    if 'h36m' in self.options.eval_dataset:
                        target_j3d = target['pose_3d'].cpu()  # 获取目标3D姿态
                        target_j3d = target_j3d[:, joint_mapper_gt, :-1]  # 映射到14个关键点
                    elif '3dpw' in self.options.eval_dataset:
                        target_j3d = target['target_j3d'].cpu()  # 直接获取目标3D关键点

                    pred_verts = preds['verts'].cpu().numpy()  # 获取预测的顶点
                    target_verts = target['verts'].to('cpu').numpy()  # 获取目标顶点

                    batch_len = target['betas'].shape[0]  # 获取当前批次的长度

                    # 将预测和目标的关键点及顶点保存到评估累加器中
                    self.evaluation_accumulators['pred_verts'].append(pred_verts)
                    self.evaluation_accumulators['target_verts'].append(target_verts)
                    self.evaluation_accumulators['pred_j3d'].append(pred_j3d)
                    self.evaluation_accumulators['target_j3d'].append(target_j3d)

                # 按照频率可视化验证结果
                if (i + 1) % cfg.VAL_VIS_BATCH_FREQ == 0 and self.options.rank == 0:
                    self.visualize(i, target, 'valid', pred_dict)  # 调用visualize方法进行可视化

            del pred_dict, _  # 删除预测结果和损失值以释放内存

            batch_time = time.time() - start  # 计算当前批次的处理时间

        if self.options.rank == 0:
            pbar.close()  # 关闭进度条

    def evaluate(self):
        if cfg.TRAIN.VAL_LOOP:
            step = cfg.MODEL.PyMAF.N_ITER + 1  # 如果训练过程中使用多次循环，步骤数为N_ITER+1
        else:
            step = 1  # 否则，步骤数为1
        
        num_poses = len(self.evaluation_accumulators['pred_j3d']) * cfg.TRAIN.BATCH_SIZE // step  # 计算评估的姿势数量
        print(f'正在评估 {num_poses} 个姿势 ...')  # 打印评估信息
#todo--------------这里有些不一样--------------------------------------
        # 对每个步骤进行评估
        for loop_id in range(step):
            # 获取预测和目标的3D关键点
            pred_j3ds = self.evaluation_accumulators['pred_j3d'][loop_id::step]  # 获取预测的关键点
            pred_j3ds = np.vstack(pred_j3ds)  # 将预测的关键点堆叠成一个数组
            pred_j3ds = torch.from_numpy(pred_j3ds).float()  # 将预测的关键点转换为torch张量

            target_j3ds = self.evaluation_accumulators['target_j3d'][loop_id::step]  # 获取目标的关键点
            target_j3ds = np.vstack(target_j3ds)  # 将目标的关键点堆叠成一个数组
            target_j3ds = torch.from_numpy(target_j3ds).float()  # 将目标的关键点转换为torch张量

            # 计算绝对误差（MPJPE）
            errors = torch.sqrt(((pred_j3ds - target_j3ds) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()  # 计算每个样本的MPJPE
            S1_hat = compute_similarity_transform_batch(pred_j3ds.numpy(), target_j3ds.numpy())  # 计算相似性转换
            S1_hat = torch.from_numpy(S1_hat).float()
            errors_pa = torch.sqrt(((S1_hat - target_j3ds) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()  # 计算PA-MPJPE

            # 获取预测和目标的顶点
            pred_verts = self.evaluation_accumulators['pred_verts'][loop_id::step]  # 获取预测的顶点
            pred_verts = np.vstack(pred_verts)  # 将预测的顶点堆叠成一个数组
            pred_verts = torch.from_numpy(pred_verts).float()  # 将预测的顶点转换为torch张量

            target_verts = self.evaluation_accumulators['target_verts'][loop_id::step]  # 获取目标的顶点
            target_verts = np.vstack(target_verts)  # 将目标的顶点堆叠成一个数组
            target_verts = torch.from_numpy(target_verts).float()  # 将目标的顶点转换为torch张量
            errors_pve = torch.sqrt(((pred_verts - target_verts) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()  # 计算PVE
#todo--------------------------------------------------------------------------------
            m2mm = 1000  # 米到毫米的转换因子
            pve = np.mean(errors_pve) * m2mm  # 计算平均PVE
            mpjpe = np.mean(errors) * m2mm  # 计算平均MPJPE
            pa_mpjpe = np.mean(errors_pa) * m2mm  # 计算平均PA-MPJPE

            eval_dict = {
                'mpjpe': mpjpe,
                'pa-mpjpe': pa_mpjpe,
                'pve': pve,
            }  # 构建评估字典
            #todo 此处逻辑有错误loop_id -= step 可能会导致循环提前结束或进入负数索引--------
            # loop_id -= step  # 调整loop_id以确保索引正确
            # # 打印评估结果
            # log_str = f'轮次 {self.epoch_count}, 步骤 {loop_id}  '
            #==============================================================
            log_str = f'Epoch {self.epoch_count}, {self.valid_ds.dataset} 样本数量: {len(errors)}, 第 {loop_id} 步  '
            #todo-------------------------------------------------------------
            log_str += ' '.join([f'{k.upper()}: {v:.4f},' for k, v in eval_dict.items()])
            logger.info(log_str)

            # 将评估结果写入日志
            for k, v in eval_dict.items():
                self.summary_writer.add_scalar(f'eval_error/{k}_{loop_id}', v, global_step=self.epoch_count)

        # 清空评估累加器
        for k, v in self.evaluation_accumulators.items():
            self.evaluation_accumulators[k].clear()

        return pa_mpjpe  # 返回PA-MPJPE作为评估结果

    @torch.no_grad()
    #todo这里代指输出的可视化图
    def visualize(self, it, target, stage, preds, losses=None):
        theta = preds['smpl_out'][-1]['theta']  # 获取最后一步的theta参数
        # 获取预测的顶点
        pred_verts = preds['smpl_out'][-1]['verts'].cpu().numpy() if 'verts' in preds['smpl_out'][-1] else None
        cam_pred = theta[:, :3].detach()  # 获取预测的相机参数

        # 根据配置决定是否使用辅助监督
        dp_out = preds['dp_out'][-1] if cfg.MODEL.PyMAF.AUX_SUPV_ON else None

        images = target['img']  # 获取输入图像
        # 对图像进行反归一化
        images = images * torch.tensor([0.229, 0.224, 0.225], device=images.device).reshape(1, 3, 1, 1) + \
                 torch.tensor([0.485, 0.456, 0.406], device=images.device).reshape(1, 3, 1, 1)
        imgs_np = images.cpu().numpy()  # 将图像转换为numpy数组

        vis_img_full = []  # 用于保存最终的可视化图像
        vis_n = min(len(theta), 16)  # 选择最多16个样本进行可视化
        vis_img = []

        # 遍历每个样本
        for b in range(vis_n):
            cam_t = cam_pred[b].cpu().numpy()  # 获取当前样本的相机参数
            smpl_verts = target['verts'][b].cpu().numpy()  # 获取当前样本的GT顶点
            smpl_verts_pred = pred_verts[b] if pred_verts is not None else None  # 获取当前样本的预测顶点

            render_imgs = []  # 用于保存当前样本的各个渲染图像

            img_vis = np.transpose(imgs_np[b], (1, 2, 0)) * 255  # 转换图像格式
            img_vis = img_vis.astype(np.uint8)  # 转换图像数据类型

            render_imgs.append(img_vis)  # 添加原始图像

            # 渲染预测的网格
            render_imgs.append(self.renderer(
                smpl_verts,
                self.smpl.faces,
                img=img_vis,
                cam=cam_t,
            ))

            # 如果使用辅助监督，则添加GT和预测的IUV图像
            if cfg.MODEL.PyMAF.AUX_SUPV_ON:
                if stage == 'train':
                    iuv_image_gt = target['iuv_image_gt'][b].detach().cpu().numpy()  # 获取GT IUV图像
                    iuv_image_gt = np.transpose(iuv_image_gt, (1, 2, 0)) * 255  # 转换图像格式
                    iuv_image_gt_resized = resize(iuv_image_gt, (img_vis.shape[0], img_vis.shape[1]), preserve_range=True, anti_aliasing=True)  # 调整图像大小
                    render_imgs.append(iuv_image_gt_resized.astype(np.uint8))  # 添加GT IUV图像

                # 获取预测的IUV图像
                pred_iuv_list = [dp_out['predict_u'][b:b + 1], dp_out['predict_v'][b:b + 1],
                                 dp_out['predict_uv_index'][b:b + 1], dp_out['predict_ann_index'][b:b + 1]]
                iuv_image_pred = iuv_map2img(*pred_iuv_list)[0].detach().cpu().numpy()  # 转换IUV映射为图像
                iuv_image_pred = np.transpose(iuv_image_pred, (1, 2, 0)) * 255  # 转换图像格式
                iuv_image_pred_resized = resize(iuv_image_pred, (img_vis.shape[0], img_vis.shape[1]), preserve_range=True,
                                                anti_aliasing=True)  # 调整图像大小
                render_imgs.append(iuv_image_pred_resized.astype(np.uint8))  # 添加预测的IUV图像

            # 如果有预测的顶点，则渲染预测的网格
            if smpl_verts_pred is not None:
                render_imgs.append(self.renderer(
                    smpl_verts_pred,
                    self.smpl.faces,
                    img=img_vis,
                    cam=cam_t,
                ))

            # 将各个渲染图像拼接成一张图像
            img = np.concatenate(render_imgs, axis=1)
            img = np.transpose(img, (2, 0, 1))
            vis_img.append(img)

        # 将所有样本的图像拼接成一张大图像
        vis_img_full.append(np.concatenate(vis_img, axis=1))

        # 将所有大图像拼接成一张最终的图像
        vis_img_full = np.concatenate(vis_img_full, axis=-1)

        # 根据阶段保存图像
        if stage == 'train':
            self.summary_writer.add_image('{}/mesh_pred'.format(stage), vis_img_full, it)
        else:
            self.summary_writer.add_image('{}/mesh_pred_{}'.format(stage, it), vis_img_full, self.epoch_count)
