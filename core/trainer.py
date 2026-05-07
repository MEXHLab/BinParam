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
        
        if self.options.rank == 0:
            self.summary_writer.add_text('command_args', print_args())

        
        if self.options.regressor == 'hmr':
            
            self.model = hmr(path_config.SMPL_MEAN_PARAMS, pretrained=True)  
            self.smpl = SMPL(model_path=path_config.SMPL_MODEL_DIR,  
                             batch_size=cfg.TRAIN.BATCH_SIZE,
                             create_transl=False).to(self.device)
        elif self.options.regressor == 'pymaf_net':
            
            self.smpl_male = SMPL(model_path=path_config.SMPL_MODEL_DIR,
                                  gender='male',
                                  create_transl=False).to(self.device)  
            self.smpl_female = SMPL(model_path=path_config.SMPL_MODEL_DIR,
                                    gender='female',
                                    create_transl=False).to(self.device)  
            self.model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=True)  

            self.smpl = self.model.regressor[0].smpl  

        
        if self.options.distributed:
            
            if self.options.gpu is not None:
                torch.cuda.set_device(self.options.gpu)  
                self.model.cuda(self.options.gpu)  
                
                self.options.batch_size = int(self.options.batch_size / self.options.ngpus_per_node)  
                self.options.workers = int((self.options.workers + self.options.ngpus_per_node - 1) / self.options.ngpus_per_node)  
                self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)  
                self.model = torch.nn.parallel.DistributedDataParallel(self.model, device_ids=[self.options.gpu], output_device=self.options.gpu, find_unused_parameters=True)  
            else:
                self.model.cuda()  
                
                self.model = torch.nn.parallel.DistributedDataParallel(self.model, find_unused_parameters=True)  
            self.models_dict = {'model': self.model.module}  
        else:
            self.model = self.model.to(self.device)  
            self.models_dict = {'model': self.model}  

        cudnn.benchmark = True  

        
        
        self.criterion_shape = nn.L1Loss().to(self.device)
        
        self.criterion_keypoints = nn.MSELoss(reduction='none').to(self.device)
        
        self.criterion_regr = nn.MSELoss().to(self.device)
        
        self.focal_length = constants.FOCAL_LENGTH

        
        if self.options.pretrained_checkpoint is not None:
            self.load_pretrained(checkpoint_file=self.options.pretrained_checkpoint)

        
        self.optimizer = torch.optim.Adam(params=self.model.parameters(),  
                                        lr=cfg.SOLVER.BASE_LR,  
                                        weight_decay=0)  

        self.optimizers_dict = {'optimizer': self.optimizer}  

        
        if self.options.single_dataset:
            self.train_ds = BaseDataset(self.options, self.options.single_dataname, is_train=True)  
        else:
            self.train_ds = MixedDataset(self.options, is_train=True)  

        
        self.valid_ds = BaseDataset(self.options, self.options.eval_dataset, is_train=False)

        
        if self.options.distributed:
            train_sampler = torch.utils.data.distributed.DistributedSampler(self.train_ds)  
            val_sampler = None  
        else:
            train_sampler = None  
            val_sampler = None  

        
        self.train_data_loader = DataLoader(
            self.train_ds,  
            batch_size=self.options.batch_size,  
            num_workers=self.options.workers,  
            pin_memory=cfg.TRAIN.PIN_MEMORY,  
            shuffle=(train_sampler is None),  
            sampler=train_sampler,  
            prefetch_factor=4,  
            persistent_workers=True,  
            drop_last=True,  
            timeout=60  
        )

        
        self.valid_loader = DataLoader(
            dataset=self.valid_ds,  
            batch_size=cfg.TEST.BATCH_SIZE,  
            shuffle=False,  
            num_workers=cfg.TRAIN.NUM_WORKERS,  
            pin_memory=cfg.TRAIN.PIN_MEMORY,  
            sampler=val_sampler,  
            prefetch_factor=4  
        )

        
        self.evaluation_accumulators = dict.fromkeys(['pred_j3d', 'target_j3d', 'target_theta', 'pred_verts', 'target_verts'])

        
        try:
            self.renderer = PyRenderer()  
        except:
            print('No renderer for visualization.')  
            self.renderer = None  

        
        if cfg.MODEL.PyMAF.AUX_SUPV_ON:
            self.iuv_maker = IUV_Renderer(output_size=cfg.MODEL.PyMAF.DP_HEATMAP_SIZE)  

        
        self.distillation_loss = create_distillation_loss(cfg)
        if self.distillation_loss is not None:
            print('蒸馏损失已启用')
            
            if hasattr(cfg.LOSS.DISTILLATION, 'TEACHER_MODEL_PATH') and cfg.LOSS.DISTILLATION.TEACHER_MODEL_PATH:
                self.teacher_model = self._load_teacher_model(
                    cfg.LOSS.DISTILLATION.TEACHER_MODEL_PATH,
                    cfg.LOSS.DISTILLATION.TEACHER_MODEL_TYPE,
                    cfg.LOSS.DISTILLATION.FLEXIBLE_LOADING
                )
                if self.teacher_model is not None:
                    self.teacher_model.eval()  
                    print('教师模型加载成功，蒸馏功能已启用')
                else:
                    print('警告：教师模型加载失败，蒸馏功能将不可用')
            else:
                print('警告：未指定教师模型路径，蒸馏功能将不可用')
                self.teacher_model = None
        else:
            self.teacher_model = None

        
        self.decay_steps_ind = 1
        self.decay_epochs_ind = 1
        
        
        self._validate_spin_dataset_config()

    def _validate_spin_dataset_config(self):
        """验证SPIN风格数据处理配置是否正确"""
        if not self.options.single_dataset and hasattr(self.train_ds, 'dataset_list'):
            expected_datasets = ['h36m', 'lsp-orig', 'mpii', 'lspet', 'coco', 'mpi-inf-3dhp']
            actual_datasets = self.train_ds.dataset_list
            
            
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
            
            
            checkpoint = torch.load(teacher_model_path, map_location=self.device)
            print(f'检查点类型: {type(checkpoint)}')
            print(f'检查点键: {list(checkpoint.keys()) if isinstance(checkpoint, dict) else "非字典类型"}')
            
            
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
                    
                    print(f'可用的键: {list(checkpoint.keys())}')
                    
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
            
            
            if teacher_model_type == 'auto':
                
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
            
            
            if flexible_loading:
                
                model_dict = teacher_model.state_dict()
                print(f'学生模型参数数量: {len(model_dict)}')
                print(f'教师模型检查点参数数量: {len(state_dict)}')
                
                
                print(f'学生模型示例键: {list(model_dict.keys())[:5]}')
                print(f'教师模型示例键: {list(state_dict.keys())[:5]}')
                
                pretrained_dict = {k: v for k, v in state_dict.items() 
                                 if k in model_dict and v.shape == model_dict[k].shape}
                
                if pretrained_dict:
                    model_dict.update(pretrained_dict)
                    teacher_model.load_state_dict(model_dict)
                    print(f'灵活加载成功，加载了 {len(pretrained_dict)}/{len(state_dict)} 个参数')
                    
                    
                    unloaded_keys = [k for k in state_dict.keys() if k not in pretrained_dict]
                    if unloaded_keys:
                        print(f'未加载的参数数量: {len(unloaded_keys)}')
                        if len(unloaded_keys) <= 10:  
                            print(f'未加载的参数: {unloaded_keys}')
                else:
                    print('警告：没有找到匹配的参数，将使用随机初始化的权重')
            else:
                
                try:
                    teacher_model.load_state_dict(state_dict)
                    print('教师模型权重完全加载成功')
                except RuntimeError as e:
                    print(f'严格加载失败: {e}')
                    print('建议启用灵活加载 (FLEXIBLE_LOADING=True)')
                    return None
            
            teacher_model = teacher_model.to(self.device)
            
            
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
        conf = gt_keypoints_2d[:, :, -1].unsqueeze(-1).clone()  
        conf[:, :25] *= openpose_weight  
        conf[:, 25:] *= gt_weight  
        loss = (conf * self.criterion_keypoints(pred_keypoints_2d, gt_keypoints_2d[:, :, :-1])).mean()  
        return loss

    def keypoint_3d_loss(self, pred_keypoints_3d, gt_keypoints_3d, has_pose_3d):
        """ 计算三维关键点损失，仅对那些提供三维关键点标注的样本进行计算。
        损失根据置信度加权。
        """
        pred_keypoints_3d = pred_keypoints_3d[:, 25:, :]  
        conf = gt_keypoints_3d[:, :, -1].unsqueeze(-1).clone()  
        gt_keypoints_3d = gt_keypoints_3d[:, :, :-1].clone()  
        gt_keypoints_3d = gt_keypoints_3d[has_pose_3d]  
        conf = conf[has_pose_3d]  
        pred_keypoints_3d = pred_keypoints_3d[has_pose_3d]  
        if len(gt_keypoints_3d) > 0:
            gt_pelvis = (gt_keypoints_3d[:, 2,:] + gt_keypoints_3d[:, 3,:]) / 2  
            gt_keypoints_3d = gt_keypoints_3d - gt_pelvis[:, None, :]  
            pred_pelvis = (pred_keypoints_3d[:, 2,:] + pred_keypoints_3d[:, 3,:]) / 2  
            pred_keypoints_3d = pred_keypoints_3d - pred_pelvis[:, None, :]  
            return (conf * self.criterion_keypoints(pred_keypoints_3d, gt_keypoints_3d)).mean()  
        else:
            return torch.FloatTensor(1).fill_(0.).to(self.device)  

    def shape_loss(self, pred_vertices, gt_vertices, has_smpl):
        """ 计算形状的顶点损失，仅对那些提供SMPL标注的样本进行计算。"""
        pred_vertices_with_shape = pred_vertices[has_smpl]  
        gt_vertices_with_shape = gt_vertices[has_smpl]  
        if len(gt_vertices_with_shape) > 0:  
            return self.criterion_shape(pred_vertices_with_shape, gt_vertices_with_shape)  
        else:
            return torch.FloatTensor(1).fill_(0.).to(self.device)  

    def smpl_losses(self, pred_rotmat, pred_betas, gt_pose, gt_betas, has_smpl):
        
        pred_rotmat_valid = pred_rotmat[has_smpl]
        
        gt_rotmat_valid = batch_rodrigues(gt_pose.view(-1,3)).view(-1, 24, 3, 3)[has_smpl]
        
        pred_betas_valid = pred_betas[has_smpl]
        
        gt_betas_valid = gt_betas[has_smpl]
        
        if len(pred_rotmat_valid) > 0:
            loss_regr_pose = self.criterion_regr(pred_rotmat_valid, gt_rotmat_valid)  
            loss_regr_betas = self.criterion_regr(pred_betas_valid, gt_betas_valid)  
        else:
            loss_regr_pose = torch.FloatTensor(1).fill_(0.).to(self.device)  
            loss_regr_betas = torch.FloatTensor(1).fill_(0.).to(self.device)  
        return loss_regr_pose, loss_regr_betas  

    def body_uv_losses(self, u_pred, v_pred, index_pred, ann_pred, uvia_list, has_iuv=None):
        
        batch_size = index_pred.size(0)
        
        device = index_pred.device

        
        Umap, Vmap, Imap, Annmap = uvia_list

        
        if has_iuv is not None:
            
            if torch.sum(has_iuv.float()) > 0:
                
                u_pred = u_pred[has_iuv] if u_pred is not None else u_pred
                v_pred = v_pred[has_iuv] if v_pred is not None else v_pred
                index_pred = index_pred[has_iuv] if index_pred is not None else index_pred
                ann_pred = ann_pred[has_iuv] if ann_pred is not None else ann_pred
                
                Umap, Vmap, Imap = Umap[has_iuv], Vmap[has_iuv], Imap[has_iuv]
                Annmap = Annmap[has_iuv] if Annmap is not None else Annmap
            else:
                
                return (torch.zeros(1).to(device), torch.zeros(1).to(device), torch.zeros(1).to(device), torch.zeros(1).to(device))

        
        Itarget = torch.argmax(Imap, dim=1)
        
        Itarget = Itarget.view(-1).to(torch.int64)

        
        index_pred = index_pred.permute([0, 2, 3, 1]).contiguous()
        
        index_pred = index_pred.view(-1, Imap.size(1))

        
        loss_IndexUV = F.cross_entropy(index_pred, Itarget)

        
        if cfg.LOSS.POINT_REGRESSION_WEIGHTS > 0:
            
            loss_U = F.smooth_l1_loss(u_pred[Imap > 0], Umap[Imap > 0], reduction='sum') / batch_size
            
            loss_V = F.smooth_l1_loss(v_pred[Imap > 0], Vmap[Imap > 0], reduction='sum') / batch_size

            
            loss_U *= cfg.LOSS.POINT_REGRESSION_WEIGHTS
            loss_V *= cfg.LOSS.POINT_REGRESSION_WEIGHTS
        else:
            
            loss_U, loss_V = torch.zeros(1).to(device), torch.zeros(1).to(device)

        
        if ann_pred is None:
            loss_segAnn = None
        else:
            
            Anntarget = torch.argmax(Annmap, dim=1)
            
            Anntarget = Anntarget.view(-1).to(torch.int64)
            
            ann_pred = ann_pred.permute([0, 2, 3, 1]).contiguous()
            
            ann_pred = ann_pred.view(-1, Annmap.size(1))
            
            loss_segAnn = F.cross_entropy(ann_pred, Anntarget)

        
        return loss_U, loss_V, loss_IndexUV, loss_segAnn

    def train(self, epoch):
        """训练过程."""
        
        if self.options.distributed:
            self.train_data_loader.sampler.set_epoch(epoch)

        
        self.model.train()

        
        if self.decay_epochs_ind < len(cfg.SOLVER.EPOCHS) and epoch == cfg.SOLVER.EPOCHS[self.decay_epochs_ind]:
            
            lr = self.optimizer.param_groups[0]['lr']
            
            lr_new = lr * cfg.SOLVER.GAMMA
            
            print('Decay the learning on epoch {} from {} to {}'.format(epoch, lr, lr_new))
            
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr_new
            
            lr = self.optimizer.param_groups[0]['lr']
            assert lr == lr_new
            
            self.decay_epochs_ind += 1
        
        
        if self.options.rank == 0:
            pbar = tqdm(desc=self.options.log_name + ' Epoch ' + str(epoch),
                                            total=len(self.train_ds) // cfg.TRAIN.BATCH_SIZE,
                                            initial=self.checkpoint_batch_idx)

        
        for step, batch in enumerate(self.train_data_loader, self.checkpoint_batch_idx):
            try:
                if self.options.rank == 0:
                    
                    pbar.update(1)

                
                self.step_count += 1
                
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k,v in batch.items()}
                
                out = self.train_step(batch)
            except Exception as e:
                logger.error(f'Error in training step {step}: {str(e)}')
                
                continue

            
            if self.step_count % 5000 == 0 and self.options.rank == 0:
                if self.options.single_dataset and self.options.single_dataname == 'surreal':
                    
                    self.validate()
                    
                    performance = self.evaluate()
                    
                    is_best = performance < self.best_performance
                    if is_best:
                        
                        logger.info('Best performance achived, saved it!')
                        self.best_performance = performance
                    
                    self.saver.save_checkpoint(self.models_dict, self.optimizers_dict, epoch+1, 0, cfg.TRAIN.BATCH_SIZE,
                                                self.step_count, is_best, save_by_step=True)

            
            if self.step_count % cfg.TRAIN_VIS_ITER_FERQ == 0 and self.options.rank == 0:
                
                self.model.eval()
                
                self.visualize(self.step_count, batch, 'train', **out)
                
                self.model.train()

        
        if self.options.rank == 0:
            pbar.close()

        
        self.checkpoint = None
        
        return
    def train_step(self, input_batch):
        
        self.model.train()

        
        images = input_batch['img']  
        gt_keypoints_2d = input_batch['keypoints']  
        gt_pose = input_batch['pose']  
        gt_betas = input_batch['betas']  
        gt_joints = input_batch['pose_3d']  
        has_smpl = input_batch['has_smpl'].to(torch.bool)  
        has_pose_3d = input_batch['has_pose_3d'].to(torch.bool)  
        is_flipped = input_batch['is_flipped']  
        rot_angle = input_batch['rot_angle']  
        dataset_name = input_batch['dataset_name']  
        indices = input_batch['sample_index']  
        batch_size = images.shape[0]  

        
        
        gt_out = self.smpl(betas=gt_betas, body_pose=gt_pose[:,3:], global_orient=gt_pose[:,:3])
        gt_model_joints = gt_out.joints
        gt_vertices = gt_out.vertices
        opt_pose, opt_betas = gt_pose, gt_betas

        
        opt_output = self.smpl(betas=opt_betas, body_pose=opt_pose[:,3:], global_orient=opt_pose[:,:3])
        opt_vertices = opt_output.vertices
        opt_joints = opt_output.joints

        
        input_batch['verts'] = opt_vertices

        
        gt_keypoints_2d_orig = gt_keypoints_2d.clone()
        gt_keypoints_2d_orig[:, :, :-1] = 0.5 * self.options.img_res * (gt_keypoints_2d_orig[:, :, :-1] + 1)

        
        
        gt_cam_t = estimate_translation(gt_model_joints, gt_keypoints_2d_orig, focal_length=self.focal_length, img_size=self.options.img_res)
        opt_cam_t = estimate_translation(opt_joints, gt_keypoints_2d_orig, focal_length=self.focal_length, img_size=self.options.img_res)

        
        valid_fit = has_smpl

        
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

        
        if self.options.regressor == 'hmr':
            pred_rotmat, pred_betas, pred_camera = self.model(images)
            # torch.Size([32, 24, 3, 3]) torch.Size([32, 10]) torch.Size([32, 3])
        elif self.options.regressor == 'pymaf_net':
            preds_dict, _ = self.model(images)

        output = preds_dict
        loss_dict = {}

        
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

        
        len_loop = len(preds_dict['smpl_out']) if self.options.regressor == 'pymaf_net' else 1

        
        for l_i in range(len_loop):
            if self.options.regressor == 'pymaf_net':
                if l_i == 0:
                    
                    continue
                pred_rotmat = preds_dict['smpl_out'][l_i]['rotmat']
                pred_betas = preds_dict['smpl_out'][l_i]['theta'][:, 3:13]
                pred_camera = preds_dict['smpl_out'][l_i]['theta'][:, :3]

            
            pred_output = self.smpl(betas=pred_betas, body_pose=pred_rotmat[:,1:],
                                    global_orient=pred_rotmat[:,0].unsqueeze(1), pose2rot=False)
            pred_vertices = pred_output.vertices
            pred_joints = pred_output.joints

            
            
            pred_cam_t = torch.stack([pred_camera[:,1],
                                    pred_camera[:,2],
                                    2*self.focal_length/(self.options.img_res * pred_camera[:,0]+1e-9)], dim=-1)

            camera_center = torch.zeros(batch_size, 2, device=self.device)
            
            pred_keypoints_2d = perspective_projection(pred_joints,
                                                    rotation=torch.eye(3, device=self.device).unsqueeze(0).expand(batch_size, -1, -1),
                                                    translation=pred_cam_t,
                                                    focal_length=self.focal_length,
                                                    camera_center=camera_center)
            
            pred_keypoints_2d = pred_keypoints_2d / (self.options.img_res / 2.)

            
            loss_regr_pose, loss_regr_betas = self.smpl_losses(pred_rotmat, pred_betas, opt_pose, opt_betas, valid_fit)
            loss_regr_pose *= cfg.LOSS.POSE_W
            loss_regr_betas *= cfg.LOSS.SHAPE_W
            loss_dict['loss_regr_pose_{}'.format(l_i)] = loss_regr_pose
            loss_dict['loss_regr_betas_{}'.format(l_i)] = loss_regr_betas

            
            if cfg.LOSS.KP_2D_W > 0:
                loss_keypoints = self.keypoint_loss(pred_keypoints_2d, gt_keypoints_2d,
                                                    self.options.openpose_train_weight,
                                                    self.options.gt_train_weight) * cfg.LOSS.KP_2D_W
                loss_dict['loss_keypoints_{}'.format(l_i)] = loss_keypoints

            
            loss_keypoints_3d = self.keypoint_3d_loss(pred_joints, gt_joints, has_pose_3d) * cfg.LOSS.KP_3D_W
            loss_dict['loss_keypoints_3d_{}'.format(l_i)] = loss_keypoints_3d

            
            if cfg.LOSS.VERT_W > 0:
                loss_shape = self.shape_loss(pred_vertices, opt_vertices, valid_fit) * cfg.LOSS.VERT_W
                loss_dict['loss_shape_{}'.format(l_i)] = loss_shape

            
            loss_cam = ((torch.exp(-pred_camera[:,0]*10)) ** 2 ).mean()
            loss_dict['loss_cam_{}'.format(l_i)] = loss_cam

        
        for key in loss_dict:
            if len(loss_dict[key].shape) > 0:
                loss_dict[key] = loss_dict[key][0]

        
        if self.options.regressor == 'pymaf_net':
            
            for i, reg in enumerate(self.model.regressor):
                
                if hasattr(reg, 'last_entropy_loss'):
                    lambda_entropy = LAMBDA_ENTROPY  
                    loss_dict[f'entropy_loss_{i}'] = lambda_entropy * reg.last_entropy_loss
                
                
                elif hasattr(reg, 'last_entropy_pose'):
                    lambda_entropy = LAMBDA_ENTROPY  
                    entropy_loss = -(
                        reg.last_entropy_pose +
                        reg.last_entropy_shape +
                        reg.last_entropy_cam
                    )
                    loss_dict[f'entropy_loss_{i}'] = lambda_entropy * entropy_loss
                
                
                if hasattr(reg, 'olproj_loss'):
                    loss_dict[f'olproj_loss_{i}'] = reg.olproj_loss
                                    
                if hasattr(reg, 'ent_loss'):
                    loss_dict[f'ent_loss_{i}'] = reg.ent_loss
        # ========== END =============

        
        if self.distillation_loss is not None and self.teacher_model is not None:
            with torch.no_grad():
                teacher_outputs, _ = self.teacher_model(images)
            
            distillation_losses = self.distillation_loss(output, teacher_outputs)
            
            
            for loss_name, loss_value in distillation_losses.items():
                loss_dict[f'distill_{loss_name}'] = loss_value * cfg.LOSS.DISTILLATION.ALPHA
            
            
            total_loss = torch.stack(list(loss_dict.values())).sum()
        else:
            
            total_loss = torch.stack(list(loss_dict.values())).sum()

        
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        
        output.update({'pred_vertices': pred_vertices.detach(),
                        'opt_vertices': opt_vertices,
                        'pred_cam_t': pred_cam_t.detach(),
                        'opt_cam_t': opt_cam_t})
        loss_dict['loss'] = total_loss.detach().item()

        
        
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
                
                for loss_name, val in loss_dict.items():
                    if 'entropy_loss' in loss_name:
                        self.summary_writer.add_scalar('reg_loss/{}'.format(loss_name), val, self.step_count)
                    elif 'olproj_loss' in loss_name:
                        self.summary_writer.add_scalar('reg_loss/{}'.format(loss_name), val, self.step_count)

        return {'preds': output, 'losses': loss_dict}

    def fit(self):
        
        for epoch in tqdm(range(self.epoch_count, self.options.num_epochs), total=self.options.num_epochs, initial=self.epoch_count):
            self.epoch_count = epoch
            self.train(epoch)  

            self.validate()  

            if self.options.rank == 0:
                performance = self.evaluate()  
                
                for param_group in self.optimizer.param_groups:
                    print(f'Learning rate {param_group["lr"]}')  
                    self.summary_writer.add_scalar('lr/model_lr', param_group['lr'], global_step=self.epoch_count)  

                is_best = performance < self.best_performance  
                if is_best:
                    logger.info('Best performance achived, saved it!')  
                    self.best_performance = performance  
                self.saver.save_checkpoint(self.models_dict, self.optimizers_dict, epoch+1, 0, cfg.TRAIN.BATCH_SIZE, self.step_count, is_best)  

        return

    @torch.no_grad()
    def validate(self):
        self.model.eval()  
        start = time.time()
        logger.info('Start Validation.')  

        
        for k, v in self.evaluation_accumulators.items():
            self.evaluation_accumulators[k] = []

        
        J_regressor = torch.from_numpy(np.load(path_config.JOINT_REGRESSOR_H36M)).float()

        
        joint_mapper_h36m = constants.H36M_TO_J17 if self.options.eval_dataset == 'mpi-inf-3dhp' else constants.H36M_TO_J14
        joint_mapper_gt = constants.J24_TO_J17 if self.options.eval_dataset == 'mpi-inf-3dhp' else constants.J24_TO_J14

        
        if self.options.rank == 0:
            pbar = tqdm(desc='Eval', total=len(self.valid_ds) // cfg.TEST.BATCH_SIZE)

        
        for i, target in enumerate(self.valid_loader):
            if self.options.rank == 0:
                pbar.update(1)  

            inp = target['img'].to(self.device, non_blocking=True)  
            J_regressor_batch = J_regressor[None, :].expand(inp.shape[0], -1, -1).contiguous().to(self.device, non_blocking=True)  

            
            gt_betas = target['betas'].to(self.device)  
            gt_pose = target['pose'].to(self.device)  

            if 'h36m' in self.options.eval_dataset:  
                gt_out = self.mesh_model(betas=gt_betas, body_pose=gt_pose[:, 3:], global_orient=gt_pose[:, :3])  
                gt_model_joints = gt_out.joints  
                gt_vertices = gt_out.vertices  
                target['verts'] = gt_vertices  

            elif '3dpw' in self.options.eval_dataset:  
                
                gender = target['gender'].to(self.device)  
                gt_vertices = self.smpl_male(global_orient=gt_pose[:, :3], body_pose=gt_pose[:, 3:], betas=gt_betas).vertices  
                gt_vertices_female = self.smpl_female(global_orient=gt_pose[:, :3], body_pose=gt_pose[:, 3:], betas=gt_betas).vertices  
                gt_vertices[gender == 1, :, :] = gt_vertices_female[gender == 1, :, :]  
                gt_keypoints_3d = torch.matmul(J_regressor_batch, gt_vertices)  
                gt_pelvis = gt_keypoints_3d[:, [0], :].clone()  
                
                gt_keypoints_3d = gt_keypoints_3d[:, joint_mapper_h36m, :] 
                target_j3d = gt_keypoints_3d - gt_pelvis    
                target['target_j3d'] = target_j3d  
                target['verts'] = gt_vertices  

            
            inp = target['img'].to(self.device, non_blocking=True)
            J_regressor_batch = J_regressor[None, :].expand(inp.shape[0], -1, -1).contiguous().to(self.device, non_blocking=True)

            pred_dict, _ = self.model(inp, J_regressor=J_regressor_batch)  

            if self.options.rank == 0:
                if cfg.TRAIN.VAL_LOOP:
                    preds_list = pred_dict['smpl_out']  
                else:
                    preds_list = pred_dict['smpl_out'][-1:]  

                
                for preds in preds_list:
                    
                    n_kp = preds['kp_3d'].shape[-2]  
                    pred_j3d = preds['kp_3d'].view(-1, n_kp, 3).cpu().numpy()  

                    
                    if 'h36m' in self.options.eval_dataset:
                        target_j3d = target['pose_3d'].cpu()  
                        target_j3d = target_j3d[:, joint_mapper_gt, :-1]  
                    elif '3dpw' in self.options.eval_dataset:
                        target_j3d = target['target_j3d'].cpu()  

                    pred_verts = preds['verts'].cpu().numpy()  
                    target_verts = target['verts'].to('cpu').numpy()  

                    batch_len = target['betas'].shape[0]  

                    
                    self.evaluation_accumulators['pred_verts'].append(pred_verts)
                    self.evaluation_accumulators['target_verts'].append(target_verts)
                    self.evaluation_accumulators['pred_j3d'].append(pred_j3d)
                    self.evaluation_accumulators['target_j3d'].append(target_j3d)

                
                if (i + 1) % cfg.VAL_VIS_BATCH_FREQ == 0 and self.options.rank == 0:
                    self.visualize(i, target, 'valid', pred_dict)  

            del pred_dict, _  

            batch_time = time.time() - start  

        if self.options.rank == 0:
            pbar.close()  

    def evaluate(self):
        if cfg.TRAIN.VAL_LOOP:
            step = cfg.MODEL.PyMAF.N_ITER + 1  
        else:
            step = 1  
        
        num_poses = len(self.evaluation_accumulators['pred_j3d']) * cfg.TRAIN.BATCH_SIZE // step  
        print(f'正在评估 {num_poses} 个姿势 ...')  

        
        for loop_id in range(step):
            
            pred_j3ds = self.evaluation_accumulators['pred_j3d'][loop_id::step]  
            pred_j3ds = np.vstack(pred_j3ds)  
            pred_j3ds = torch.from_numpy(pred_j3ds).float()  

            target_j3ds = self.evaluation_accumulators['target_j3d'][loop_id::step]  
            target_j3ds = np.vstack(target_j3ds)  
            target_j3ds = torch.from_numpy(target_j3ds).float()  

            
            errors = torch.sqrt(((pred_j3ds - target_j3ds) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()  
            S1_hat = compute_similarity_transform_batch(pred_j3ds.numpy(), target_j3ds.numpy())  
            S1_hat = torch.from_numpy(S1_hat).float()
            errors_pa = torch.sqrt(((S1_hat - target_j3ds) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()  

            
            pred_verts = self.evaluation_accumulators['pred_verts'][loop_id::step]  
            pred_verts = np.vstack(pred_verts)  
            pred_verts = torch.from_numpy(pred_verts).float()  

            target_verts = self.evaluation_accumulators['target_verts'][loop_id::step]  
            target_verts = np.vstack(target_verts)  
            target_verts = torch.from_numpy(target_verts).float()  
            errors_pve = torch.sqrt(((pred_verts - target_verts) ** 2).sum(dim=-1)).mean(dim=-1).cpu().numpy()  
#todo--------------------------------------------------------------------------------
            m2mm = 1000  
            pve = np.mean(errors_pve) * m2mm  
            mpjpe = np.mean(errors) * m2mm  
            pa_mpjpe = np.mean(errors_pa) * m2mm  

            eval_dict = {
                'mpjpe': mpjpe,
                'pa-mpjpe': pa_mpjpe,
                'pve': pve,
            }  
            
            
            
            
            #==============================================================
            log_str = f'Epoch {self.epoch_count}, {self.valid_ds.dataset} 样本数量: {len(errors)}, 第 {loop_id} 步  '
            #todo-------------------------------------------------------------
            log_str += ' '.join([f'{k.upper()}: {v:.4f},' for k, v in eval_dict.items()])
            logger.info(log_str)

            
            for k, v in eval_dict.items():
                self.summary_writer.add_scalar(f'eval_error/{k}_{loop_id}', v, global_step=self.epoch_count)

        
        for k, v in self.evaluation_accumulators.items():
            self.evaluation_accumulators[k].clear()

        return pa_mpjpe  

    @torch.no_grad()
    
    def visualize(self, it, target, stage, preds, losses=None):
        theta = preds['smpl_out'][-1]['theta']  
        
        pred_verts = preds['smpl_out'][-1]['verts'].cpu().numpy() if 'verts' in preds['smpl_out'][-1] else None
        cam_pred = theta[:, :3].detach()  

        
        dp_out = preds['dp_out'][-1] if cfg.MODEL.PyMAF.AUX_SUPV_ON else None

        images = target['img']  
        
        images = images * torch.tensor([0.229, 0.224, 0.225], device=images.device).reshape(1, 3, 1, 1) +\
                 torch.tensor([0.485, 0.456, 0.406], device=images.device).reshape(1, 3, 1, 1)
        imgs_np = images.cpu().numpy()  

        vis_img_full = []  
        vis_n = min(len(theta), 16)  
        vis_img = []

        
        for b in range(vis_n):
            cam_t = cam_pred[b].cpu().numpy()  
            smpl_verts = target['verts'][b].cpu().numpy()  
            smpl_verts_pred = pred_verts[b] if pred_verts is not None else None  

            render_imgs = []  

            img_vis = np.transpose(imgs_np[b], (1, 2, 0)) * 255  
            img_vis = img_vis.astype(np.uint8)  

            render_imgs.append(img_vis)  

            
            render_imgs.append(self.renderer(
                smpl_verts,
                self.smpl.faces,
                img=img_vis,
                cam=cam_t,
            ))

            
            if cfg.MODEL.PyMAF.AUX_SUPV_ON:
                if stage == 'train':
                    iuv_image_gt = target['iuv_image_gt'][b].detach().cpu().numpy()  
                    iuv_image_gt = np.transpose(iuv_image_gt, (1, 2, 0)) * 255  
                    iuv_image_gt_resized = resize(iuv_image_gt, (img_vis.shape[0], img_vis.shape[1]), preserve_range=True, anti_aliasing=True)  
                    render_imgs.append(iuv_image_gt_resized.astype(np.uint8))  

                
                pred_iuv_list = [dp_out['predict_u'][b:b + 1], dp_out['predict_v'][b:b + 1],
                                 dp_out['predict_uv_index'][b:b + 1], dp_out['predict_ann_index'][b:b + 1]]
                iuv_image_pred = iuv_map2img(*pred_iuv_list)[0].detach().cpu().numpy()  
                iuv_image_pred = np.transpose(iuv_image_pred, (1, 2, 0)) * 255  
                iuv_image_pred_resized = resize(iuv_image_pred, (img_vis.shape[0], img_vis.shape[1]), preserve_range=True,
                                                anti_aliasing=True)  
                render_imgs.append(iuv_image_pred_resized.astype(np.uint8))  

            
            if smpl_verts_pred is not None:
                render_imgs.append(self.renderer(
                    smpl_verts_pred,
                    self.smpl.faces,
                    img=img_vis,
                    cam=cam_t,
                ))

            
            img = np.concatenate(render_imgs, axis=1)
            img = np.transpose(img, (2, 0, 1))
            vis_img.append(img)

        
        vis_img_full.append(np.concatenate(vis_img, axis=1))

        
        vis_img_full = np.concatenate(vis_img_full, axis=-1)

        
        if stage == 'train':
            self.summary_writer.add_image('{}/mesh_pred'.format(stage), vis_img_full, it)
        else:
            self.summary_writer.add_image('{}/mesh_pred_{}'.format(stage, it), vis_img_full, self.epoch_count)
