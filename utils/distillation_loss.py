# -*- coding: utf-8 -*-
"""
知识蒸馏损失函数
专注于PyMAF编码器输出的分布蒸馏
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DistillationLoss(nn.Module):
    """知识蒸馏损失函数"""
    
    def __init__(self, temperature=4.0, alpha=0.5, distillation_type='kl'):
        super().__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.distillation_type = distillation_type
    
    def forward(self, student_out, teacher_out):
        """计算蒸馏损失"""
        if self.distillation_type == 'kl':
            return self._kl_divergence_loss(student_out, teacher_out)
        elif self.distillation_type == 'mse':
            return F.mse_loss(student_out, teacher_out)
        else:
            return self._kl_divergence_loss(student_out, teacher_out)
    
    def _kl_divergence_loss(self, student_out, teacher_out):
        """KL散度损失"""
        student_logits = student_out / self.temperature
        teacher_logits = teacher_out / self.temperature
        
        student_probs = F.log_softmax(student_logits, dim=-1)
        teacher_probs = F.softmax(teacher_logits, dim=-1)
        
        kl_loss = F.kl_div(student_probs, teacher_probs, reduction='batchmean')
        return kl_loss * (self.temperature ** 2)
    
    def _cosine_loss(self, student_out, teacher_out):
        """余弦相似度损失"""
        # 归一化特征
        student_norm = F.normalize(student_out.view(student_out.size(0), -1), p=2, dim=1)
        teacher_norm = F.normalize(teacher_out.view(teacher_out.size(0), -1), p=2, dim=1)
        
        # 余弦相似度损失 (1 - cosine_similarity)
        cosine_sim = F.cosine_similarity(student_norm, teacher_norm, dim=1)
        return (1 - cosine_sim).mean()


class PyMAFDistillationLoss(DistillationLoss):
    """PyMAF编码器输出蒸馏损失"""
    
    def __init__(self, temperature=4.0, alpha=0.5, distillation_type='kl'):
        super().__init__(temperature, alpha, distillation_type)
    
    def forward(self, student_outputs, teacher_outputs):
        """PyMAF编码器输出蒸馏损失计算"""
        losses = {}
        
        # 编码器特征输出蒸馏 (vis_feat_list)
        if 'vis_feat_list' in student_outputs and 'vis_feat_list' in teacher_outputs:
            encoder_loss = self._compute_encoder_distillation_loss(
                student_outputs['vis_feat_list'], 
                teacher_outputs['vis_feat_list']
            )
            losses['encoder_distillation'] = encoder_loss
        
        # 中间特征层蒸馏（如果存在）
        if hasattr(student_outputs, 'intermediate_features') and hasattr(teacher_outputs, 'intermediate_features'):
            feature_loss = self._compute_feature_distillation_loss(
                student_outputs.intermediate_features, 
                teacher_outputs.intermediate_features
            )
            losses['feature_distillation'] = feature_loss
        
        return losses
    
    def _compute_encoder_distillation_loss(self, student_features, teacher_features):
        """计算编码器特征输出的蒸馏损失"""
        total_loss = 0.0
        count = 0
        
        # 处理不同长度的特征列表
        max_len = max(len(student_features), len(teacher_features))
        
        for i in range(max_len):
            # 获取学生和教师特征，如果不存在则跳过
            student_feat = student_features[i] if i < len(student_features) else None
            teacher_feat = teacher_features[i] if i < len(teacher_features) else None
            
            if student_feat is not None and teacher_feat is not None:
                # 确保特征形状匹配
                if student_feat.shape != teacher_feat.shape:
                    # 如果形状不匹配，调整到相同大小
                    if len(student_feat.shape) == 4:  # [B, C, H, W]
                        teacher_feat = torch.nn.functional.interpolate(
                            teacher_feat, 
                            size=student_feat.shape[-2:], 
                            mode='bilinear', 
                            align_corners=False
                        )
                    elif len(student_feat.shape) == 2:  # [B, C]
                        # 对于1D特征，使用线性插值
                        if teacher_feat.shape[1] != student_feat.shape[1]:
                            teacher_feat = torch.nn.functional.interpolate(
                                teacher_feat.unsqueeze(-1), 
                                size=student_feat.shape[1], 
                                mode='linear'
                            ).squeeze(-1)
                    else:
                        # 对于其他维度，尝试调整到相同大小
                        try:
                            teacher_feat = torch.nn.functional.interpolate(
                                teacher_feat, 
                                size=student_feat.shape[-2:], 
                                mode='bilinear', 
                                align_corners=False
                            )
                        except:
                            print(f'警告：无法调整特征形状 {teacher_feat.shape} -> {student_feat.shape}')
                            continue
                
                # 计算特征蒸馏损失
                try:
                    if self.distillation_type == 'kl':
                        loss = self._kl_divergence_loss(student_feat, teacher_feat)
                    elif self.distillation_type == 'mse':
                        loss = F.mse_loss(student_feat, teacher_feat)
                    else:
                        loss = self._cosine_loss(student_feat, teacher_feat)
                    
                    total_loss += loss
                    count += 1
                except Exception as e:
                    print(f'计算第{i}层特征蒸馏损失失败: {e}')
                    continue
        
        return total_loss / max(count, 1) if count > 0 else torch.tensor(0.0, device=student_features[0].device)
    
    def _compute_feature_distillation_loss(self, student_features, teacher_features):
        """计算中间特征层的蒸馏损失"""
        total_loss = 0.0
        count = 0
        
        # 遍历所有中间特征
        for layer_name in student_features.keys():
            if layer_name in teacher_features:
                student_feat = student_features[layer_name]
                teacher_feat = teacher_features[layer_name]
                
                if student_feat is not None and teacher_feat is not None:
                    # 确保特征形状匹配
                    if student_feat.shape != teacher_feat.shape:
                        teacher_feat = torch.nn.functional.interpolate(
                            teacher_feat, 
                            size=student_feat.shape[-2:], 
                            mode='bilinear', 
                            align_corners=False
                        )
                    
                    # 计算特征蒸馏损失
                    if self.distillation_type == 'kl':
                        loss = self._kl_divergence_loss(student_feat, teacher_feat)
                    elif self.distillation_type == 'mse':
                        loss = F.mse_loss(student_feat, teacher_feat)
                    else:
                        loss = self._cosine_loss(student_feat, teacher_feat)
                    
                    total_loss += loss
                    count += 1
        
        return total_loss / max(count, 1)


def create_distillation_loss(cfg):
    """根据配置创建蒸馏损失函数"""
    if not cfg.LOSS.DISTILLATION.ENABLED:
        return None
    
    return PyMAFDistillationLoss(
        temperature=cfg.LOSS.DISTILLATION.TEMPERATURE,
        alpha=cfg.LOSS.DISTILLATION.ALPHA,
        distillation_type=cfg.LOSS.DISTILLATION.TYPE
    )
