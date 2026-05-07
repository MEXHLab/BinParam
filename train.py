import os
os.environ['EGL_DEVICE_ID'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
os.environ['PYOPENGL_PLATFORM'] = 'egl'
import torch
import random
import numpy as np

from core.train_options import TrainOptions  # 导入训练选项类
from core.cfgs import cfg, parse_args_extend  # 导入配置文件和参数扩展函数
from utils.train_utils import prepare_env  # 导入环境准备函数
from core.trainer import Trainer  # 导入训练器类

import torch.distributed as dist  # 导入分布式训练相关的库

import logging
logger = logging.getLogger(__name__)  # 获取日志记录器


def main(gpu, ngpus_per_node, options):
    # 扩展命令行参数
    parse_args_extend(options)

    # 设置批量大小和工作线程数
    options.batch_size = cfg.TRAIN.BATCH_SIZE
    options.workers = cfg.TRAIN.NUM_WORKERS

    # 设置当前GPU和每节点的GPU数量
    options.gpu = gpu
    options.ngpus_per_node = ngpus_per_node

    # 初始化分布式训练环境
    if options.distributed:
        dist.init_process_group(backend=options.dist_backend, init_method=options.dist_url,
                                world_size=options.world_size, rank=options.local_rank)

    # 检查并设置多进程分布式训练的rank和world_size
    if options.multiprocessing_distributed:
        # 获取全局rank和world_size
        options.rank, world_size = dist.get_rank(), dist.get_world_size()
        # 确保配置的rank和实际获取的rank一致
        assert options.rank == options.local_rank
        # 确保配置的world_size和实际获取的世界大小一致
        assert world_size == options.world_size

    # 创建训练器实例并开始训练
    trainer = Trainer(options)
    trainer.fit()


if __name__ == '__main__':
    # 解析命令行参数
    options = TrainOptions().parse_args()
    # 扩展命令行参数
    parse_args_extend(options)
    # 如果是第一个进程，准备环境
    if options.local_rank == 0:
        prepare_env(options)
    else:
        # 否则不设置检查点目录
        options.checkpoint_dir = ''

    # 如果配置了种子值，设置所有随机库的种子以保证结果可重复
    if cfg.SEED_VALUE >= 0:
        logger.info(f'实验的种子值 {cfg.SEED_VALUE}')
        os.environ['PYTHONHASHSEED'] = str(cfg.SEED_VALUE)
        random.seed(cfg.SEED_VALUE)
        torch.manual_seed(cfg.SEED_VALUE)
        np.random.seed(cfg.SEED_VALUE)

    # 获取每个节点的GPU数量
    ngpus_per_node = torch.cuda.device_count()
    # 判断是否使用分布式训练
    options.distributed = (ngpus_per_node > 1) or options.multiprocessing_distributed
    if options.multiprocessing_distributed:
        # 调整world_size以反映所有进程
        options.world_size = ngpus_per_node * options.world_size
        # 使用mp.spawn启动分布式进程，这里直接调用main函数作为示例
        # mp.spawn(main, nprocs=ngpus_per_node, args=(ngpus_per_node, options))
        main(options.local_rank, ngpus_per_node, options)
    else:
        # 如果不是分布式训练，直接调用main函数
        # main_worker(args.gpu, ngpus_per_node, args)
        main(None, ngpus_per_node, options)
