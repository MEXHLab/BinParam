import torch
from models import hmr, pymaf_net, SMPL
from core import path_config, constants
from core.cfgs import parse_args
import argparse
# 指定全精度模型的保存路径

# 定义命令行参数
parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', default='/data/cyj/code/PyMAF/logs/pymaf_res50_mix/pymaf_res50_mix_as_lp3_mlp256-128-64-5_Sep05-10-18-30-fUe/checkpoints/model_best.pt', help='网络检查点的路径')
parser.add_argument('--dataset', choices=['h36m-p1', 'h36m-p2', 'h36m-p2-mosh', 'lsp', '3dpw', 'mpi-inf-3dhp', '3doh50k'],
                    default='3dpw', help='选择评估数据集')
parser.add_argument('--batch_size', default=32, type=int, help='测试的批处理大小')
parser.add_argument('--log_freq', default=20,type=int, help='打印中间结果的频率')
parser.add_argument('--regressor', type=str, choices=['hmr', 'pymaf_net'], default='pymaf_net', help='SMPL回归器的名称')
parser.add_argument('--cfg_file', type=str, default='/data/cyj/code/PyMAF/logs/pymaf_res50_mix/pymaf_res50_mix_as_lp3_mlp256-128-64-5_Sep05-10-18-30-fUe/cfg_resume.yaml', help='PyMAF的配置文件路径')
parser.add_argument('--misc', default=None, type=str, nargs="*", help='其他参数')

parser.add_argument('--shuffle', default=False, action='store_true', help='是否打乱数据')
parser.add_argument('--num_workers', default=8, type=int, help='用于数据加载的进程数')
parser.add_argument('--result_file', default=None, help='如果设置，将检测结果保存为.npz文件')
parser.add_argument('--eval_pve', default=False, action='store_true', help='评估PVE')
parser.add_argument('--vis_demo', default=False, action='store_true', help='结果可视化')
parser.add_argument('--ratio', default=1, type=int, help='可视化时的图像大小比例')





args = parser.parse_args()
parse_args(args)

# 加载全精度模型
model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=False)  # 初始化PyMAF模型
checkpoint = torch.load(args.checkpoint)  # 加载检查点文件
model.load_state_dict(checkpoint['model'], strict=False)  # 加载模型状态字典

# 提取编码器的权重

encoder_weights = model.feature_extractor.state_dict()

# 指定编码器权重的保存路径
encoder_weights_path = '/data/cyj/code/PyMAF/logs/bi_encoder_weights_RBONN.pth'

# 保存编码器的权重
torch.save(encoder_weights, encoder_weights_path)

print(f"编码器权重已保存到 {encoder_weights_path}")