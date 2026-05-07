#/data/cyj/code/PyMAF/logs/pymaf_res50/wo_checkpoint_baseline
#
'''
maf_extractor.2.Dmap
maf_extractor.2.conv0.weight
maf_extractor.2.conv0.bias
maf_extractor.2.conv1.weight
maf_extractor.2.conv1.bias
maf_extractor.2.conv2.weight
maf_extractor.2.conv2.bias
regressor.0.init_pose
regressor.0.init_shape
regressor.0.init_cam
regressor.0.fc1.weight
regressor.0.fc1.bias
regressor.0.fc2.weight
regressor.0.fc2.bias
regressor.0.decpose.weight
regressor.0.decpose.bias
regressor.0.decshape.weight
regressor.0.decshape.bias
regressor.0.deccam.weight
regressor.0.deccam.bias
'''
#/data/cyj/code/PyMAF/logs/pymaf_res50/pymaf_res50_as_lp3_mlp256-128-64-5_Jun02-22-00-25-sjP
##MLP全量化
# 替换为你的pt文件路径
# pt_file = '/data/cyj/code/PyMAF/logs/pymaf_res50/pymaf_res50_as_lp3_mlp256-128-64-5_Jun01-22-43-40-nBX/checkpoints/model_best.pt'
import torch
import numpy as np
import os
pt_file = '/data/cyj/code/PyMAF/logs/pymaf_res50/pymaf_res50_as_lp3_mlp256-128-64-5_Jun25-23-11-15-HqG/checkpoints/model_best.pt'
model_name = 'MLP_decam_quanjindu_jieou'  # 替换为你的模型名称
model_type_list = ["maf_extractor", "regressor"]  # 替换为你的模型类型
for model_type in model_type_list:
    output_dir = f'/data/cyj/code/PyMAF/shujv/{model_name}/{model_type}'
    os.makedirs(output_dir, exist_ok=True)
    for i in range(3):
        if model_type == "maf_extractor":
            layer_name_list = [ 
                            f'maf_extractor.{i}.Dmap',
                            f'maf_extractor.{i}.conv0.weight',
                            f'maf_extractor.{i}.conv0.bias',
                            f'maf_extractor.{i}.conv1.weight',
                            f'maf_extractor.{i}.conv1.bias',
                            f'maf_extractor.{i}.conv2.weight',
                            f'maf_extractor.{i}.conv2.bias'
                ]         # 替换为你关心的层名
        elif model_type == "regressor":
            layer_name_list = [ 
                                f'regressor.{i}.init_pose',
                                f'regressor.{i}.init_shape',
                                f'regressor.{i}.init_cam',
                                f'regressor.{i}.fc1.weight',
                                f'regressor.{i}.fc1.bias',
                                f'regressor.{i}.fc2.weight',
                                f'regressor.{i}.fc2.bias',
                                f'regressor.{i}.fc3.weight',
                                f'regressor.{i}.fc3.bias',
                                f'regressor.{i}.fc1_pose.weight',
                                f'regressor.{i}.fc1_pose.bias',
                                f'regressor.{i}.fc1_shape.weight',
                                f'regressor.{i}.fc1_shape.bias',
                                f'regressor.{i}.fc1_cam.weight',
                                f'regressor.{i}.fc1_cam.bias',
                                f'regressor.{i}.decpose.weight',
                                f'regressor.{i}.decpose.bias',
                                f'regressor.{i}.decshape.weight',
                                f'regressor.{i}.decshape.bias',
                                f'regressor.{i}.deccam.weight',
                                f'regressor.{i}.deccam.bias'
                    ]         # 替换为你关心的层名

        checkpoint = torch.load(pt_file, map_location='cpu')

        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint
        else:
            print("未知的pt文件格式")
            exit(1)
        # 如果state_dict里有'model'键，说明参数都在model下
        # if 'model' in state_dict:
        #     param_dict = state_dict['model']
        # else:
        #     param_dict = state_dict

        # print("模型中所有层的名称：")
        # for name in param_dict.keys():
        #     print(name)

        for layer_name in layer_name_list:
            weight_key = f'{layer_name}'
            bias_key = f'{layer_name}.bias'
            # print(state_dict['model'].keys())
            weight_file_path = os.path.join(output_dir, f'{model_name}_{layer_name}.txt')
            with open(weight_file_path, 'w') as f:
                if layer_name in state_dict['model']:
                    weight = state_dict['model'][layer_name].cpu().numpy()
                    if weight.ndim == 3:
                    # 如果权重是3D数组，将其展平为2D数组
                        weight = weight.flatten()
                    elif weight.ndim == 4:
                    # 如果权重是4D数组，将其展平为2D数组
                        weight = weight.reshape(weight.shape[0], -1)
                    f.write(f"{layer_name}:\n")
                    np.savetxt(f, weight)
                    f.write("\n")
                else:
                    f.write(f"{layer_name} not found\n")
                # if bias_key in state_dict:
                #     bias = state_dict[bias_key].cpu().numpy()
                #     f.write(f"{bias_key}:\n")
                #     np.savetxt(f, bias.reshape(1, -1))
                #     f.write("\n")
                # else:
                #     f.write(f"{bias_key} not found\n")

            print(f"已保存 {layer_name} 的权重和偏置到 {layer_name}.txt")