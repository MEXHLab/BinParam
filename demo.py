# -*- coding: utf-8 -*-
# This script is borrowed and extended from https://github.com/mkocabas/VIBE/blob/master/demo.py and https://github.com/nkolot/SPIN/blob/master/demo.py
# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is
# holder of all proprietary rights on this computer program.
# You can only use this computer program if you have closed
# a license agreement with MPG or you get the right to use the computer
# program from someone who is authorized to grant you that right.
# Any use of the computer program without a valid license is prohibited and
# liable to prosecution.
#
# Copyright©2019 Max-Planck-Gesellschaft zur Förderung
# der Wissenschaften e.V. (MPG). acting on behalf of its Max Planck Institute
# for Intelligent Systems. All rights reserved.
#
# Contact: ps-license@tuebingen.mpg.de
'''
  --img_file /data/cyj/code/PyMAF/frames_dir/1.jpg \
EGL_DEVICE_ID=3 PYOPENGL_PLATFORM=egl python PyMAF/demo.py \
  --img_file /data/cyj/code/PyMAF/frames_dir/img1.png \
  --seed 2025 \
  --image_based \
  --output_folder /data/cyj/code/PyMAF/output \
  --detector yolov8 \
  --model_batch_size 1 \
  --cfg_file /data/cyj/code/PyMAF/configs/pymaf_config.yaml \
  --regressor pymaf_net \
  --checkpoint /data/cyj/code/PyMAF/logs/pymaf_res50_mix/pymaf_res50_mix_as_lp3_mlp256-128-64-5_Sep07-21-46-38-KlX/checkpoints/model_best.pt \
  --save_obj 
  --render_ratio 10.0



cd /data/cyj/code
EGL_DEVICE_ID=3 PYOPENGL_PLATFORM=egl python PyMAF/demo.py \
  --img_dir /data/cyj/code/PyMAFX/data/dataset/coco/coco_val/000000/coco-val \
  --num_images 100 \
  --seed 2025 \
  --image_based \
  --output_folder /data/cyj/code/PyMAF/output \
  --detector yolov8 \
  --model_batch_size 1 \
  --cfg_file /data/cyj/code/PyMAF/configs/pymaf_config.yaml \
  --regressor pymaf_net \
  --checkpoint /data/cyj/code/PyMAF/logs/pymaf_res50_mix/pymaf_res50_mix_as_lp3_mlp256-128-64-5_Sep07-21-46-38-KlX/checkpoints/model_best.pt \
  --save_obj 
  --render_ratio 10.0
'''
import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'

import cv2
import time
import json
import torch
import joblib
import argparse
import random
import numpy as np
from tqdm import tqdm
# from multi_person_tracker import MPT
from multi_person_tracker_yolov8 import MPT8
from torch.utils.data import DataLoader
import os.path as osp
from matplotlib.image import imsave
from skimage.transform import resize
from torchvision.transforms import Normalize

from core.cfgs import cfg, parse_args
from models import hmr, pymaf_net, SMPL
from core import path_config, constants
from datasets.inference import Inference
from utils.renderer import PyRenderer
from utils.imutils import crop
from utils.pose_tracker import run_posetracker
from utils.demo_utils import (
    download_url,
    convert_crop_cam_to_orig_img,
    prepare_rendering_results,
    video_to_images,
    images_to_video,
)

_yolov8_singleton = None


def _is_valid_image_file(file_path):
    if not os.path.isfile(file_path):
        return False
    file_name = os.path.basename(file_path)
    if file_name.startswith('.'):
        return False
    return True

MIN_NUM_FRAMES = 1


def _get_single_image_bbox(img_path, detector_type='yolov8'):
    """
    使用指定检测器获取单张图片的人体 bbox。
    返回格式: np.array([center_x, center_y, width, height])
    """
    global _yolov8_singleton
    if detector_type not in ['yolov8', 'yolo', 'yolov3']:
        return None

    try:
        if _yolov8_singleton is None:
            _yolov8_singleton = MPT8()
        results = _yolov8_singleton.model(img_path)[0].boxes.boxes.cpu().numpy()
    except Exception as detect_err:
        print(f'警告: 使用 YOLO 检测 {img_path} 失败: {detect_err}')
        return None

    if results.shape[0] == 0:
        return None

    human_boxes = results[results[:, 5] == 0]
    if human_boxes.shape[0] == 0:
        return None

    conf_idx = np.argmax(human_boxes[:, 4])
    x1, y1, x2, y2, _, _ = human_boxes[conf_idx]
    w = x2 - x1
    h = y2 - y1
    wh_max = max(w, h)
    center_x = x1 + w / 2.0
    center_y = y1 + h / 2.0
    return np.array([center_x, center_y, wh_max, wh_max], dtype=np.float32)


def process_image(img_file, input_res=224, bbox=None):
    """Read image, do preprocessing and possibly crop it according to the bounding box.
    If there are bounding box annotations, use them to crop the image.
    If no bounding box is specified but openpose detections are available, use them to get the bounding box.
    """
    normalize_img = Normalize(mean=constants.IMG_NORM_MEAN, std=constants.IMG_NORM_STD)
    img_bgr = cv2.imread(img_file)
    if img_bgr is None:
        raise FileNotFoundError(f'无法读取输入图片: {img_file}')
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    height = img.shape[0]
    width = img.shape[1]

    if bbox is not None:
        center = np.array([bbox[0], bbox[1]])
        scale = max(bbox[2], bbox[3]) / 200.0
    else:
        # Assume that the person is centerered in the image
        center = np.array([width // 2, height // 2])
        scale = max(height, width) / 200.0

    img_np = crop(img, center, scale, (input_res, input_res))
    img = img_np.astype(np.float32) / 255.
    img = torch.from_numpy(img).permute(2,0,1)
    norm_img = normalize_img(img.clone())[None]
    return img_np, img, norm_img, img_bgr, center, scale


def run_image_demo(args, img_file=None, output_subdir=None):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    img_path = img_file if img_file is not None else args.img_file
    if img_path is None:
        raise ValueError('未提供待处理的图片路径。')
    img_path = os.path.abspath(img_path)
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f'输入图片不存在: {img_path}')

    print(f'处理图片: {img_path}')

    if output_subdir is not None:
        normalized_subdir = os.path.normpath(output_subdir)
        if normalized_subdir in ('', '.'):
            normalized_subdir = None
        elif normalized_subdir.startswith('..'):
            normalized_subdir = None
    else:
        normalized_subdir = None

    if normalized_subdir is None:
        parent_dir = os.path.basename(os.path.dirname(img_path))
        if parent_dir:
            normalized_subdir = parent_dir
        else:
            normalized_subdir = os.path.splitext(os.path.basename(img_path))[0]

    # ========= Define model ========= #
    if args.regressor == 'hmr-spin':
        model = hmr(path_config.SMPL_MEAN_PARAMS).to(device)
    elif args.regressor == 'pymaf_net':
        model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=True).to(device)

    # ========= Load pretrained weights ========= #
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint)
        model.load_state_dict(checkpoint['model'], strict=True)

    # Load SMPL model
    smpl = SMPL(path_config.SMPL_MODEL_DIR,
                batch_size=1,
                create_transl=False).to(device)
    model.eval()

    detected_bbox = None
    if getattr(args, 'detector', None) in ['yolov8', 'yolo', 'yolov3']:
        detected_bbox = _get_single_image_bbox(img_path, detector_type=args.detector)
        if detected_bbox is None:
            print(f'警告: {img_path} 未检测到人体，使用整张图片居中裁剪。')

    # Preprocess input image and generate predictions
    img_np, img, norm_img, orig_img_bgr, center, scale = process_image(
        img_path,
        input_res=constants.IMG_RES,
        bbox=detected_bbox
    )
    orig_height, orig_width = orig_img_bgr.shape[:2]
    orig_img_rgb = cv2.cvtColor(orig_img_bgr, cv2.COLOR_BGR2RGB)
    bbox = np.array([[center[0], center[1], scale * 200, scale * 200]], dtype=np.float32)

    with torch.no_grad():
        if args.regressor == 'hmr-spin':
            pred_rotmat, pred_betas, pred_camera = model(norm_img.to(device))
            pred_output = smpl(betas=pred_betas, body_pose=pred_rotmat[:,1:], global_orient=pred_rotmat[:,0].unsqueeze(1), pose2rot=False)
            pred_vertices = pred_output.vertices
        elif args.regressor == 'pymaf_net':
            preds_dict, _ = model(norm_img.to(device))
            output = preds_dict['smpl_out'][-1]
            pred_camera = output['theta'][:, :3]
            pred_vertices = output['verts']

    pred_vertices = pred_vertices[0].cpu().numpy()

    pred_camera_np = pred_camera.cpu().numpy()
    orig_cam = convert_crop_cam_to_orig_img(
        cam=pred_camera_np,
        bbox=bbox,
        img_width=orig_width,
        img_height=orig_height
    )

    render_ratio = getattr(args, 'render_ratio', 1.0)
    if render_ratio is None or render_ratio <= 0:
        render_ratio = 1.0
    render_width = int(round(orig_width * render_ratio))
    render_height = int(round(orig_height * render_ratio))
    render_width = max(1, render_width)
    render_height = max(1, render_height)
    if render_ratio != 1.0:
        interp = cv2.INTER_CUBIC if render_ratio > 1 else cv2.INTER_AREA
        img_render = cv2.resize(orig_img_rgb, (render_width, render_height), interpolation=interp)
    else:
        img_render = orig_img_rgb.copy()
    cam_for_render = orig_cam.copy()
    if render_ratio != 1.0:
        cam_for_render[:, 0] *= render_ratio
        cam_for_render[:, 1] *= render_ratio
        if cam_for_render.shape[1] > 2:
            cam_for_render[:, 2] *= render_ratio
        if cam_for_render.shape[1] > 3:
            cam_for_render[:, 3] *= render_ratio

    renderer = PyRenderer(resolution=(render_width, render_height), max_render_size=max(render_width, render_height))

    # Render front-view shape
    save_mesh_path = None
    if args.save_obj:
        # 保存单张图片的 mesh（只保存一次正视角网格即可）
        mesh_folder = os.path.join(args.output_folder, normalized_subdir, 'meshes')
        os.makedirs(mesh_folder, exist_ok=True)
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        save_mesh_path = os.path.join(mesh_folder, f'{img_name}.obj')
    img_shape = renderer(
                    pred_vertices,
                    img=img_render.copy(),
                    cam=cam_for_render[0],
                    color_type='white',
                    mesh_filename=save_mesh_path
                )
    # 透明背景的前视图（RGBA）
    img_shape_rgba = renderer(
                    pred_vertices,
                    img=np.zeros_like(img_render),
                    cam=cam_for_render[0],
                    color_type='white',
                    mesh_filename=None,
                    rgba_mode=True
                )

    # Render side views
    aroundy = cv2.Rodrigues(np.array([0, np.radians(90.), 0]))[0]
    center = pred_vertices.mean(axis=0)
    rot_vertices = np.dot((pred_vertices - center), aroundy) + center

    # Render side-view shape
    img_shape_side = renderer(
                        rot_vertices,
                        img=np.ones_like(img_render),
                        cam=cam_for_render[0],
                        color_type='white',
                        mesh_filename=save_mesh_path
                    )
    # 透明背景的侧视图（RGBA）
    img_shape_side_rgba = renderer(
                        rot_vertices,
                        img=np.zeros_like(img_render),
                        cam=cam_for_render[0],
                        color_type='white',
                        mesh_filename=None,
                        rgba_mode=True
                    )

    # ========= Save rendered image ========= #
    output_path = os.path.join(args.output_folder, normalized_subdir)
    os.makedirs(output_path, exist_ok=True)

    img_name = os.path.splitext(os.path.basename(img_path))[0]
    save_name = os.path.join(output_path, img_name)

    cv2.imwrite(save_name + '_orig.png', orig_img_bgr)
    cv2.imwrite(save_name + '_smpl.png', cv2.cvtColor(img_shape, cv2.COLOR_RGB2BGR))
    cv2.imwrite(save_name + '_smpl_side.png', cv2.cvtColor(img_shape_side, cv2.COLOR_RGB2BGR))
    # 保存 RGBA（透明背景）为 PNG
    imsave(save_name + '_smpl_rgba.png', img_shape_rgba)
    imsave(save_name + '_smpl_side_rgba.png', img_shape_side_rgba)

    print(f'Saved the result image to {output_path}.')


def run_video_demo(args):
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')

    if args.image_folder is None:
        video_file = args.vid_file

        # ========= [Optional] download the youtube video ========= #
        if video_file.startswith('https://www.youtube.com'):
            print(f'Donwloading YouTube video \"{video_file}\"')
            video_file = download_url(video_file, '/tmp')

            if video_file is None:
                exit('Youtube url is not valid!')

            print(f'YouTube Video has been downloaded to {video_file}...')

        if not os.path.isfile(video_file):
            exit(f'Input video \"{video_file}\" does not exist!')

        output_path = os.path.join(args.output_folder, os.path.basename(video_file).replace('.mp4', ''))

        image_folder, num_frames, img_shape = video_to_images(video_file, return_info=True)
    else:
        image_folder = args.image_folder
        num_frames = len(os.listdir(image_folder))
        img_shape = cv2.imread(osp.join(image_folder, os.listdir(image_folder)[0])).shape

        output_path = os.path.join(args.output_folder, osp.split(image_folder)[-1])

    os.makedirs(output_path, exist_ok=True)

    print(f'Input video number of frames {num_frames}')
    if not args.image_based:
        orig_height, orig_width = img_shape[:2]

    total_time = time.time()

    # ========= Run tracking ========= #
    bbox_scale = 1.0
    if args.use_gt:
        with open(args.anno_file) as f:
            tracking_anno = json.load(f)
        tracking_results = {}
        for tracklet in tracking_anno:
            track_id = tracklet['idx']
            frames = tracklet['frames']
            f_id = []
            bbox = []
            for f in frames:
                f_id.append(f['frame_id'])
                x_tl, y_tl = f['rect']['tl']['x'] * orig_width, f['rect']['tl']['y'] * orig_height
                x_br, y_br = f['rect']['br']['x'] * orig_width, f['rect']['br']['y'] * orig_height

                x_c, y_c = (x_br + x_tl) / 2., (y_br + y_tl) / 2.
                w, h = x_br - x_tl, y_br - y_tl
                wh_max = max(w, h)
                x_tl, y_tl = x_c - wh_max / 2., y_c - wh_max / 2.

                bbox.append(np.array([x_c, y_c, wh_max, wh_max]))
            f_id = np.array(f_id)
            bbox = np.array(bbox)
            tracking_results[track_id] = {'frames': f_id, 'bbox': bbox}
    else:
        # bbox_scale = 1.1
        if args.tracking_method == 'pose':
            if not os.path.isabs(video_file):
                video_file = os.path.join(os.getcwd(), video_file)
            tracking_results = run_posetracker(video_file, staf_folder=args.staf_dir, display=args.display)
        else:
            if args.detector in ['yolo', 'yolov3']:
                # run multi object tracker
                # todo MPT => MPT8
                mot = MPT8(
                    device=device,
                    batch_size=args.tracker_batch_size,
                    display=args.display,
                    detector_type='yolo',
                    output_format='dict',
                    # yolo_img_size=args.yolo_img_size,
                    yolo_img_size=704,
                    detection_threshold=.1,
                )
            elif args.detector == 'yolov8':
                mot = MPT8()
            tracking_results = mot(image_folder)

    # remove tracklets if num_frames is less than MIN_NUM_FRAMES
    for person_id in list(tracking_results.keys()):
        if tracking_results[person_id]['frames'].shape[0] < MIN_NUM_FRAMES:
            del tracking_results[person_id]

    # ========= Define model ========= #
    if args.regressor == 'hmr-spin':
        model = hmr(path_config.SMPL_MEAN_PARAMS).to(device)
    elif args.regressor == 'pymaf_net':
        model = pymaf_net(path_config.SMPL_MEAN_PARAMS, pretrained=True).to(device)

    # ========= Load pretrained weights ========= #
    if args.checkpoint is not None:
        checkpoint = torch.load(args.checkpoint)
        model.load_state_dict(checkpoint['model'], strict=True)

    model.eval()
    print(f'Loaded pretrained weights from \"{args.checkpoint}\"')

    # ========= Run pred on each person ========= #
    if args.recon_result_file:
        pred_results = joblib.load(args.recon_result_file)
        print('Loaded results from ' + args.recon_result_file)
    else:
        if args.pre_load_imgs:
            image_file_names = [
                osp.join(image_folder, x)
                for x in os.listdir(image_folder)
                if x.endswith('.png') or x.endswith('.jpg')
            ]
            image_file_names = sorted(image_file_names)
            image_file_names = np.array(image_file_names)
            pre_load_imgs = []
            for file_name in image_file_names:
                pre_load_imgs.append(cv2.cvtColor(cv2.imread(file_name), cv2.COLOR_BGR2RGB))
            pre_load_imgs = np.array(pre_load_imgs)
            print('image_file_names', pre_load_imgs.shape)
        else:
            image_file_names = None
        print(f'Running reconstruction on each tracklet...')
        pred_time = time.time()
        pred_results = {}
        for person_id in tqdm(list(tracking_results.keys())):
            bboxes = joints2d = None

            if args.tracking_method == 'bbox':
                bboxes = tracking_results[person_id]['bbox']
            elif args.tracking_method == 'pose':
                joints2d = tracking_results[person_id]['joints2d']

            frames = tracking_results[person_id]['frames']

            if args.pre_load_imgs:
                print('image_file_names frames', pre_load_imgs[frames].shape)
                dataset = Inference(
                    image_folder=image_folder,
                    frames=frames,
                    bboxes=bboxes,
                    joints2d=joints2d,
                    scale=bbox_scale,
                    pre_load_imgs=pre_load_imgs[frames]
                )
            else:
                dataset = Inference(
                    image_folder=image_folder,
                    frames=frames,
                    bboxes=bboxes,
                    joints2d=joints2d,
                    scale=bbox_scale,
                )

            if args.image_based:
                img_shape = cv2.imread(osp.join(image_folder, os.listdir(image_folder)[frames[0]])).shape
                orig_height, orig_width = img_shape[:2]

            bboxes = dataset.bboxes
            frames = dataset.frames
            has_keypoints = True if joints2d is not None else False

            dataloader = DataLoader(dataset, batch_size=args.model_batch_size, num_workers=8)

            with torch.no_grad():

                pred_cam, pred_verts, pred_pose, pred_betas, pred_joints3d, norm_joints2d = [], [], [], [], [], []

                for batch in dataloader:
                    if has_keypoints:
                        batch, nj2d = batch
                        norm_joints2d.append(nj2d.numpy().reshape(-1, 21, 3))

                    # batch = batch.unsqueeze(0)
                    batch = batch.to(device)

                    # batch_size, seqlen = batch.shape[:2]
                    batch_size = batch.shape[0]
                    seqlen = 1
                    if args.regressor == 'hmr-spin':
                        # TODO
                        raise NotImplementedError()
                    elif args.regressor == 'pymaf_net':
                        preds_dict, _ = model(batch)

                    output = preds_dict['smpl_out'][-1]

                    pred_cam.append(output['theta'][:, :3].reshape(batch_size * seqlen, -1))
                    pred_verts.append(output['verts'].reshape(batch_size * seqlen, -1, 3))
                    pred_pose.append(output['theta'][:, 13:85].reshape(batch_size * seqlen, -1))
                    pred_betas.append(output['theta'][:, 3:13].reshape(batch_size * seqlen, -1))
                    pred_joints3d.append(output['kp_3d'].reshape(batch_size * seqlen, -1, 3))

                pred_cam = torch.cat(pred_cam, dim=0)
                pred_verts = torch.cat(pred_verts, dim=0)
                pred_pose = torch.cat(pred_pose, dim=0)
                pred_betas = torch.cat(pred_betas, dim=0)
                pred_joints3d = torch.cat(pred_joints3d, dim=0)

                del batch

            # ========= Save results to a pickle file ========= #
            pred_cam = pred_cam.cpu().numpy()
            pred_verts = pred_verts.cpu().numpy()
            pred_pose = pred_pose.cpu().numpy()
            pred_betas = pred_betas.cpu().numpy()
            pred_joints3d = pred_joints3d.cpu().numpy()

            orig_cam = convert_crop_cam_to_orig_img(
                cam=pred_cam,
                bbox=bboxes,
                img_width=orig_width,
                img_height=orig_height
            )

            output_dict = {
                'pred_cam': pred_cam,
                'orig_cam': orig_cam,
                'verts': pred_verts,
                'pose': pred_pose,
                'betas': pred_betas,
                'joints3d': pred_joints3d,
                'joints2d': joints2d,
                'bboxes': bboxes,
                'frame_ids': frames,
            }

            pred_results[person_id] = output_dict

        del model

        end = time.time()
        fps = num_frames / (end - pred_time)

        print(f'FPS: {fps:.2f}')
        total_time = time.time() - total_time
        print(f'Total time spent: {total_time:.2f} seconds (including model loading time).')
        print(f'Total FPS (including model loading time): {num_frames / total_time:.2f}.')

        print(f'Saving output results to \"{os.path.join(output_path, "output.pkl")}\".')

        joblib.dump(pred_results, os.path.join(output_path, "output.pkl"))

    if not args.no_render:
        # ========= Render results as a single video ========= #
        renderer = PyRenderer(resolution=(orig_width, orig_height))

        output_img_folder = os.path.join(output_path, osp.split(image_folder)[-1] + '_output')
        os.makedirs(output_img_folder, exist_ok=True)

        print(f'Rendering output video, writing frames to {output_img_folder}')

        # prepare results for rendering
        frame_results = prepare_rendering_results(pred_results, num_frames)

        image_file_names = sorted([
            os.path.join(image_folder, x)
            for x in os.listdir(image_folder)
            if x.endswith('.png') or x.endswith('.jpg')
        ])

        # 统一使用白色网格
        color_type = 'white'

        for frame_idx in tqdm(range(len(image_file_names))):
            img_fname = image_file_names[frame_idx]
            img = cv2.imread(img_fname)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if args.render_ratio != 1:
                img = resize(img, (int(img.shape[0] * args.render_ratio), int(img.shape[1] * args.render_ratio)), anti_aliasing=True)
                img = (img * 255).astype(np.uint8)

            raw_img = img.copy()

            if args.sideview:
                side_img = np.zeros_like(img)

            if args.empty_bg:
                empty_img = np.zeros_like(img)

            for person_id, person_data in frame_results[frame_idx].items():
                frame_verts = person_data['verts']
                frame_cam = person_data['cam']

                mesh_filename = None

                if args.save_obj:
                    mesh_folder = os.path.join(output_path, 'meshes', f'{person_id:04d}')
                    os.makedirs(mesh_folder, exist_ok=True)
                    mesh_filename = os.path.join(mesh_folder, f'{frame_idx:06d}.obj')

                if args.empty_bg:
                    img, empty_img = renderer(
                            frame_verts,
                            img=[img, empty_img],
                            cam=frame_cam,
                            color_type=color_type,
                            mesh_filename=mesh_filename
                        )
                else:
                    img = renderer(
                        frame_verts,
                        img=img,
                        cam=frame_cam,
                        color_type=color_type,
                        mesh_filename=mesh_filename
                    )

                if args.sideview:
                    side_img = renderer(
                        frame_verts,
                        img=side_img,
                        cam=frame_cam,
                        color_type=color_type,
                        angle=270,
                        axis=[0,1,0],
                    )

            if args.with_raw:
                img = np.concatenate([raw_img, img], axis=1)

            if args.empty_bg:
                img = np.concatenate([img, empty_img], axis=1)

            if args.sideview:
                img = np.concatenate([img, side_img], axis=1)

            cv2.imwrite(os.path.join(output_img_folder, f'{frame_idx:06d}.png'), img)
            if args.image_based:
                imsave(os.path.join(output_img_folder, osp.split(img_fname)[-1][:-4]+'.png'), img)
            else:
                imsave(os.path.join(output_img_folder, f'{frame_idx:06d}.png'), img)

            if args.display:
                cv2.imshow('Video', img)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        if args.display:
            cv2.destroyAllWindows()

        # ========= Save rendered video ========= #
        vid_name = osp.split(image_folder)[-1] if args.image_folder is not None else os.path.basename(video_file)
        save_name = f'{vid_name.replace(".mp4", "")}_result.mp4'
        save_name = os.path.join(output_path, save_name)
        if not args.image_based:
            print(f'Saving result video to {save_name}')
            images_to_video(img_folder=output_img_folder, output_vid_file=save_name)
        # shutil.rmtree(output_img_folder)

    # shutil.rmtree(image_folder)
    print('================= END =================')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_file', type=str,
                        help='Path to a single input image')
    parser.add_argument('--img_dir', type=str, default=None,
                        help='Path to a directory containing images for random sampling')
    parser.add_argument('--num_images', type=int, default=1,
                        help='Number of images to sample from img_dir (<=0 表示选择全部)')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子，用于控制图片采样顺序')
    parser.add_argument('--vid_file', type=str,
                        help='input video path or youtube link')
    parser.add_argument('--image_folder', type=str, default=None,
                        help='input image folder')
    parser.add_argument('--output_folder', type=str, default='output',
                        help='output folder to write results')
    parser.add_argument('--tracking_method', type=str, default='bbox', choices=['bbox', 'pose'],
                        help='tracking method to calculate the tracklet of a subject from the input video')
    #todo default='yolo' => 'yolov8'
    parser.add_argument('--detector', type=str, default='yolo', choices=['yolo', 'maskrcnn', 'yolov3', 'yolov8'],
                        help='object detector to be used for bbox tracking')
    parser.add_argument('--yolo_img_size', type=int, default=416,
                        help='input image size for yolo detector')
    parser.add_argument('--tracker_batch_size', type=int, default=12,
                        help='batch size of object detector used for bbox tracking')
    parser.add_argument('--staf_dir', type=str, default='/home/jd/Projects/2D/STAF',
                        help='path to directory STAF pose tracking method.')
    parser.add_argument('--regressor', type=str, default='pymaf_net',
                        help='Name of the SMPL regressor.')
    parser.add_argument('--cfg_file', type=str, default='configs/pymaf_config.yaml',
                        help='config file path.')
    parser.add_argument('--checkpoint', default=None,
                        help='Path to network checkpoint')
    parser.add_argument('--misc', default=None, type=str, nargs="*",
                        help='other parameters')
    parser.add_argument('--model_batch_size', type=int, default=8,
                        help='batch size for SMPL prediction')
    parser.add_argument('--display', action='store_true',
                        help='visualize the results of each step during demo')
    parser.add_argument('--no_render', action='store_true',
                        help='disable final rendering of output video.')
    parser.add_argument('--with_raw', action='store_true',
                        help='attach raw image.')
    parser.add_argument('--empty_bg', action='store_true',
                        help='render meshes on empty background.')
    parser.add_argument('--sideview', action='store_true',
                        help='render meshes from alternate viewpoint.')
    parser.add_argument('--image_based', action='store_true',
                        help='image based reconstruction.')
    parser.add_argument('--use_gt', action='store_true',
                        help='use the ground truth tracking annotations.')
    parser.add_argument('--anno_file', type=str, default='',
                        help='path to tracking annotation file.')
    parser.add_argument('--render_ratio', type=float, default=1.,
                        help='ratio for render resolution')
    parser.add_argument('--recon_result_file', type=str, default='',
                        help='path to reconstruction result file.')
    parser.add_argument('--pre_load_imgs', action='store_true',
                        help='pred-load input images.')
    parser.add_argument('--save_obj', action='store_true',
                        help='save results as .obj files.')

    args = parser.parse_args()
    parse_args(args)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        cfg.SEED_VALUE = args.seed

    if args.img_dir is not None:
        img_dir = os.path.abspath(args.img_dir)
        if not os.path.isdir(img_dir):
            raise FileNotFoundError(f'输入图片目录不存在: {img_dir}')

        supported_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
        all_img_files = []
        for root, _, files in os.walk(img_dir):
            for file_name in files:
                if not file_name.lower().endswith(supported_ext):
                    continue
                abs_path = os.path.join(root, file_name)
                if not _is_valid_image_file(abs_path):
                    print(f'警告: 跳过无效图片文件 {abs_path}')
                    continue
                all_img_files.append(abs_path)

        if not all_img_files:
            raise RuntimeError(f'在目录 {img_dir} 下未找到任何支持的图片文件。')

        all_img_files.sort()
        if args.num_images > 0 and args.num_images < len(all_img_files):
            rng = random.Random(args.seed) if args.seed is not None else random
            selected_images = rng.sample(all_img_files, args.num_images)
        else:
            selected_images = list(all_img_files)
            if args.seed is not None:
                rng = random.Random(args.seed)
                rng.shuffle(selected_images)

        base_dir_name = os.path.basename(os.path.normpath(img_dir))
        if base_dir_name in ('', '.', os.path.sep):
            base_dir_name = 'images'

        print(f'从目录 {img_dir} 中共找到 {len(all_img_files)} 张图片，选取 {len(selected_images)} 张进行可视化。')
        for image_path in selected_images:
            relative_parent = os.path.relpath(os.path.dirname(image_path), start=img_dir)
            if relative_parent in ('.', ''):
                output_subdir = base_dir_name
            else:
                output_subdir = os.path.join(base_dir_name, relative_parent)
            try:
                run_image_demo(args, img_file=image_path, output_subdir=output_subdir)
            except FileNotFoundError as fnf_err:
                print(f'警告: {fnf_err}，已跳过该图片。')
    elif args.img_file is not None:
        print('Run demo for a single input image.')
        run_image_demo(args)
    else:
        print('Run demo for a video input.')
        run_video_demo(args)
