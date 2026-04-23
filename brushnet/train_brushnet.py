#!/usr/bin/env python
# coding=utf-8
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["NCCL_IB_DISABLE"] = "1"
os.environ["NCCL_P2P_DISABLE"] = "1"
import argparse
import contextlib
import gc
import logging
import math
import os
import random
import shutil
from pathlib import Path
import json
import cv2
import base64
import json
import itertools
# import imgaug.augmenters as iaa

import accelerate
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch.utils.data import Dataset
import transformers
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from huggingface_hub import create_repo, upload_folder
from packaging import version
from PIL import Image, ImageDraw
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoTokenizer, PretrainedConfig

import diffusers
from diffusers import (
    AutoencoderKL,
    DDPMScheduler,
    StableDiffusionBrushNetPipeline,
    UniPCMultistepScheduler,
)
from models.contra_loss import FeatureEncoder, self_contrastive_loss
from models.brushnet import BrushNetModelCustom
from models.unet_2d_condition import UNet2DConditionModelCustom
from diffusers.optimization import get_scheduler
from diffusers.utils import check_min_version, is_wandb_available
from diffusers.utils.hub_utils import load_or_create_model_card, populate_model_card
from diffusers.utils.import_utils import is_xformers_available
from diffusers.utils.torch_utils import is_compiled_module
from transformers import CLIPTextModel

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.27.0.dev0")

logger = get_logger(__name__)


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="Simple example of a BrushNet training script.")
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default="runwayml/stable-diffusion-v1-5",
        # required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--brushnet_model_name_or_path",
        type=str,
        default=None,
        help="Path to pretrained brushnet model or model identifier from huggingface.co/models."
        " If not specified brushnet weights are initialized from unet.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Pretrained tokenizer name or path if not the same as model_name",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./logs/brushnet",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="./cache",
        help="The directory where the downloaded models and datasets will be stored.",
    )
    parser.add_argument("--seed", type=int, default=998244353, help="A seed for reproducible training.")
    parser.add_argument(
        "--resolution",
        type=int,
        default=384,
        help=(
            "The resolution for input images, all the images in the train/validation dataset will be resized to this"
            " resolution"
        ),
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=8, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument("--num_train_epochs", type=int, default=10000)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=10000*10000,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=5000,
        help=(
            "Save a checkpoint of the training state every X updates. Checkpoints can be used for resuming training via `--resume_from_checkpoint`. "
            "In the case that the checkpoint is better than the final trained model, the checkpoint can also be used for inference."
            "Using a checkpoint for inference requires separate loading of the original pipeline and the individual checkpointed model components."
            "See https://huggingface.co/docs/diffusers/main/en/training/dreambooth#performing-inference-using-a-saved-checkpoint for step by step"
            "instructions."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        # default="logs/sobel_brushnet/checkpoint-97000",
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-5,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of hard resets of the lr in cosine_with_restarts scheduler.",
    )
    parser.add_argument("--lr_power", type=float, default=1.0, help="Power factor of the polynomial scheduler.")
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=4,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--enable_xformers_memory_efficient_attention", action="store_true", help="Whether or not to use xformers."
    )
    parser.add_argument(
        "--set_grads_to_none",
        action="store_true",
        help=(
            "Save more memory by using setting grads to None instead of zero. Be aware, that this changes certain"
            " behaviors, so disable this argument if it causes any problems. More info:"
            " https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html"
        ),
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help=(
            "The name of the Dataset (from the HuggingFace hub) to train on (could be your own, possibly private,"
            " dataset). It can also be a path pointing to a local copy of a dataset in your filesystem,"
            " or to a folder containing files that 🤗 Datasets can understand."
        ),
    )
    parser.add_argument(
        "--dataset_config_name",
        type=str,
        default=None,
        help="The config of the Dataset, leave as None if there's only one config.",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default="/home/linhai/muworld/datas/polyp/TrainDataset-PVT/",
        help=(
            "A folder containing the training data. Folder contents must follow the structure described in"
            " https://huggingface.co/docs/datasets/image_dataset#imagefolder. In particular, a `metadata.jsonl` file"
            " must exist to provide the captions for the images. Ignored if `dataset_name` is specified."
        ),
    )
    parser.add_argument(
        "--image_column", type=str, default="image", help="The column of the dataset containing the target image."
    )
    parser.add_argument(
        "--conditioning_image_column",
        type=str,
        default="conditioning_image",
        help="The column of the dataset containing the brushnet conditioning image.",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default="text",
        help="The column of the dataset containing a caption or a list of captions.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
    parser.add_argument(
        "--proportion_empty_prompts",
        type=float,
        default=0,
        help="Proportion of image prompts to be replaced with empty strings. Defaults to 0 (no prompt replacement).",
    )
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=["a photo of a polyp"],
        nargs="+",
        help=(
            "A set of prompts evaluated every `--validation_steps` and logged to `--report_to`."
            " Provide either a matching number of `--validation_image`s, a single `--validation_image`"
            " to be used with all prompts, or a single prompt that will be used with all `--validation_image`s."
        ),
    )
    parser.add_argument(
        "--validation_image",
        type=str,
        default=["/home/linhai/muworld/datas/ISIC2016/test/images/ISIC_0000003.jpg",],
        nargs="+",
        help=(
            "A set of paths to the paintingnet conditioning image be evaluated every `--validation_steps`"
            " and logged to `--report_to`. Provide either a matching number of `--validation_prompt`s, a"
            " a single `--validation_prompt` to be used with all `--validation_image`s, or a single"
            " `--validation_image` that will be used with all `--validation_prompt`s."
        ),
    )
    parser.add_argument(
        "--validation_mask",
        type=str,
        default=["/home/linhai/muworld/datas/ISIC2016/test/masks/ISIC_0000003.png",],
        nargs="+",
        help=(
            "A set of paths to the paintingnet conditioning image be evaluated every `--validation_steps`"
            " and logged to `--report_to`. Provide either a matching number of `--validation_prompt`s, a"
            " a single `--validation_prompt` to be used with all `--validation_image`s, or a single"
            " `--validation_image` that will be used with all `--validation_prompt`s."
        ),
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of images to be generated for each `--validation_image`, `--validation_prompt` pair",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=500,
        help=(
            "Run validation every X steps. Validation consists of running the prompt"
            " `args.validation_prompt` multiple times: `args.num_validation_images`"
            " and logging the images."
        ),
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="brushnet",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )
    parser.add_argument(
        "--random_mask",
        action="store_true",
        help=(
            "Training BrushNet with random mask"
        ),
    )

    if input_args is not None:
        args = parser.parse_args(input_args)
    else:
        args = parser.parse_args()

    if args.dataset_name is None and args.train_data_dir is None:
        raise ValueError("Specify either `--dataset_name` or `--train_data_dir`")

    if args.dataset_name is not None and args.train_data_dir is not None:
        raise ValueError("Specify only one of `--dataset_name` or `--train_data_dir`")

    if args.proportion_empty_prompts < 0 or args.proportion_empty_prompts > 1:
        raise ValueError("`--proportion_empty_prompts` must be in the range [0, 1].")

    if args.validation_prompt is not None and args.validation_image is None:
        raise ValueError("`--validation_image` must be set if `--validation_prompt` is set")

    if args.validation_prompt is None and args.validation_image is not None:
        raise ValueError("`--validation_prompt` must be set if `--validation_image` is set")

    if (
        args.validation_image is not None
        and args.validation_prompt is not None
        and len(args.validation_image) != 1
        and len(args.validation_prompt) != 1
        and len(args.validation_image) != len(args.validation_prompt)
    ):
        raise ValueError(
            "Must provide either 1 `--validation_image`, 1 `--validation_prompt`,"
            " or the same number of `--validation_prompt`s and `--validation_image`s"
        )

    if args.resolution % 8 != 0:
        raise ValueError(
            "`--resolution` must be divisible by 8 for consistently sized encoded images between the VAE and the brushnet encoder."
        )

    return args

class ImageMaskFoldersDataset(torch.utils.data.Dataset):
    def __init__(self, image_dirs, mask_dirs, captions=None):
        assert len(image_dirs) == len(mask_dirs), "image_dirs 和 mask_dirs 长度要一致"
        self.image_files = []
        self.mask_files = []
        self.captions = []

        for i, (img_dir, msk_dir) in enumerate(zip(image_dirs, mask_dirs)):
            imgs = sorted([
                os.path.join(img_dir, f) 
                for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ])
            msks = sorted([
                os.path.join(msk_dir, f)
                for f in os.listdir(msk_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ])
            assert len(imgs) == len(msks), f"{img_dir} 和 {msk_dir} 文件数量不一致"
            
            self.image_files.extend(imgs)
            self.mask_files.extend(msks)
            
            if captions:
                self.captions.extend(captions[i])  # captions[i] 是当前目录对应的列表
            else:
                self.captions.extend(["a photo of a polyp"] * len(imgs))

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_files[idx], cv2.IMREAD_COLOR)  # BGR
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)               # 转为 RGB
        
        mask = cv2.imread(self.mask_files[idx], cv2.IMREAD_GRAYSCALE)  # 单通道
        mask = mask[:, :, np.newaxis]                                   # [H, W, 1]

        h, w = image.shape[:2]

        example = {
            "image": image,
            "segmentation": mask,
            "caption": self.captions[idx].encode("utf-8"),
            "height": h,
            "width": w,
        }
        return example



class MyWebDataset():
    def __init__(self,resolution,tokenizer,random_mask):
        self.resolution = resolution
        self.tokenizer = tokenizer
        self.random_mask = random_mask

    def random_brush_gen(
        self,
        max_tries,
        h,
        w,
        min_num_vertex = 0,
        max_num_vertex = 8,
        mean_angle = 2*math.pi / 5,
        angle_range = 2*math.pi / 15,
        min_width = 128,
        max_width = 128):
        H, W = h, w
        average_radius = math.sqrt(H*H+W*W) / 8
        mask = Image.new('L', (W, H), 0)
        for _ in range(np.random.randint(max_tries)):
            num_vertex = np.random.randint(min_num_vertex, max_num_vertex)
            angle_min = mean_angle - np.random.uniform(0, angle_range)
            angle_max = mean_angle + np.random.uniform(0, angle_range)
            angles = []
            vertex = []
            for i in range(num_vertex):
                if i % 2 == 0:
                    angles.append(2*math.pi - np.random.uniform(angle_min, angle_max))
                else:
                    angles.append(np.random.uniform(angle_min, angle_max))

            h, w = mask.size
            vertex.append((int(np.random.randint(0, w)), int(np.random.randint(0, h))))
            for i in range(num_vertex):
                r = np.clip(
                    np.random.normal(loc=average_radius, scale=average_radius//2),
                    0, 2*average_radius)
                new_x = np.clip(vertex[-1][0] + r * math.cos(angles[i]), 0, w)
                new_y = np.clip(vertex[-1][1] + r * math.sin(angles[i]), 0, h)
                vertex.append((int(new_x), int(new_y)))

            draw = ImageDraw.Draw(mask)
            width = int(np.random.uniform(min_width, max_width))
            draw.line(vertex, fill=1, width=width)
            for v in vertex:
                draw.ellipse((v[0] - width//2,
                            v[1] - width//2,
                            v[0] + width//2,
                            v[1] + width//2),
                            fill=1)
            if np.random.random() > 0.5:
                mask.transpose(Image.FLIP_LEFT_RIGHT)
            if np.random.random() > 0.5:
                mask.transpose(Image.FLIP_TOP_BOTTOM)
        mask = np.asarray(mask, np.uint8)
        if np.random.random() > 0.5:
            mask = np.flip(mask, 0)
        if np.random.random() > 0.5:
            mask = np.flip(mask, 1)
        return mask


    def random_mask_gen(self, h, w):
        mask = np.ones((h, w), np.uint8)
        mask = np.logical_and(mask, 1 - self.random_brush_gen(4, h, w))  # hole denoted as 0, reserved as 1
        return mask[np.newaxis, ...].astype(np.float32)


    def rle2mask(self, mask_rle, shape):# height width
        # Decode rle encoded mask.
        mask_rle=np.array(mask_rle)
        starts, lengths = [np.asarray(x, dtype=int) for x in (mask_rle[0:][::2], mask_rle[1:][::2])]
        starts -= 1
        ends = starts + lengths
        img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
        for lo, hi in zip(starts, ends):
            img[lo:hi] = 1
        return img.reshape(shape, order='F')

    def tokenize_captions(self, caption, is_train=True):
        if random.random() < args.proportion_empty_prompts:
            caption=""
        elif isinstance(caption, str):
            caption=caption
        elif isinstance(caption, (list, np.ndarray)):
            # take a random caption if there are multiple
            caption=random.choice(caption) if is_train else caption[0]
        else:
            raise ValueError(
                f"Caption column `{caption_column}` should contain either strings or lists of strings."
            )
        inputs = self.tokenizer(
            caption, max_length=self.tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt"
        )
        return inputs.input_ids
    
    def sobel_edge(self, image: np.ndarray):
        """
        image: [H, W, 3] RGB, float32, [-1,1] 或 [0,255]
        返回: [1, H, W] tensor, Sobel edge map
        """
        if image.max() > 1.0:
            gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        else:
            gray = cv2.cvtColor(((image + 1.0) * 127.5).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

        gray = torch.tensor(gray).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        sobel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32).view(1,1,3,3)
        sobel_y = torch.tensor([[1, 2, 1], [0,0,0], [-1,-2,-1]], dtype=torch.float32).view(1,1,3,3)

        edge_x = F.conv2d(gray, sobel_x, padding=1)
        edge_y = F.conv2d(gray, sobel_y, padding=1)
        edge = torch.sqrt(edge_x**2 + edge_y**2 + 1e-6)
        edge = edge / (edge.max() + 1e-6)
        return edge[0]

    def scharr_edge(self, image: np.ndarray):
        """
        image: [H, W, 3] RGB, float32, [-1,1] 或 [0,255]
        返回: [1, H, W] tensor, Scharr edge map
        """
        # === 1. 转灰度 ===
        if image.max() > 1.0:
            gray = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        else:
            gray = cv2.cvtColor(((image + 1.0) * 127.5).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)

        gray = torch.tensor(gray).unsqueeze(0).unsqueeze(0)  # [1,1,H,W]

        # === 2. Scharr 卷积核 ===
        scharr_x = torch.tensor(
            [[3, 0, -3],
            [10, 0, -10],
            [3, 0, -3]], dtype=torch.float32
        ).view(1, 1, 3, 3)

        scharr_y = torch.tensor(
            [[3, 10, 3],
            [0,  0, 0],
            [-3, -10, -3]], dtype=torch.float32
        ).view(1, 1, 3, 3)

        # === 3. 卷积计算梯度 ===
        edge_x = F.conv2d(gray, scharr_x, padding=1)
        edge_y = F.conv2d(gray, scharr_y, padding=1)

        # === 4. 边缘强度 ===
        edge = torch.sqrt(edge_x**2 + edge_y**2 + 1e-6)
        edge = edge / (edge.max() + 1e-6)

        return edge[0]

    def __call__(self,examples):
        pixel_values=[]
        conditioning_pixel_values=[]
        masks=[]
        input_ids=[]
        # sobel_edges = []
        scharr_edges = []
        masked_sobel_edges = []
        
        for example in examples:
            caption = example["caption"].decode("utf-8")
            image = example["image"]            # [H, W, 3], RGB
            mask = example["segmentation"]      # [H, W, 1]
            mask = (mask>127.5).astype(np.float32)
            
            h, w = image.shape[:2]
            scale = self.resolution / min(h, w, self.resolution)
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)[:,:,np.newaxis]
            x = random.randint(0, new_w - self.resolution)
            y = random.randint(0, new_h - self.resolution)
            image = image[y:y+self.resolution, x:x+self.resolution, :]
            mask = mask[y:y+self.resolution, x:x+self.resolution, :]  
            # normalize
            image = (image.astype(np.float32) / 127.5) - 1.0
            masked_image = image * mask

            # --- 提取 Sobel edge ---
            # edge = self.scharr_edge(image)  # [1,H,W]
            masked_edge = self.sobel_edge(masked_image)  # [1,H,W]
            
            pixel_values.append(torch.tensor(image).permute(2,0,1))
            # conditioning_pixel_values.append(torch.tensor(masked_image).permute(2,0,1))
            masks.append(torch.tensor(mask).permute(2,0,1))
            input_ids.append(self.tokenize_captions(caption)[0])
            # sobel_edges.append(edge)
            # scharr_edges.append(edge)
            masked_sobel_edges.append(masked_edge)

        pixel_values = torch.stack(pixel_values)
        pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
        # conditioning_pixel_values = torch.stack(conditioning_pixel_values)
        # conditioning_pixel_values = conditioning_pixel_values.to(memory_format=torch.contiguous_format).float()
        masks = torch.stack(masks)
        masks = masks.to(memory_format=torch.contiguous_format).float()
        input_ids = torch.stack(input_ids)
        # sobel_edges = torch.stack(sobel_edges).float()  # [B,1,H,W]
        # scharr_edges = torch.stack(scharr_edges).float()  # [B,1,H,W]
        masked_sobel_edges = torch.stack(masked_sobel_edges).float()  # [B,1,H,W]

        return {
            "pixel_values": pixel_values,
            # "conditioning_pixel_values": conditioning_pixel_values,
            "conditioning_pixel_values": pixel_values,
            "masks":masks,
            "input_ids": input_ids,
            # "sobel_edges": sobel_edges, 
            # "scharr_edges": scharr_edges,
            "masked_sobel_edges": masked_sobel_edges,
        }

def compute_sobel_edges_cuda(pred_x0):
    """
    pred_x0: torch.Tensor [B, 3, H, W] or [B, 1, H, W]
    return: torch.Tensor [B, 1, H, W]  Sobel edge magnitude
    """
    # 如果图像范围在 [-1,1]，先归一化到 [0,1]
    x = (pred_x0 + 1) / 2 if pred_x0.min() < 0 else pred_x0
    x = x.clamp(0, 1)
    
    # 转灰度（Sobel 通常在灰度上做）
    if x.shape[1] == 3:
        gray = 0.2989 * x[:, 0:1, :, :] + 0.5870 * x[:, 1:2, :, :] + 0.1140 * x[:, 2:3, :, :]
    else:
        gray = x

    # Sobel 卷积核
    sobel_x = torch.tensor([[[-1, 0, 1],
                             [-2, 0, 2],
                             [-1, 0, 1]]], dtype=gray.dtype, device=gray.device)
    sobel_y = torch.tensor([[[-1, -2, -1],
                             [ 0,  0,  0],
                             [ 1,  2,  1]]], dtype=gray.dtype, device=gray.device)
    sobel_x = sobel_x.unsqueeze(0)  # [1,1,3,3]
    sobel_y = sobel_y.unsqueeze(0)

    # 计算梯度
    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)

    # 梯度幅值（边缘强度）
    edges = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)

    # 归一化到 [0,1]
    edges = edges / edges.amax(dim=[2,3], keepdim=True).clamp(min=1e-8)

    return edges

def compute_scharr_edges_cuda(pred_x0: torch.Tensor):
    """
    pred_x0: torch.Tensor [B, C, H, W]  潜在空间 latent
             通道数 C 可以是任意，数值通常不在 [-1,1]，但可归一化
    return: torch.Tensor [B, 1, H, W]  Scharr edge magnitude (0~1)
    """
    # === 1. 归一化到 [0,1] ===
    x_min = pred_x0.amin(dim=(1,2,3), keepdim=True)
    x_max = pred_x0.amax(dim=(1,2,3), keepdim=True)
    x = (pred_x0 - x_min) / (x_max - x_min + 1e-8)

    # === 2. 融合通道（latent 不一定是 3 通道，可直接均值）===
    if x.shape[1] > 1:
        gray = x.mean(dim=1, keepdim=True)  # [B,1,H,W]
    else:
        gray = x  # [B,1,H,W]

    # === 3. Scharr 卷积核 ===
    scharr_x = torch.tensor([[[-3, 0, 3],
                              [-10, 0, 10],
                              [ -3, 0, 3]]], dtype=gray.dtype, device=gray.device).unsqueeze(0)  # [1,1,3,3]
    scharr_y = torch.tensor([[[-3, -10, -3],
                              [ 0,   0,  0],
                              [ 3,  10,  3]]], dtype=gray.dtype, device=gray.device).unsqueeze(0)

    # === 4. 计算梯度 ===
    grad_x = F.conv2d(gray, scharr_x, padding=1)
    grad_y = F.conv2d(gray, scharr_y, padding=1)

    # === 5. 边缘强度 ===
    edges = torch.sqrt(grad_x**2 + grad_y**2 + 1e-8)
    edges = edges / edges.amax(dim=[2,3], keepdim=True).clamp(min=1e-8)

    return edges  # [B,1,H,W]

def compute_w(t, k=40.0, beta=0.8, T=1000.0):
    """
    Compute w(t) = 1 / (1 + exp(k(t/T - beta)))
    """
    t = float(t)
    w = 1.0 / (1.0 + torch.exp(torch.tensor(k * (t / T - beta))))
    return w

def main(args):
    args.train_batch_size = 12
    args.resolution = 256
    args.checkpointing_steps = 10000   #10000
    # args.validation_steps = 5000       #1000
    args.output_dir = "./brushnet/logs/Polyp_brushnet_attn_contra_neg_masked_edge_1-24"
    args.train_data_dir = "/home/linhai/muworld/datas/polyp/TrainDataset-PVT/"
    # args.resume_from_checkpoint = "brushnet/logs/Polyp_brushnet_attn_contra_neg_masked_edge_3/checkpoint-150000"
    is_mid_attn = True
    weight_beta = 0.9
    weight_dict = {
        "weight_1": 1.0,
        "weight_2": 0.1,
        "weight_3": 0.1,
    }
    args.pretrained_model_name_or_path = "/home/linhai/.cache/huggingface/hub/models--runwayml--stable-diffusion-v1-5/snapshots/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/"

    logging_dir = Path(args.output_dir, args.logging_dir)

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer",
        revision=args.revision,
        use_fast=False,
    )

    # Load scheduler and models
    noise_scheduler = DDPMScheduler.from_pretrained(args.pretrained_model_name_or_path, subfolder="scheduler")
    text_encoder = CLIPTextModel.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="text_encoder", revision=args.revision, variant=args.variant
    )
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="vae", revision=args.revision, variant=args.variant
    )
    unet = UNet2DConditionModelCustom.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="unet", is_mid_attn=is_mid_attn, 
    )  

    if args.brushnet_model_name_or_path:
        logger.info("Loading existing brushnet weights")
        brushnet = BrushNetModelCustom.from_pretrained(args.brushnet_model_name_or_path)
    else:
        logger.info("Initializing brushnet weights from unet")
        brushnet = BrushNetModelCustom.from_unet(unet, conditioning_channels=1)

    # Taken from [Sayak Paul's Diffusers PR #6511](https://github.com/huggingface/diffusers/pull/6511/files)
    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):

        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                i = len(weights) - 1

                while len(weights) > 0:
                    weights.pop()
                    model = models[i]

                    # 保存 brushnet
                    if isinstance(model, BrushNetModelCustom):
                        sub_dir = "brushnet"
                        print(f"--> Saving BrushNet to {os.path.join(output_dir, sub_dir)}")
                        # model_to_save = accelerator.unwrap_model(model)
                        # model_to_save.save_pretrained(os.path.join(output_dir, sub_dir))
                        model.save_pretrained(os.path.join(output_dir, sub_dir))
                        
                    elif isinstance(model, UNet2DConditionModelCustom):
                        sub_dir = "unet"
                        print(f"--> Saving UNet to {os.path.join(output_dir, sub_dir)}")
                        # model_to_save = accelerator.unwrap_model(model)
                        # model_to_save.save_pretrained(os.path.join(output_dir, sub_dir))
                        model.save_pretrained(os.path.join(output_dir, sub_dir))
                    else:
                        print("--> Skipped (not brushnet or unet)")
                    i -= 1

        def load_model_hook(models, input_dir):
            while len(models) > 0:
                model = models.pop()

                # 加载 brushnet
                if isinstance(model, BrushNetModelCustom):
                    load_model = BrushNetModelCustom.from_pretrained(input_dir, subfolder="brushnet")
                    model.register_to_config(**load_model.config)
                    model.load_state_dict(load_model.state_dict())
                    del load_model
                    
                elif isinstance(model, UNet2DConditionModelCustom):
                    load_model = UNet2DConditionModelCustom.from_pretrained(
                        input_dir, subfolder="unet", is_mid_attn=is_mid_attn
                    )
                    model.register_to_config(**load_model.config)
                    model.load_state_dict(load_model.state_dict())
                    del load_model

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

    vae.requires_grad_(False)
    unet.requires_grad_(False)
    text_encoder.requires_grad_(False)
    brushnet.train()
    
    # 单独解冻 mid_attn
    if is_mid_attn and hasattr(unet, "mid_res_attention"):
        for p in unet.mid_res_attention.parameters():
            p.requires_grad = True

    if args.enable_xformers_memory_efficient_attention:
        if is_xformers_available():
            import xformers
            xformers_version = version.parse(xformers.__version__)
            if xformers_version == version.parse("0.0.16"):
                logger.warn(
                    "xFormers 0.0.16 cannot be used for training in some GPUs. If you observe problems during training, please update xFormers to at least 0.0.17. See https://huggingface.co/docs/diffusers/main/en/optimization/xformers for more details."
                )
            unet.enable_xformers_memory_efficient_attention()
            brushnet.enable_xformers_memory_efficient_attention()
        else:
            raise ValueError("xformers is not available. Make sure it is installed correctly")

    if args.gradient_checkpointing:
        brushnet.enable_gradient_checkpointing()
        unet.enable_gradient_checkpointing()

    # Check that all trainable models are in full precision
    low_precision_error_string = (
        " Please make sure to always have all model weights in full float32 precision when starting training - even if"
        " doing mixed precision training, copy of the weights should still be float32."
    )

    if unwrap_model(brushnet).dtype != torch.float32:
        raise ValueError(
            f"BrushNet loaded as datatype {unwrap_model(brushnet).dtype}. {low_precision_error_string}"
        )

    optimizer_class = torch.optim.AdamW

    params = [brushnet.parameters()]

    if is_mid_attn:
        params.append(unet.mid_res_attention.parameters())
    params_to_optimize = itertools.chain(*params)
    
    optimizer = optimizer_class(
        params_to_optimize,
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.adam_weight_decay,
        eps=args.adam_epsilon,
    )

    # train_dataset = make_train_dataset(args, tokenizer, accelerator)

    # train_dataloader = torch.utils.data.DataLoader(
    #     train_dataset,
    #     shuffle=True,
    #     collate_fn=collate_fn,
    #     batch_size=args.train_batch_size,
    #     num_workers=args.dataloader_num_workers,
    # )
    train_dataset = ImageMaskFoldersDataset(
        image_dirs=[os.path.join(args.train_data_dir, "images"),
                ],
        mask_dirs=[os.path.join(args.train_data_dir, "masks"),
                ],
    )
    train_dataset_len= 10000*len(os.listdir(args.train_data_dir))
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=False,
        collate_fn=MyWebDataset(resolution = args.resolution, tokenizer=tokenizer,random_mask=args.random_mask),
        batch_size=args.train_batch_size,
        num_workers=args.dataloader_num_workers,
    )
    train_dataloader_len=train_dataset_len//args.train_batch_size


    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(train_dataloader_len / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    # Prepare everything with our `accelerator`.
    unet, brushnet, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        unet, brushnet, optimizer, train_dataloader, lr_scheduler
    )

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Move vae, unet and text_encoder to device and cast to weight_dtype
    vae.to(accelerator.device, dtype=weight_dtype)
    unet.to(accelerator.device, dtype=weight_dtype)
    text_encoder.to(accelerator.device, dtype=weight_dtype)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(train_dataloader_len / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))

        # tensorboard cannot handle list types for config
        tracker_config.pop("validation_prompt")
        tracker_config.pop("validation_image")
        tracker_config.pop("validation_mask")
        tracker_config.pop("random_mask")

        accelerator.init_trackers(args.tracker_project_name, config=tracker_config)

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {train_dataset_len}")
    logger.info(f"  Num batches each epoch = {train_dataloader_len}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming from checkpoint {path}")
            accelerator.load_state(os.path.join(args.output_dir, path),map_location="cpu")
            global_step = int(path.split("-")[1])

            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
    else:
        initial_global_step = 0

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    image_logs = None
    for epoch in range(first_epoch, args.num_train_epochs):
        # if epoch >= start_contrastive_epoch:
        #     vector_list = []
        #     with torch.no_grad():
        #         for batch in train_dataloader:
        #             # Convert images to latent space
        #             latents = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample()
        #             latents = latents * vae.config.scaling_factor
        #             masks = torch.nn.functional.interpolate(
        #                 batch["masks"], 
        #                 size=(
        #                     latents.shape[-2], 
        #                     latents.shape[-1]
        #                 ),
        #                 mode="nearest",
        #             )

        #             # Sample noise that we'll add to the latents
        #             bsz = latents.shape[0]
        #             # Sample a random timestep for each image
        #             t_1 = torch.full((bsz,), 1, device=latents.device)
        #             t_1 = t_1.long()

        #             # Add noise to the latents according to the noise magnitude at each timestep
        #             # (this is the forward diffusion process)
        #             noisy_ = noise_scheduler.add_noise(latents, torch.randn_like(latents), t_1)
        #             _ , mid_residual_feature_ = brushnet(
        #                 noisy_,
        #                 timesteps_plus1,
        #                 encoder_hidden_states=encoder_hidden_states,
        #                 brushnet_cond=masks,
        #                 return_dict=True,
        #             )
        #             vector_list.append((batch["name"], mid_residual_feature_.detach()))
        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(brushnet):
                # Convert images to latent space
                latents = vae.encode(batch["pixel_values"].to(dtype=weight_dtype)).latent_dist.sample()
                latents = latents * vae.config.scaling_factor
                cond_flags = (batch["masks"].sum(dim=[1,2,3]) != 0)

                masks = torch.nn.functional.interpolate(
                    batch["masks"], 
                    size=(
                        latents.shape[-2], 
                        latents.shape[-1]
                    ),
                    mode="nearest",
                )

                # conditioning_latents=torch.concat([conditioning_latents,masks],1)
                conditioning_latents=masks

                # Sample noise that we'll add to the latents
                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                # Sample a random timestep for each image
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device)
                timesteps = timesteps.long()

                # Add noise to the latents according to the noise magnitude at each timestep
                # (this is the forward diffusion process)
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # Get the text embedding for conditioning
                encoder_hidden_states = text_encoder(batch["input_ids"], return_dict=False)[0]

                brushnet_output, mid_residual_feature = brushnet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    brushnet_cond=conditioning_latents,
                    return_dict=True,
                )
                up_block_res_samples = brushnet_output.up_block_res_samples
                down_block_res_samples = brushnet_output.down_block_res_samples
                mid_block_res_sample = brushnet_output.mid_block_res_sample
                edge = brushnet_output.edge
                
                sobel_edges = batch["masked_sobel_edges"].to(dtype=weight_dtype)

                if weight_dict["weight_2"] > 0:
                    sobel_edges_down = F.interpolate(
                        sobel_edges, 
                        scale_factor=1/8, 
                        mode="bilinear",
                        align_corners=False,
                    )  # [B,1,H/8,W/8]

                # Predict the noise residual
                model_pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=encoder_hidden_states,
                    down_block_add_samples=[
                        sample.to(dtype=weight_dtype) for sample in down_block_res_samples
                    ],
                    mid_block_add_sample=mid_block_res_sample.to(dtype=weight_dtype),
                    up_block_add_samples=[
                        sample.to(dtype=weight_dtype) for sample in up_block_res_samples
                    ],
                    return_dict=False,
                )[0]

                logs = {}
                # Get the target for loss depending on the prediction type
                if noise_scheduler.config.prediction_type == "epsilon":
                    target = noise
                elif noise_scheduler.config.prediction_type == "v_prediction":
                    target = noise_scheduler.get_velocity(latents, noise, timesteps)
                else:
                    raise ValueError(f"Unknown prediction type {noise_scheduler.config.prediction_type}")
                loss_1 = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
                loss = weight_dict["weight_1"] * loss_1
                logs.update({"loss_1": loss_1.detach().item()})
                if weight_dict["weight_2"] > 0:
                    loss_2 = F.mse_loss(edge.float(), sobel_edges_down.float(), reduction="mean")
                    wt = compute_w(t=timesteps[0].item(), beta=weight_beta)
                    loss = loss + wt * weight_dict["weight_2"] * loss_2
                    logs.update({"loss_2": loss_2.detach().item()})
                if weight_dict["weight_3"] > 0:
                    with torch.no_grad():
                        noisy_latents_plus1 = noise_scheduler.add_noise(latents, torch.randn_like(latents), timesteps)
                        _ , mid_residual_feature_plus1 = brushnet(
                            noisy_latents_plus1,
                            timesteps,
                            encoder_hidden_states=encoder_hidden_states,
                            brushnet_cond=conditioning_latents,
                            return_dict=True,
                        )
                    loss_4 = self_contrastive_loss(mid_residual_feature, pos_embeddings=mid_residual_feature_plus1.detach())
                    # loss_4 = self_contrastive_loss(mid_residual_feature, masks=conditioning_latents)
                    wt = compute_w(t=timesteps[0].item(), beta=weight_beta)
                    loss = loss + weight_dict["weight_3"] * wt * loss_4
                    logs.update({"loss_3": loss_4.detach().item()})

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    params_to_clip = brushnet.parameters()
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=args.set_grads_to_none)

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                if accelerator.is_main_process:
                    if global_step % args.checkpointing_steps == 0:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

            logs.update({"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]})
            progress_bar.set_postfix(**logs)
            accelerator.log(logs, step=global_step)

            if global_step >= args.max_train_steps:
                break

    # Create the pipeline using using the trained modules and save it.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print("Creating pipeline and saving model._____________________________________________")
        brushnet = unwrap_model(brushnet)
        brushnet.save_pretrained(args.output_dir)
        if is_mid_attn and hasattr(unet, "mid_attn"):
            unet_mid_attn = unwrap_model(unet).mid_attn
            torch.save(unet_mid_attn.state_dict(), os.path.join(args.output_dir, "unet_mid_attn.pth"))

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
