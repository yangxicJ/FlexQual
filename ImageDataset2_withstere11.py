#修改文本描述的
import os
import torch
import functools
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from tqdm import tqdm

IMG_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif']

ImageFile.LOAD_TRUNCATED_IMAGES = True
def has_file_allowed_extension(filename, extensions):
    """Checks if a file is an allowed extension.
    Args:
        filename (string): path to a file
        extensions (iterable of strings): extensions to consider (lowercase)
    Returns:
        bool: True if the filename ends with one of given extensions
    """
    filename_lower = filename.lower()
    return any(filename_lower.endswith(ext) for ext in extensions)


def image_loader(image_name):
    if has_file_allowed_extension(image_name, IMG_EXTENSIONS):
        I = Image.open(image_name)
    return I.convert('RGB')
'''
def image_loader(image_name):
    print(f"[DEBUG] 尝试加载: {image_name}")

    if not has_file_allowed_extension(image_name, IMG_EXTENSIONS):
        print(f"[ERROR] 文件扩展名不在允许范围内: {image_name}")
        raise ValueError(f"Invalid extension: {image_name}")

    try:
        I = Image.open(image_name)
        print(f"[DEBUG] 成功打开: {image_name}, 模式: {I.mode}, 大小: {I.size}")
    except Exception as e:
        print(f"[ERROR] 打开图像失败: {image_name}, 错误信息: {e}")
        raise

    try:
        I_rgb = I.convert('RGB')
        return I_rgb
    except Exception as e:
        print(f"[ERROR] 转换为RGB失败: {image_name}, 错误信息: {e}")
        raise
'''

def get_default_img_loader():
    return functools.partial(image_loader)


def _to_path_prefix(value):
    """Normalize a CSV image id/path before appending view suffixes."""
    if pd.isna(value):
        raise ValueError("image path/id is empty")
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()
# ImageDataset2_withstere.py  顶层
import torch
import torch.nn.functional as F

def _pad_to(t: torch.Tensor, H: int, W: int, value: float = 0.0):#1023
    _, h, w = t.shape
    return F.pad(t, (0, W - w, 0, H - h), value=value)

def _make_mask_like(t: torch.Tensor):#1023
    _, h, w = t.shape
    return torch.ones((1, h, w), dtype=torch.float32)

def stereo_collate_pad(batch):
    """
    batch: List[dict]，每个样本里至少包含：
      'L': [3,h,w], 'R': [3,h,w], 'mos': float
      还可能有 'bright_type','resolution_type/2/3','valid' 等
    将同一批次里的 L/R 全部 pad 到相同 (H_max, W_max)，并返回 mask。
    """
    # 本批次的目标 H/W（取所有 L/R 的最大值）
    H_max = 0
    W_max = 0
    for sample in batch:
        for k in ('L', 'R'):
            H_max = max(H_max, sample[k].shape[1])
            W_max = max(W_max, sample[k].shape[2])

    # （可选）若你用 ViT/CLIP 的 patchify，最好 pad 到 patch_size 的倍数：
    PATCH = 32  # ViT-B/32 通常是 32；若是别的 backbone 自己改
    H_max = ((H_max + PATCH - 1) // PATCH) * PATCH
    W_max = ((W_max + PATCH - 1) // PATCH) * PATCH

    Ls, Rs, mLs, mRs = [], [], [], []
    mos_list, dist_list, sc1_list, sc2_list, sc3_list, valid_list = [], [], [], [], [], []
    srtd_list = []
    image_id_list = []
    var_type_list = []

    for s in batch:
        L, R = s['L'], s['R']
        mL, mR = _make_mask_like(L), _make_mask_like(R)

        Ls.append(_pad_to(L, H_max, W_max))
        Rs.append(_pad_to(R, H_max, W_max))
        mLs.append(_pad_to(mL, H_max, W_max))
        mRs.append(_pad_to(mR, H_max, W_max))

        mos_list.append(float(s['mos']))
        if 'image_id' in s:
            image_id_list.append(s['image_id'])
        if 'srtd' in s: srtd_list.append(float(s['srtd']))
        if 'var_type' in s:
            var_type_list.append(s['var_type'])
        elif 'var' in s:
            var_type_list.append(s['var'])

        if 'bright_type' in s:   dist_list.append(s['bright_type'])
        if 'resolution_type' in s: sc1_list.append(s['resolution_type'])
        if 'stereofeel_type' in s: sc2_list.append(s['stereofeel_type'])
        if 'visualrange_type' in s: sc3_list.append(s['visualrange_type'])
        if 'valid' in s:       valid_list.append(s['valid'])

    batch_out = {
        'L': torch.stack(Ls, 0),          # [B,3,H_max,W_max]
        'R': torch.stack(Rs, 0),          # [B,3,H_max,W_max]
        'mask_L': torch.stack(mLs, 0),    # [B,1,H_max,W_max]
        'mask_R': torch.stack(mRs, 0),    # [B,1,H_max,W_max]
        'mos': torch.tensor(mos_list, dtype=torch.float32),
    }
    if srtd_list: batch_out['srtd'] = torch.tensor(srtd_list, dtype=torch.float32)
    if image_id_list: batch_out['image_id'] = image_id_list
    if var_type_list:
        batch_out['var_type'] = var_type_list
        batch_out['var'] = var_type_list

    if dist_list: batch_out['bright_type'] = dist_list
    if sc1_list:  batch_out['resolution_type'] = sc1_list
    if sc2_list:  batch_out['stereofeel_type'] = sc2_list
    if sc3_list:  batch_out['visualrange_type'] = sc3_list
    if valid_list:batch_out['valid'] = valid_list

    return batch_out

class ImageDataset2(Dataset):
    def __init__(self, csv_file,
                 img_dir,
                 preprocess,
                 num_patch,
                 test,
                 get_loader=get_default_img_loader):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            img_dir (string): Directory of the images.
            transform (callable, optional): transform to be applied on a sample.
        """
        self.data = pd.read_csv(csv_file, sep='\t', header=None)
        print('%d csv data successfully loaded!' % self.__len__())
        self.img_dir = img_dir
        self.loader = get_loader()
        self.preprocess = preprocess
        self.num_patch = num_patch
        self.test = test

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            samples: a Tensor that represents a video segment.
        """
        image_name = os.path.join(self.img_dir, self.data.iloc[index, 0])
        I = self.loader(image_name)
        I = self.preprocess(I)
        I = I.unsqueeze(0)
        n_channels = 3
        kernel_h = 224
        kernel_w = 224
        if (I.size(2) >= 1024) | (I.size(3) >= 1024):
            step = 48
        else:
            step = 32
        patches = I.unfold(2, kernel_h, step).unfold(3, kernel_w, step).permute(0, 2, 3, 1, 4, 5).reshape(-1,
                                                                                                          n_channels,
                                                                                                          kernel_h,
                                                                                                          kernel_w)

        assert patches.size(0) >= self.num_patch
        #self.num_patch = np.minimum(patches.size(0), self.num_patch)
        if self.test:
            sel_step = patches.size(0) // self.num_patch
            sel = torch.zeros(self.num_patch)
            for i in range(self.num_patch):
                sel[i] = sel_step * i
            sel = sel.long()
        else:
            sel = torch.randint(low=0, high=patches.size(0), size=(self.num_patch, ))
        patches = patches[sel, ...]
        mos = self.data.iloc[index, 1]

        dist_type = self.data.iloc[index, 2]
        resolution_type = self.data.iloc[index, 3]
        stereofeel_type = self.data.iloc[index, 4]
        visualrange_type = self.data.iloc[index, 5]
        stereo_mos = self.data.iloc[index, 6]

        if stereofeel_type == 'invalid':
            valid = 1
        elif visualrange_type == 'invalid':
            valid = 2
        else:
            valid = 3

        sample = {'I': patches, 'mos': float(mos), 'dist_type': dist_type, 'resolution_type': resolution_type,
                  'stereofeel_type':stereofeel_type, 'visualrange_type':visualrange_type, 'mos':float(stereo_mos),'valid':valid}

        return sample

    def __len__(self):
        return len(self.data.index)
        
class ImageDataset_Stereo(Dataset):#1020
    def __init__(self, csv_file, img_dir, preprocess, test=False, get_loader=get_default_img_loader):
        # self.data = pd.read_csv(csv_file, sep='\t', header=None)
        self.data = pd.read_csv(csv_file, sep=r'\s+', header=None, engine='python')
        print(f"{len(self.data)} csv data successfully loaded!")
        self.img_dir = img_dir
        self.loader = get_loader()
        self.preprocess = preprocess
        self.test = test

    def __getitem__(self, index):
        # 读取图像文件名
        img_rel_path = _to_path_prefix(self.data.iloc[index, 0])        # e.g. "data/301_0.png"
        base_name = os.path.splitext(img_rel_path)[0]  # -> "data/301_0"
        left_path = os.path.join(self.img_dir, base_name + "_left.png")
        right_path = os.path.join(self.img_dir, base_name + "_right.png")

        # 读取并预处理左右图像
        IL = self.preprocess(self.loader(left_path))
        IR = self.preprocess(self.loader(right_path))

        # 提取标签
        mos = float(self.data.iloc[index, 1])
        bright_type = self.data.iloc[index, 2]
        resolution, stereofeel, visualrange = self.data.iloc[index, 3:6]

        # 有效标签判断（保持原逻辑）
        if stereofeel == 'invalid':
            valid = 1
        elif visualrange == 'invalid':
            valid = 2
        else:
            valid = 3

        sample = {
            'L': IL, 'R': IR, 'mos': mos,
            'image_id': img_rel_path,
            'bright_type': bright_type,
            'resolution_type': resolution, 'stereofeel_type': stereofeel, 'visualrange_type': visualrange,
            'valid': valid
        }
        return sample

    def __len__(self):
        return len(self.data.index)

class ImageDataset_Sterep(Dataset):
    def __init__(self, csv_file, img_dir, preprocess, test=False, get_loader=None):
        # 保持变量名与原代码一致
        self.data = pd.read_csv(csv_file, sep=r'\s+', header=None, engine='python')
        print(f"{len(self.data)} csv data successfully loaded!")
        self.img_dir = img_dir
        
        # 兼容原代码的 get_loader 逻辑
        if get_loader is None:
            from PIL import Image
            self.loader = lambda x: Image.open(x).convert('RGB')
        else:
            self.loader = get_loader()
            
        self.preprocess = preprocess
        self.test = test

    def __getitem__(self, index):
        # 读取图像文件名 - 变量名完全保持原样
        img_rel_path = _to_path_prefix(self.data.iloc[index, 0])        # e.g. "content1-resize/1_1"
        
        # 修改点：不再使用 splitext，直接拼接 L.bmp 和 R.bmp
        left_path = os.path.join(self.img_dir, img_rel_path + "L.bmp")
        right_path = os.path.join(self.img_dir, img_rel_path + "R.bmp")

        # 读取并预处理左右图像 - 变量名完全保持原样
        IL = self.preprocess(self.loader(left_path))
        IR = self.preprocess(self.loader(right_path))

        # 提取标签 - 变量名完全保持原样
        mos = float(self.data.iloc[index, 1])
        bright_type = self.data.iloc[index, 2]
        resolution, stereofeel, visualrange = self.data.iloc[index, 3:6]

        # 有效标签判断（保持原逻辑完全一致）
        if stereofeel == 'invalid':
            valid = 1
        elif visualrange == 'invalid':
            valid = 2
        else:
            valid = 3

        sample = {
            'L': IL, 'R': IR, 'mos': mos,
            'image_id': img_rel_path,
            'bright_type': bright_type,
            'resolution_type': resolution, 'stereofeel_type': stereofeel, 'visualrange_type': visualrange,
            'valid': valid
        }
        return sample

    def __len__(self):
        return len(self.data.index)

class ImageDataset_Sterexing(Dataset):
    def __init__(self, csv_file, img_dir, preprocess, test=False, get_loader=None):
        # 保持变量名与原代码一致
        self.data = pd.read_csv(csv_file, sep=r'\s+', header=None, engine='python')
        print(f"{len(self.data)} csv data successfully loaded!")
        self.img_dir = img_dir
        
        # 兼容原代码的 get_loader 逻辑
        if get_loader is None:
            from PIL import Image
            self.loader = lambda x: Image.open(x).convert('RGB')
        else:
            self.loader = get_loader()
            
        self.preprocess = preprocess
        self.test = test

    def __getitem__(self, index):
        # 读取图像文件名 - 变量名完全保持原样
        img_rel_path = _to_path_prefix(self.data.iloc[index, 0])        # e.g. "content1-resize/1_1"
        
        # 修改点：不再使用 splitext，直接拼接 L.bmp 和 R.bmp
        left_path = os.path.join(self.img_dir, img_rel_path + "_left.bmp")
        right_path = os.path.join(self.img_dir, img_rel_path + "_right.bmp")


        # 读取并预处理左右图像 - 变量名完全保持原样
        IL = self.preprocess(self.loader(left_path))
        IR = self.preprocess(self.loader(right_path))

        # 提取标签 - 变量名完全保持原样
        mos = float(self.data.iloc[index, 1])
        bright_type = self.data.iloc[index, 2]
        resolution, stereofeel, visualrange = self.data.iloc[index, 3:6]

        # 有效标签判断（保持原逻辑完全一致）
        if stereofeel == 'invalid':
            valid = 1
        elif visualrange == 'invalid':
            valid = 2
        else:
            valid = 3

        sample = {
            'L': IL, 'R': IR, 'mos': mos,
            'image_id': img_rel_path,
            'bright_type': bright_type,
            'resolution_type': resolution, 'stereofeel_type': stereofeel, 'visualrange_type': visualrange,
            'valid': valid
        }
        return sample

    def __len__(self):
        return len(self.data.index)        

class ImageDataset_Sterepsf(Dataset):
    def __init__(self, csv_file, img_dir, preprocess, test=False, get_loader=None):
        # sep='\s+' 兼容空格或制表符分隔
        self.data = pd.read_csv(csv_file, sep=r'\s+', header=None, engine='python')
        print(f"{len(self.data)} samples successfully loaded from {csv_file}!")
        
        self.img_dir = img_dir
        
        if get_loader is None:
            from PIL import Image
            self.loader = lambda x: Image.open(x).convert('RGB')
        else:
            self.loader = get_loader()
        self.preprocess = preprocess
        self.test = test

    def __getitem__(self, index):
        # 第一列：图片名/路径前缀
        img_name = str(self.data.iloc[index, 0])
        
        left_path = os.path.join(self.img_dir, img_name + "L.bmp")
        right_path = os.path.join(self.img_dir, img_name + "R.bmp")

        # 加载并预处理图像
        IL = self.preprocess(self.loader(left_path))
        IR = self.preprocess(self.loader(right_path))

        mos = float(self.data.iloc[index, 1])
        srtd = float(self.data.iloc[index, 2])
        var_type = self.data.iloc[index, 3] if self.data.shape[1] > 3 else None

        # 返回值只包含最核心的四个数据
        sample = {
            'L': IL, 
            'R': IR, 
            'mos': torch.tensor(mos, dtype=torch.float32),
            'srtd': torch.tensor(srtd, dtype=torch.float32),
            # 'var': var_type
        }
        if var_type is not None:
            sample['var_type'] = var_type
            sample['var'] = var_type
        return sample

    def __len__(self):
        return len(self.data.index)

class ImageDataset_qonly(Dataset):
    def __init__(self, csv_file,
                 img_dir,
                 preprocess,
                 num_patch,
                 set,
                 test,
                 get_loader=get_default_img_loader):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            img_dir (string): Directory of the images.
            transform (callable, optional): transform to be applied on a sample.
        """
        if csv_file[-3:] == 'txt':
            data = pd.read_csv(csv_file, sep='\t', header=None)
            self.data = data
        else:
            data = pd.read_csv(csv_file, header=0)
            self.data = data[data.split==set]
        print('%d csv data successfully loaded!' % self.__len__())
        self.img_dir = img_dir
        self.loader = get_loader()
        self.preprocess = preprocess
        self.num_patch = num_patch
        self.test = test

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            samples: a Tensor that represents a video segment.
        """
        image_name = os.path.join(self.img_dir, self.data.iloc[index, 0])
        I = self.loader(image_name)
        I = self.preprocess(I)
        I = I.unsqueeze(0)
        n_channels = 3
        kernel_h = 224
        kernel_w = 224
        if (I.size(2) >= 1024) | (I.size(3) >= 1024):
            step = 48
        else:
            step = 32
        patches = I.unfold(2, kernel_h, step).unfold(3, kernel_w, step).permute(0, 2, 3, 1, 4, 5).reshape(-1,
                                                                                                          n_channels,
                                                                                                          kernel_h,
                                                                                                          kernel_w)

        assert patches.size(0) >= self.num_patch
        #self.num_patch = np.minimum(patches.size(0), self.num_patch)
        if self.test:
            sel_step = patches.size(0) // self.num_patch
            sel = torch.zeros(self.num_patch)
            for i in range(self.num_patch):
                sel[i] = sel_step * i
            sel = sel.long()
        else:
            sel = torch.randint(low=0, high=patches.size(0), size=(self.num_patch, ))
        patches = patches[sel, ...]
        mos = self.data.iloc[index, 1]


        sample = {'I': patches, 'mos': float(mos)}

        return sample

    def __len__(self):
        return len(self.data.index)

class ImageDataset2_single_detail(Dataset):
    def __init__(self, csv_file,
                 img_dir,
                 preprocess,
                 test,
                 datas=1,                      # ✅新增：由 train() 传进来
                 get_loader=get_default_img_loader):

        # self.data = pd.read_csv(csv_file, sep='\t', header=None)

        self.data = pd.read_csv(csv_file, sep=r'\s+', header=None, engine='python')
        print('%d csv data successfully loaded!' % len(self.data))
        self.img_dir = img_dir
        self.loader = get_loader()
        self.preprocess = preprocess
        self.test = test

        self.datas = datas
        self.folder_map = {
            1: "datadiff/", # diff is better
            2: "datass/",
            3: "datadepth/",
        }

    def _rewrite_rel_path(self, rel_path: str) -> str:
        # 统一分隔符，避免 csv 里混入反斜杠
        rel_path = rel_path.replace("\\", "/")

        if self.datas in self.folder_map:
            target = self.folder_map[self.datas]
            # 只替换开头的 "data/"
            if rel_path.startswith("data/"):
                rel_path = target + rel_path[len("data/"):]
        return rel_path

    def __getitem__(self, index):
        # ---- 1. 读取并修正图片路径 ----
        rel_path = self.data.iloc[index, 0]  # e.g. "data/301_0.png"
        rel_path = self._rewrite_rel_path(rel_path)
        image_name = os.path.join(self.img_dir, rel_path)

        # ---- 2. 加载 & 预处理整张图 ----
        I = self.loader(image_name)   # PIL.Image
        I = self.preprocess(I)        # Tensor: [3, H, W]

        # ---- 3. 读取 MOS 和 4 个细节标签 ----
        mos = float(self.data.iloc[index, 1])
        bright_type      = self.data.iloc[index, 2]
        resolution_type  = self.data.iloc[index, 3]
        stereofeel_type  = self.data.iloc[index, 4]
        visualrange_type = self.data.iloc[index, 5]
        stereo_mos = float(self.data.iloc[index, 6])
        

        valid = 3
        return {
            'I': I,
            'mos': mos,
            'stereo_mos': stereo_mos,
            'bright_type': bright_type,
            'resolution_type': resolution_type,
            'stereofeel_type': stereofeel_type,
            'visualrange_type': visualrange_type,
            'valid': valid,
        }

    def __len__(self):
            return len(self.data.index)

class ImageDataset_Joint(Dataset):
    def __init__(self, csv_file, img_dir, preprocess, test, datas=1):
        self.data = pd.read_csv(csv_file, sep=r'\s+', header=None, engine='python')
        self.img_dir = img_dir
        self.preprocess = preprocess
        self.test = test
        self.datas = datas
        self.folder_map = {1: "datadiff/", 2: "datass/", 3: "datadepth/"}

    def __getitem__(self, index):
        # 1. 视差图路径 (例如: data/301_0.png -> datadiff/301_0.png)
        rel_path = self.data.iloc[index, 0]
        base_name = os.path.splitext(rel_path)[0]
        
        disp_rel_path = rel_path.replace("\\", "/")
        if self.datas in self.folder_map:
            if disp_rel_path.startswith("data/"):
                disp_rel_path = self.folder_map[self.datas] + disp_rel_path[len("data/"):]
        disp_path = os.path.join(self.img_dir, disp_rel_path)

        left_path = os.path.join(self.img_dir, base_name + "_left.png")
        right_path = os.path.join(self.img_dir, base_name + "_right.png")

        # 3. 读取图像并预处理
        I_disp = self.preprocess(image_loader(disp_path))
        I_L = self.preprocess(image_loader(left_path))
        I_R = self.preprocess(image_loader(right_path))

        mos = float(self.data.iloc[index, 1])
        stereo_mos = float(self.data.iloc[index, 6])

        return {
            'L': I_L, 'R': I_R, 'Disp': I_disp,
            'mos': mos, 'stereo_mos': stereo_mos
        }

    def __len__(self):
        return len(self.data.index)

class ImageDataset_Joint_Dynamic(Dataset):
    def __init__(self, csv_file, img_dir, preprocess, test=False):
        # 读取 CSV，兼容空格或制表符
        self.data = pd.read_csv(csv_file, sep=r'\s+', header=None, engine='python')
        print(f"{len(self.data)} samples successfully loaded from {csv_file}!")
        self.img_dir = img_dir
        self.preprocess = preprocess
        self.test = test

    def __getitem__(self, index):
        # 1. 获取 CSV 第一列的图片标识 (e.g. "content2-resize/2_30")
        img_name = str(self.data.iloc[index, 0])
        
        # 2. 拼接左右视图的绝对路径
        left_path = os.path.join(self.img_dir, img_name + "L.bmp")
        right_path = os.path.join(self.img_dir, img_name + "R.bmp")

        # 3. 动态生成视差图 (使用 OpenCV)
        left_gray = cv2.imread(left_path, cv2.IMREAD_GRAYSCALE)
        right_gray = cv2.imread(right_path, cv2.IMREAD_GRAYSCALE)

        if left_gray is None or right_gray is None:
            raise FileNotFoundError(f"找不到图像，请检查路径: {left_path} 或 {right_path}")

        # 如果尺寸不一致，对齐尺寸
        if left_gray.shape != right_gray.shape:
            h, w = left_gray.shape[:2]
            right_gray = cv2.resize(right_gray, (w, h), interpolation=cv2.INTER_LINEAR)

        # 核心：计算视差
        disparity = cv2.absdiff(left_gray, right_gray)
        
        # 转为 PIL Image (要求 3 通道 RGB 送入 CLIP)
        diff_img = Image.fromarray(disparity).convert('RGB')
        
        # 4. 加载原始的左右视图
        IL_img = Image.open(left_path).convert('RGB')
        IR_img = Image.open(right_path).convert('RGB')

        # 5. 应用预处理 (Resize -> ToTensor -> Normalize -> Pad)
        if self.preprocess:
            I_disp = self.preprocess(diff_img)
            I_L = self.preprocess(IL_img)
            I_R = self.preprocess(IR_img)

        # 6. 读取标签
        # 根据你给的 CSV ("content2-resize/2_30 3.4167 0.8281")，一共 3 列
        mos = float(self.data.iloc[index, 1])
        srtd = float(self.data.iloc[index, 2])
        
        # 因为我们视差图分支也需要计算 Loss，如果没有专门为视差图打分，默认与原图质量分数一致
        stereo_mos = mos
        stereo_srtd = srtd

        return {
            'L': I_L,
            'R': I_R,
            'Disp': I_disp,
            'mos': torch.tensor(mos, dtype=torch.float32),
            'srtd': torch.tensor(srtd, dtype=torch.float32),
            'stereo_mos': torch.tensor(stereo_mos, dtype=torch.float32),
            'stereo_srtd': torch.tensor(stereo_srtd, dtype=torch.float32)
        }

    def __len__(self):
        return len(self.data.index)

def single_collate_pad(batch):

    """
    仿照 stereo_collate_pad 的思路：
    在一个 batch 内找最大 H、W，把所有图 pad 到同样大小，再 stack 成 [B,3,Hmax,Wmax]。

    batch: List[dict]，每个 dict 来自 ImageDataset2_single_detail.__getitem__
    """
    max_h = 0
    max_w = 0
    for sample in batch:
        _, h, w = sample['I'].shape
        if h > max_h:
            max_h = h
        if w > max_w:
            max_w = w

    imgs = []
    mos_list = []
    bright_list = []
    reso_list = []
    stereo_list = []
    vr_list = []
    valid_list = []
    stereo_mos_list = []

    for sample in batch:
        img = sample['I']
        _, h, w = img.shape
        pad_h = max_h - h
        pad_w = max_w - w
        if pad_h > 0 or pad_w > 0:
            # F.pad 的顺序是 (left, right, top, bottom)
            img = F.pad(img, (0, pad_w, 0, pad_h), value=0.0)

        imgs.append(img)
        mos_list.append(float(sample['mos']))
        bright_list.append(sample['bright_type'])
        reso_list.append(sample['resolution_type'])
        stereo_list.append(sample['stereofeel_type'])
        vr_list.append(sample['visualrange_type'])
        valid_list.append(int(sample['valid']))
        stereo_mos_list.append(float(sample['stereo_mos']))

    # 3. 堆成 batch tensor / list，和 train 里的用法对齐
    imgs = torch.stack(imgs, dim=0)                       # [B,3,max_h,max_w]
    mos = torch.tensor(mos_list, dtype=torch.float32)     # [B]
    stereo_mos = torch.tensor(stereo_mos_list, dtype=torch.float32) #0302
    valid = torch.tensor(valid_list, dtype=torch.long)    # [B]

    batch_out = {
        'I': imgs,
        'mos': mos,
        'stereo_mos': stereo_mos,
        'bright_type': bright_list,
        'resolution_type': reso_list,
        'stereofeel_type': stereo_list,
        'visualrange_type': vr_list,
        'valid': valid,
    }
    return batch_out

def joint_collate_pad(batch):
    max_h = 0
    max_w = 0
    
    # 1. 遍历寻找 Batch 内的最大尺寸
    for sample in batch:
        for key in ['L', 'R', 'Disp']:
            _, h, w = sample[key].shape
            if h > max_h: max_h = h
            if w > max_w: max_w = w

    PATCH_SIZE = 32
    max_h = ((max_h + PATCH_SIZE - 1) // PATCH_SIZE) * PATCH_SIZE
    max_w = ((max_w + PATCH_SIZE - 1) // PATCH_SIZE) * PATCH_SIZE

    ls, rs, ds = [], [], []
    mos_list, smos_list, srtd_list, ssrtd_list = [], [], [], []

    # 2. 图像 Padding 与标签收集
    for sample in batch:
        for key in ['L', 'R', 'Disp']:
            img = sample[key]
            _, h, w = img.shape
            pad_h = max_h - h
            pad_w = max_w - w
            
            if pad_h > 0 or pad_w > 0:
                img = F.pad(img, (0, pad_w, 0, pad_h), value=0.0)
            
            if key == 'L': ls.append(img)
            elif key == 'R': rs.append(img)
            elif key == 'Disp': ds.append(img)

        mos_list.append(sample['mos'])
        srtd_list.append(sample['srtd'])
        smos_list.append(sample['stereo_mos'])
        ssrtd_list.append(sample['stereo_srtd'])

    # 3. Stack 并返回
    return {
        'L': torch.stack(ls, dim=0),
        'R': torch.stack(rs, dim=0),
        'Disp': torch.stack(ds, dim=0),
        'mos': torch.tensor(mos_list, dtype=torch.float32),
        'srtd': torch.tensor(srtd_list, dtype=torch.float32),
        'stereo_mos': torch.tensor(smos_list, dtype=torch.float32),
        'stereo_srtd': torch.tensor(ssrtd_list, dtype=torch.float32)
    }

# ===================== Disp + Fusion dataset for Pan soft-label CSV =====================
def _resolve_existing_image_path(root_dir: str, rel_name: str):
    """
    CSV 第一列形如 content3-resize/3_32，通常没有扩展名。
    这里在指定 root_dir 下自动尝试无扩展名、.bmp、.png、.jpg、.jpeg，
    以兼容已生成好的视差图/融合图目录。
    """
    rel_name = str(rel_name).replace('\\', '/')
    base = os.path.join(root_dir, rel_name)
    candidates = [base]
    if os.path.splitext(base)[1] == '':
        candidates += [base + ext for ext in ('.bmp', '.png', '.jpg', '.jpeg', '.tif')]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        'Cannot find image for CSV item: {} under {}. Tried: {}'.format(
            rel_name, root_dir, candidates
        )
    )

class ImageDataset_DispFusion(Dataset):
    """
    只读取视差图和融合图，不再读取左右视图。
    CSV 格式兼容：content3-resize/3_32 3.0667 0.8287
        col0: 图像相对路径/文件名前缀
        col1: MOS
        col2: SRTD / score std，用于 KL 分布约束
    """
    def __init__(self, csv_file, disp_dir, fusion_dir, preprocess, test=False, get_loader=None):
        self.data = pd.read_csv(csv_file, sep=r'\s+', header=None, engine='python')
        print(f"{len(self.data)} DispFusion samples successfully loaded from {csv_file}!")
        self.disp_dir = disp_dir
        self.fusion_dir = fusion_dir
        if get_loader is None:
            self.loader = lambda x: Image.open(x).convert('RGB')
        else:
            self.loader = get_loader()
        self.preprocess = preprocess
        self.test = test

    def __getitem__(self, index):
        img_name = str(self.data.iloc[index, 0])
        disp_path = _resolve_existing_image_path(self.disp_dir, img_name)
        fusion_path = _resolve_existing_image_path(self.fusion_dir, img_name)

        I_disp = self.preprocess(self.loader(disp_path))
        I_fusion = self.preprocess(self.loader(fusion_path))

        mos = float(self.data.iloc[index, 1])
        if self.data.shape[1] > 2:
            srtd = float(self.data.iloc[index, 2])
        else:
            srtd = 0.0

        return {
            'Disp': I_disp,
            'Fusion': I_fusion,
            'mos': torch.tensor(mos, dtype=torch.float32),
            'srtd': torch.tensor(srtd, dtype=torch.float32),
            'disp_path': disp_path,
            'fusion_path': fusion_path,
        }

    def __len__(self):
        return len(self.data.index)

def disp_fusion_collate_pad(batch):
    """Pad Disp/Fusion 到 batch 内相同尺寸，并对齐到 ViT-B/32 patch size 的倍数。"""
    max_h, max_w = 0, 0
    for sample in batch:
        for key in ['Disp', 'Fusion']:
            _, h, w = sample[key].shape
            max_h = max(max_h, h)
            max_w = max(max_w, w)

    patch_size = 32
    max_h = ((max_h + patch_size - 1) // patch_size) * patch_size
    max_w = ((max_w + patch_size - 1) // patch_size) * patch_size

    disp_list, fusion_list = [], []
    mos_list, srtd_list = [], []
    disp_paths, fusion_paths = [], []

    for sample in batch:
        for key, out_list in [('Disp', disp_list), ('Fusion', fusion_list)]:
            img = sample[key]
            _, h, w = img.shape
            img = F.pad(img, (0, max_w - w, 0, max_h - h), value=0.0)
            out_list.append(img)
        mos_list.append(float(sample['mos']))
        srtd_list.append(float(sample['srtd']))
        disp_paths.append(sample.get('disp_path', ''))
        fusion_paths.append(sample.get('fusion_path', ''))

    return {
        'Disp': torch.stack(disp_list, dim=0),
        'Fusion': torch.stack(fusion_list, dim=0),
        'mos': torch.tensor(mos_list, dtype=torch.float32),
        'srtd': torch.tensor(srtd_list, dtype=torch.float32),
        'disp_path': disp_paths,
        'fusion_path': fusion_paths,
    }
