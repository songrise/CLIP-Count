# -*- coding : utf-8 -*-
# @FileName  : FSC147.py
# @Author    : Ruixiang JIANG (Songrise)
# @Time      : Aug 13, 2023
# @Github    : https://github.com/songrise
# @Description: FSC-147 dataset. Implementation borrowed from CounTR.
import json
import numpy as np
import random
from torchvision import transforms
import torch
import cv2
import torchvision.transforms.functional as TF
import scipy.ndimage as ndimage
from PIL import Image
from torch.utils.data import Dataset
import os
import imgaug as ia
import imgaug.augmenters as iaa
import pickle
from imgaug.augmentables import Keypoint, KeypointsOnImage
# import utils.debug_utils
MAX_HW = 384
IM_NORM_MEAN = [0.485, 0.456, 0.406]
IM_NORM_STD = [0.229, 0.224, 0.225]



class FSC147(Dataset):
    def __init__(self, 
                 split:str, 
                 subset_scale:float=1.0, 
                 resize_val:bool=True, 
                 additional_prompt:bool=True,
                 data_dir='data/FSC/',
                 shuffle:bool=True,
                 precomputed_density:bool=True,
                 density_sigma:float=1.0,
                 mosaic_probability:float=0.3,
                 mosaic_photometric:bool=False,
                 mosaic_min_crop:int=150):
        """
        Parameters
        ----------
        split : str, 'train', 'val' or 'test'
        subset_scale : float, scale of the subset of the dataset to use
        resize_val : bool, whether to random crop validation images to 384x384
        """
        assert split in ['train', 'val', 'test' , 'val_coco', 'test_coco']

        self.data_dir = data_dir
        self.precomputed_density = precomputed_density
        self.dataset_type = 'FSC_147'

        self.resize_val = resize_val
        self.im_dir = os.path.join(self.data_dir,'images_384_VarV2')
        self.gt_dir = os.path.join(self.data_dir, 'gt_density_map_adaptive_384_VarV2')
        self.anno_file = os.path.join(self.data_dir, self.dataset_type, "annotation_FSC147_384.json")
        if not os.path.exists(self.anno_file):
            self.anno_file = os.path.join(
                self.data_dir, self.dataset_type, "annotation_FSC_147_384.json",
            )
        self.data_split_file = os.path.join(self.data_dir,self.dataset_type ,f'Train_Test_Val_{self.dataset_type}.json')
        self.class_file = os.path.join(self.data_dir, self.dataset_type, "ImageClasses_FSC147.txt")
        if not os.path.exists(self.class_file):
            self.class_file = os.path.join(self.data_dir, self.dataset_type, "ImageClasses_FSC_147.txt")
        self.split = split
        with open(self.data_split_file) as f:
            data_split = json.load(f)

        with open(self.anno_file) as f:
            self.annotations = json.load(f)

        self.idx_running_set = data_split[split]
        # subsample the dataset
        self.idx_running_set = self.idx_running_set[:int(subset_scale*len(self.idx_running_set))]

        self.class_dict = {}
        with open(self.class_file) as f:
            for line in f:
                key = line.split()[0]
                val = line.split()[1:]
                # concat word as string
                val = ' '.join(val)
                self.class_dict[key] = val
        self.all_classes = list(set(self.class_dict.values()))
        self.transform = None
        if self.split == 'train' or (self.split == 'val' and self.resize_val):
            use_aug = self.split == 'train'
            self.transform = transforms.Compose([
                ResizeTrainImage(
                    MAX_HW, self, aug=use_aug, density_sigma=density_sigma,
                    mosaic_probability=mosaic_probability, mosaic_photometric=mosaic_photometric,
                    mosaic_min_crop=mosaic_min_crop,
                ),
            ])
        if shuffle:
            random.shuffle(self.idx_running_set)

        self.additional_prompt = None
        self.use_additional_prompt = additional_prompt
        if additional_prompt:
            additional_prompt_path = "util/CLIP_caption.pkl"
            with open(additional_prompt_path, 'rb') as f:
                self.additional_prompt = pickle.load(f)
        
            
    def __len__(self):
        return len(self.idx_running_set)

    def __getitem__(self, idx):
        im_id = self.idx_running_set[idx]
        anno = self.annotations[im_id]
        text = self.class_dict[im_id]
        if self.use_additional_prompt:
            additional_prompt = self.additional_prompt[im_id]
        bboxes = anno['box_examples_coordinates']
        if self.split == 'train' or (self.split == 'val' and self.resize_val):
            rects = list()
            for bbox in bboxes:
                x1 = bbox[0][0]
                y1 = bbox[0][1]
                x2 = bbox[2][0]
                y2 = bbox[2][1]
                rects.append([y1, x1, y2, x2])

            dots = np.array(anno['points'])

            image = Image.open('{}/{}'.format(self.im_dir, im_id))
            image.load()
            density_path = self.gt_dir + '/' + im_id.split(".jpg")[0] + ".npy"
            if self.precomputed_density:
                density = np.load(density_path).astype('float32')
            else:
                # ResizeTrainImage reconstructs every target from the transformed dots.
                density = np.zeros((image.height, image.width), dtype=np.float32)
            m_flag = 0

            sample = {'image':image,'lines_boxes':rects,'gt_density':density, 'dots':dots, 'id':im_id, 'm_flag': m_flag}

            sample = self.transform(sample)
            if self.use_additional_prompt:
                return sample['image'].float(), sample['gt_density'], sample['boxes'], sample['m_flag'], text, additional_prompt 
            return sample['image'].float(), sample['gt_density'], sample['boxes'], sample['m_flag'], text
        elif self.split == "test" or self.split == "test_coco" or self.split == "val_coco" or (self.split == "val" and not self.resize_val):
            dots = np.array(anno['points'])
            image = Image.open('{}/{}'.format(self.im_dir, im_id))
            text = self.class_dict[im_id]
            image.load()
            W, H = image.size

            new_H = 16*int(H/16)
            new_W = 16*int(W/16)
            scale_factor = float(new_W)/ W
            image = transforms.Resize((new_H, new_W))(image)
            Normalize = transforms.Compose([transforms.ToTensor()])
            image = Normalize(image)

            rects = list()
            for bbox in bboxes:
                x1 = int(bbox[0][0]*scale_factor)
                y1 = bbox[0][1]
                x2 = int(bbox[2][0]*scale_factor)
                y2 = bbox[2][1]
                rects.append([y1, x1, y2, x2])

            boxes = list()
            cnt = 0
            for box in rects:
                cnt+=1
                if cnt>3:
                    break
                box2 = [int(k) for k in box]
                y1, x1, y2, x2 = box2[0], box2[1], box2[2], box2[3]
                bbox = image[:,y1:y2+1,x1:x2+1]
                bbox = transforms.Resize((64, 64))(bbox)
                boxes.append(bbox.numpy())

            boxes = np.array(boxes)
            boxes = torch.Tensor(boxes)

            # Only for visualisation purpose, no need for ground truth density map indeed.
            gt_map = np.zeros((image.shape[1], image.shape[2]),dtype='float32')
            for i in range(dots.shape[0]):
                gt_map[min(new_H-1,int(dots[i][1]))][min(new_W-1,int(dots[i][0]*scale_factor))]=1
            gt_map = ndimage.gaussian_filter(gt_map, sigma=(1, 1), order=0)
            gt_map = torch.from_numpy(gt_map)
            gt_map = gt_map * 60
            
            sample = {'image':image,'dots':dots, 'boxes':boxes, 'pos':rects, 'gt_map':gt_map}
            return sample['image'].float(), sample['gt_map'], sample['boxes'], sample['pos'], text

class ResizePreTrainImage(object):
    """
    Resize the image so that:
        1. Image is equal to 384 * 384
        2. The new height and new width are divisible by 16
        3. The aspect ratio is preserved
    Density and boxes correctness not preserved(crop and horizontal flip)
    """

    def __init__(self, MAX_HW=384):
        self.max_hw = MAX_HW

    def __call__(self, sample):
        image,lines_boxes,density = sample['image'], sample['lines_boxes'],sample['gt_density']
        
        W, H = image.size

        new_H = 16*int(H/16)
        new_W = 16*int(W/16)
        '''scale_factor = float(256)/ H
        new_H = 16*int(H*scale_factor/16)
        new_W = 16*int(W*scale_factor/16)'''
        resized_image = transforms.Resize((new_H, new_W))(image)
        resized_density = cv2.resize(density, (new_W, new_H))
        orig_count = np.sum(density)
        new_count = np.sum(resized_density)

        if new_count > 0: resized_density = resized_density * (orig_count / new_count)
            
        boxes = list()
        for box in lines_boxes:
            box2 = [int(k) for k in box]
            y1, x1, y2, x2 = box2[0], box2[1], box2[2], box2[3]
            boxes.append([0, y1,x1,y2,x2])

        boxes = torch.Tensor(boxes).unsqueeze(0)
        resized_image = PreTrainNormalize(resized_image)
        resized_density = torch.from_numpy(resized_density).unsqueeze(0).unsqueeze(0)
        sample = {'image':resized_image,'boxes':boxes,'gt_density':resized_density}
        return sample

class ResizeTrainImage(object):
    """
    Resize the image so that:
        1. Image is equal to 384 * 384
        2. The new height and new width are divisible by 16
        3. The aspect ratio is possibly preserved
    Density map is cropped to have the same size(and position) with the cropped image
    Exemplar boxes may be outside the cropped area.
    Augmentation including Gaussian noise, Color jitter, Gaussian blur, Random affine, Random horizontal flip and Mosaic (or Random Crop if no Mosaic) is used.
    """

    def __init__(self, MAX_HW=384, dataset:FSC147=None, aug=True, density_sigma=1.0,
                 mosaic_probability=0.3, mosaic_photometric=False, mosaic_min_crop=150):
        self.max_hw = MAX_HW
        self.dataset = dataset
        self.use_out_mosaic = False
        self.use_augmentation = aug
        self.density_sigma = density_sigma
        self.mosaic_probability = mosaic_probability
        self.mosaic_photometric = mosaic_photometric
        self.mosaic_min_crop = mosaic_min_crop

    def __call__(self, sample):
        image, lines_boxes, density, dots, im_id, m_flag = sample['image'], sample['lines_boxes'],sample['gt_density'], sample['dots'], sample['id'], sample['m_flag']
        
        W, H = image.size

        new_H = 16*int(H/16)
        new_W = 16*int(W/16)
        scale_factor = float(new_W)/ W
        resized_image = transforms.Resize((new_H, new_W))(image)
        resized_density = cv2.resize(density, (new_W, new_H))   
        
        # Augmentation probability
        aug_p = random.random()
        mosaic_flag = self.use_augmentation and aug_p < self.mosaic_probability
        aug_flag = self.use_augmentation and self.mosaic_probability <= aug_p < self.mosaic_probability + 0.2

        # Gaussian noise
        resized_image = TTensor(resized_image)
        if aug_flag == 1:
            noise = np.random.normal(0, 0.1, resized_image.size())
            noise = torch.from_numpy(noise)
            re_image = resized_image + noise
            re_image = torch.clamp(re_image, 0, 1)

        # Color jitter and Gaussian blur
        if aug_flag == 1:
            re_image = Augmentation(re_image)

        # Random affine
        if aug_flag == 1:
            re1_image = re_image.transpose(0,1).transpose(1,2).numpy()
            keypoints = []
            for i in range(dots.shape[0]):
                keypoints.append(Keypoint(x=min(new_W-1,int(dots[i][0]*scale_factor)), y=min(new_H-1,int(dots[i][1]))))
            kps = KeypointsOnImage(keypoints, re1_image.shape)

            seq = iaa.Sequential([
                iaa.Affine(
                    rotate=(-15,15),
                    scale=(0.8, 1.2),
                    shear=(-10,10),
                    translate_percent={"x": (-0.2,0.2), "y": (-0.2,0.2)},
                    mode=ia.ALL, 
                )
            ])
            re1_image, kps_aug = seq(image=re1_image, keypoints=kps)

            # Produce dot annotation map
            resized_density = np.zeros((resized_density.shape[0], resized_density.shape[1]),dtype='float32')
            for i in range(len(kps.keypoints)):
                if(int(kps_aug.keypoints[i].y)<= new_H-1 and int(kps_aug.keypoints[i].x)<=new_W-1) and not kps_aug.keypoints[i].is_out_of_image(re1_image):
                    resized_density[int(kps_aug.keypoints[i].y)][int(kps_aug.keypoints[i].x)]=1
            resized_density = torch.from_numpy(resized_density)

            re_image = TTensor(re1_image)

        # Random horizontal flip
        if aug_flag == 1:
            flip_p = random.random()
            if flip_p > 0.5:
                re_image = TF.hflip(re_image)
                resized_density = TF.hflip(resized_density)
        
        # Random vertical flip
        if aug_flag == 1:
            flip_p = random.random()
            if flip_p > 0.5:
                re_image = TF.vflip(re_image)
                resized_density = TF.vflip(resized_density)

        
        # Random 384*384 crop in a new_W*384 image and 384*new_W density map
        
        if mosaic_flag == 0:
            if aug_flag == 0:
                re_image = resized_image
                resized_density = np.zeros((resized_density.shape[0], resized_density.shape[1]),dtype='float32')
                for i in range(dots.shape[0]):
                    resized_density[min(new_H-1,int(dots[i][1]))][min(new_W-1,int(dots[i][0]*scale_factor))]=1
                resized_density = torch.from_numpy(resized_density)

            start = random.randint(0, new_W-1-383)
            reresized_image = TF.crop(re_image, 0, start, 384, 384)
            reresized_density = resized_density[:, start:start+384]
        # Random self mosaic
        else:
            image_array = []
            map_array = []
            blending_l = random.randint(10, 20)
            resize_l = 192 + 2 * blending_l
            if dots.shape[0] >= 70 or not self.use_out_mosaic: #! Dec 29: ??
                for i in range(4):
                    length = random.randint(self.mosaic_min_crop, 384)
                    start_W = random.randint(0, new_W-length)
                    start_H = random.randint(0, new_H-length)
                    reresized_image1 = TF.crop(resized_image, start_H, start_W, length, length)
                    reresized_image1 = transforms.Resize((resize_l, resize_l))(reresized_image1)
                    augmented_tile = Augmentation(reresized_image1)
                    reresized_density1 = np.zeros((resize_l,resize_l),dtype='float32')
                    for i in range(dots.shape[0]):
                        if min(new_H-1,int(dots[i][1])) >= start_H and min(new_H-1,int(dots[i][1])) < start_H + length and min(new_W-1,int(dots[i][0]*scale_factor)) >= start_W and min(new_W-1,int(dots[i][0]*scale_factor)) < start_W + length:
                            reresized_density1[min(resize_l-1,int((min(new_H-1,int(dots[i][1]))-start_H)*resize_l/length))][min(resize_l-1,int((min(new_W-1,int(dots[i][0]*scale_factor))-start_W)*resize_l/length))]=1
                    reresized_density1 = torch.from_numpy(reresized_density1)
                    image_array.append(augmented_tile if self.mosaic_photometric else reresized_image1)
                    map_array.append(reresized_density1)
            elif self.use_out_mosaic: #! Dec 29: else mosaic with other classes?
                m_flag = 1
                prob = random.random()
                if prob > 0.25:
                    gt_pos = random.randint(0,3)
                else:
                    gt_pos = random.randint(0,4) # 5% 0 objects
                for i in range(4):
                    if i == gt_pos:
                        Tim_id = im_id
                        r_image = resized_image
                        Tdots = dots
                        new_TH = new_H
                        new_TW = new_W
                        Tscale_factor = scale_factor
                    else:
                        Tim_id = self.dataset.idx_running_set[random.randint(0, len(self.dataset.idx_running_set)-1)]
                        Tdots = np.array(self.dataset.annotations[Tim_id]['points'])
                        '''while(abs(Tdots.shape[0]-dots.shape[0]<=10)):
                            Tim_id = train_set[random.randint(0, len(train_set)-1)]
                            Tdots = np.array(annotations[Tim_id]['points'])'''
                        Timage = Image.open('{}/{}'.format(self.dataset.im_dir, Tim_id))
                        Timage.load()
                        new_TH = 16*int(Timage.size[1]/16)
                        new_TW = 16*int(Timage.size[0]/16)
                        Tscale_factor = float(new_TW)/ Timage.size[0]
                        r_image = TTensor(transforms.Resize((new_TH, new_TW))(Timage))

                    length =  random.randint(250, 384)
                    start_W = random.randint(0, new_TW-length)
                    start_H = random.randint(0, new_TH-length)
                    r_image1 = TF.crop(r_image, start_H, start_W, length, length)
                    r_image1 = transforms.Resize((resize_l, resize_l))(r_image1)
                    r_density1 = np.zeros((resize_l,resize_l),dtype='float32')
                    if self.dataset.class_dict[im_id] == self.dataset.class_dict[Tim_id]:
                        for i in range(Tdots.shape[0]):
                            if min(new_TH-1,int(Tdots[i][1])) >= start_H and min(new_TH-1,int(Tdots[i][1])) < start_H + length and min(new_TW-1,int(Tdots[i][0]*Tscale_factor)) >= start_W and min(new_TW-1,int(Tdots[i][0]*Tscale_factor)) < start_W + length:
                                r_density1[min(resize_l-1,int((min(new_TH-1,int(Tdots[i][1]))-start_H)*resize_l/length))][min(resize_l-1,int((min(new_TW-1,int(Tdots[i][0]*Tscale_factor))-start_W)*resize_l/length))]=1
                    r_density1 = torch.from_numpy(r_density1)
                    image_array.append(r_image1)
                    map_array.append(r_density1)


            reresized_image5 = torch.cat((image_array[0][:,blending_l:resize_l-blending_l],image_array[1][:,blending_l:resize_l-blending_l]),1)
            reresized_density5 = torch.cat((map_array[0][blending_l:resize_l-blending_l],map_array[1][blending_l:resize_l-blending_l]),0)
            for i in range(blending_l):
                    reresized_image5[:,192+i] = image_array[0][:,resize_l-1-blending_l+i] * (blending_l-i)/(2*blending_l) + reresized_image5[:,192+i] * (i+blending_l)/(2*blending_l)
                    reresized_image5[:,191-i] = image_array[1][:,blending_l-i] * (blending_l-i)/(2*blending_l) + reresized_image5[:,191-i] * (i+blending_l)/(2*blending_l)
            reresized_image5 = torch.clamp(reresized_image5, 0, 1)

            reresized_image6 = torch.cat((image_array[2][:,blending_l:resize_l-blending_l],image_array[3][:,blending_l:resize_l-blending_l]),1)
            reresized_density6 = torch.cat((map_array[2][blending_l:resize_l-blending_l],map_array[3][blending_l:resize_l-blending_l]),0)
            for i in range(blending_l):
                    reresized_image6[:,192+i] = image_array[2][:,resize_l-1-blending_l+i] * (blending_l-i)/(2*blending_l) + reresized_image6[:,192+i] * (i+blending_l)/(2*blending_l)
                    reresized_image6[:,191-i] = image_array[3][:,blending_l-i] * (blending_l-i)/(2*blending_l) + reresized_image6[:,191-i] * (i+blending_l)/(2*blending_l)
            reresized_image6 = torch.clamp(reresized_image6, 0, 1)

            reresized_image = torch.cat((reresized_image5[:,:,blending_l:resize_l-blending_l],reresized_image6[:,:,blending_l:resize_l-blending_l]),2)
            reresized_density = torch.cat((reresized_density5[:,blending_l:resize_l-blending_l],reresized_density6[:,blending_l:resize_l-blending_l]),1)
            for i in range(blending_l):
                    reresized_image[:,:,192+i] = reresized_image5[:,:,resize_l-1-blending_l+i] * (blending_l-i)/(2*blending_l) + reresized_image[:,:,192+i] * (i+blending_l)/(2*blending_l)
                    reresized_image[:,:,191-i] = reresized_image6[:,:,blending_l-i] * (blending_l-i)/(2*blending_l) + reresized_image[:,:,191-i] * (i+blending_l)/(2*blending_l)
            reresized_image = torch.clamp(reresized_image, 0, 1)
        
        # Gaussian distribution density map
        reresized_density = ndimage.gaussian_filter(
            reresized_density.numpy(), sigma=self.density_sigma, order=0,
        )

        # Density map scale up
        reresized_density = reresized_density * 60
        reresized_density = torch.from_numpy(reresized_density)
            
        # Crop bboxes and resize as 64x64
        boxes = list()
        cnt = 0
        for box in lines_boxes:
            cnt+=1
            if cnt>3:
                break
            box2 = [int(k) for k in box]
            y1, x1, y2, x2 = box2[0], int(box2[1]*scale_factor), box2[2], int(box2[3]*scale_factor)
            bbox = resized_image[:,y1:y2+1,x1:x2+1]
            bbox = transforms.Resize((64, 64))(bbox)
            boxes.append(bbox.numpy())
        boxes = np.array(boxes)
        boxes = torch.Tensor(boxes)

        
        # boxes shape [3,3,64,64], image shape [3,384,384], density shape[384,384]       
        sample = {'image':reresized_image,'boxes':boxes,'gt_density':reresized_density, 'm_flag': m_flag}

        return sample

PreTrainNormalize = transforms.Compose([   
        transforms.RandomResizedCrop(384, scale=(0.2, 1.0), interpolation=3), 
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        #transforms.Normalize(mean=IM_NORM_MEAN, std=IM_NORM_STD)
        ])

TTensor = transforms.Compose([   
        transforms.ToTensor(),
        ])

Augmentation = transforms.Compose([   
        transforms.ColorJitter(brightness=0.3, contrast=0.15, saturation=0.2, hue=0.2),
        transforms.GaussianBlur(kernel_size=(7,9))
        ])

Normalize = transforms.Compose([   
        transforms.ToTensor(),
        transforms.Normalize(mean=IM_NORM_MEAN, std=IM_NORM_STD)
        ])
