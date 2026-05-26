import numpy as np
import nibabel as nib
import glob
from tensorflow.keras.utils import to_categorical
import splitfolders
from sklearn.preprocessing import MinMaxScaler
import random
import scipy.ndimage

scaler = MinMaxScaler()

def random_flip(image, mask):
    if random.random() > 0.5:
        image = np.flip(image, axis=0)
        mask = np.flip(mask, axis=0)
    if random.random() > 0.5:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=1)
    return image, mask

def random_rotate(image, mask):
    angle = random.uniform(-10, 10)
    image = scipy.ndimage.rotate(image, angle, axes=(0, 1), reshape=False, order=1)
    mask = scipy.ndimage.rotate(mask, angle, axes=(0, 1), reshape=False, order=0)
    return image, mask

def random_intensity_shift(image):
    shift = random.uniform(-0.1, 0.1)
    return np.clip(image + shift, 0, 1)

# Load and process images
t2_list = sorted(glob.glob('BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/*/*t2.nii'))
t1ce_list = sorted(glob.glob('BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/*/*t1ce.nii'))
flair_list = sorted(glob.glob('BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/*/*flair.nii'))
mask_list = sorted(glob.glob('BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData/*/*seg.nii'))

for img in range(len(t2_list)):
    print(f"Processing image {img}")
    
    temp_image_t2 = nib.load(t2_list[img]).get_fdata()
    temp_image_t2 = scaler.fit_transform(temp_image_t2.reshape(-1, temp_image_t2.shape[-1])).reshape(temp_image_t2.shape)
    
    temp_image_t1ce = nib.load(t1ce_list[img]).get_fdata()
    temp_image_t1ce = scaler.fit_transform(temp_image_t1ce.reshape(-1, temp_image_t1ce.shape[-1])).reshape(temp_image_t1ce.shape)
    
    temp_image_flair = nib.load(flair_list[img]).get_fdata()
    temp_image_flair = scaler.fit_transform(temp_image_flair.reshape(-1, temp_image_flair.shape[-1])).reshape(temp_image_flair.shape)
    
    temp_mask = nib.load(mask_list[img]).get_fdata().astype(np.uint8)
    temp_mask[temp_mask == 4] = 3
    
    temp_combined_images = np.stack([temp_image_flair, temp_image_t1ce, temp_image_t2], axis=3)
    temp_combined_images = temp_combined_images[56:184, 56:184, 13:141]
    temp_mask = temp_mask[56:184, 56:184, 13:141]
    
    if (1 - (np.count_nonzero(temp_mask == 0) / temp_mask.size)) > 0.01:
        temp_combined_images, temp_mask = random_flip(temp_combined_images, temp_mask)
        temp_combined_images, temp_mask = random_rotate(temp_combined_images, temp_mask)
        temp_combined_images = random_intensity_shift(temp_combined_images)
        
        temp_mask = to_categorical(temp_mask, num_classes=4)
        
        np.save(f'BraTS2020_TrainingData/input_data_3channels/images/image_{img}.npy', temp_combined_images)
        np.save(f'BraTS2020_TrainingData/input_data_3channels/masks/mask_{img}.npy', temp_mask)
        print("Saved successfully")
    else:
        print("Skipped: Too few labeled voxels")

# Split into training and testing
input_folder = "BraTS2020_TrainingData/input_data_3channels/"
output_folder = "BraTS2020_TrainingData/input_data_128/"
splitfolders.ratio(input_folder, output=output_folder, seed=42, ratio=(0.75, 0.25), group_prefix=None)
