import pandas as pd
import torch
import torch.nn as nn
from math import log10
from torch.autograd import Variable
from scipy.ndimage import uniform_filter
import matplotlib.pyplot as plt
import scipy.io
from skimage.metrics import structural_similarity as ssim
from path_config import *
import lpips
from scipy.ndimage import distance_transform_edt
import torch.nn.functional as F


lp = lpips.LPIPS(net='alex', version="0.1")

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

font1 = {'family': 'Times New Roman',
         'weight': 'normal',
         'size': 14,
         }

font2 = {'family': 'Times New Roman',
         'weight': 'normal',
         'size': 17,
         }

font3 = {'family': 'Times New Roman',
         'weight': 'normal',
         'size': 21,
         }


def turn(GT):
    dim = GT.shape
    for j in range(0, dim[1]):
        for i in range(0, dim[0] // 2):
            temp = GT[i, j]
            GT[i, j] = GT[dim[0] - 1 - i, j]
            GT[dim[0] - 1 - i, j] = temp
    return GT


def PSNR(target, prediction):
    psnr = 20 * log10(abs(target.max()) / np.sqrt(np.sum((target - prediction) ** 2) / prediction.size))
    return psnr


def SSIM(target, prediction):
    return ssim(target, prediction, data_range=target.max() - target.min(), multichannel=True)  #True（默认值），则假定图像为多通道图像，SSIM将在每个通道上计算并返回通道之间的平均值。


def MSE(prediction, target):
    prediction = Variable(torch.from_numpy(prediction))
    target = Variable(torch.from_numpy(target))
    criterion = nn.MSELoss(reduction='mean')
    MSE = criterion(prediction, target)
    return MSE.item()


def MAE(prediction, target):
    prediction = Variable(torch.from_numpy(prediction))
    target = Variable(torch.from_numpy(target))
    criterion = nn.L1Loss(reduction='mean')
    mae = criterion(prediction, target)
    return mae.item()


def local_MSE(prediction, target, edge):
    temp = (prediction - target) ** 2 * edge

    count = np.sum(edge == 1)
    mse = np.sum(temp) / count
    return mse


def local_MAE(prediction, target, edge):
    temp = np.abs(prediction - target) * edge

    count = np.sum(edge == 1)
    mae = np.sum(temp)/count
    return mae


def _uqi_single(GT,P,ws):
    N = ws**2
    window = np.ones((ws,ws))

    GT_sq = GT*GT
    P_sq = P*P
    GT_P = GT*P

    GT_sum = uniform_filter(GT, ws) * N
    P_sum =  uniform_filter(P, ws) * N
    GT_sq_sum = uniform_filter(GT_sq, ws) * N
    P_sq_sum = uniform_filter(P_sq, ws) * N
    GT_P_sum = uniform_filter(GT_P, ws) * N

    GT_P_sum_mul = GT_sum*P_sum
    GT_P_sum_sq_sum_mul = GT_sum*GT_sum + P_sum*P_sum
    numerator = 4*(N*GT_P_sum - GT_P_sum_mul)*GT_P_sum_mul
    denominator1 = N*(GT_sq_sum + P_sq_sum) - GT_P_sum_sq_sum_mul
    denominator = denominator1*GT_P_sum_sq_sum_mul

    q_map = np.ones(denominator.shape)
    index = np.logical_and((denominator1 == 0) , (GT_P_sum_sq_sum_mul != 0))
    q_map[index] = 2*GT_P_sum_mul[index]/GT_P_sum_sq_sum_mul[index]
    index = (denominator != 0)
    q_map[index] = numerator[index]/denominator[index]

    s = int(np.round(ws/2))
    return np.mean(q_map[s:-s, s:-s])

def UQI(GT,P,ws=8):
    if len(GT.shape) == 2:
        GT = GT[:, :, np.newaxis]
        P = P[:, :, np.newaxis]

    GT = GT.astype(np.float64)
    P = P.astype(np.float64)
    return np.mean([_uqi_single(GT[:,:,i],P[:,:,i],ws) for i in range(GT.shape[2])])


def LPIPS(GT, P):
    '''
    :param GT: numpy
    :param P: numpy
    :return:
    '''
    GT_tensor = torch.from_numpy(GT)
    P_tensor = torch.from_numpy(P)
    return lp.forward(GT_tensor, P_tensor).item()


import cv2
import numpy as np

def apply_gaussian_blur(para_image, kernel_size=15, sigma=0):
    '''
    Apply Gaussian blur to the input image.

    :param para_image: Input image (numpy array).
    :param kernel_size: Size of the Gaussian kernel (must be positive and odd).
    :param sigma: Standard deviation of the Gaussian kernel. If it is 0, it is calculated from the kernel size.
    :return: Blurred image (same data type and range as the input image, but blurred).
    '''
    blurred_image= cv2.GaussianBlur(para_image, (kernel_size, kernel_size), sigma)
    return blurred_image


def extract_contours(para_image):
    '''
    Use Canny to extract contour features

    :param image:       Velocity model (numpy)
    :return:            Binary contour structure of the velocity model (numpy)  0\1 image
    '''

    image = para_image

    norm_image = cv2.normalize(image, None, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    norm_image_to_255 = norm_image * 255
    norm_image_to_255 = norm_image_to_255.astype(np.uint8)
    canny = cv2.Canny(norm_image_to_255, 10, 15)
    bool_canny = np.clip(canny, 0, 1)
    # bool_canny = np.where(canny, 1, 0)
    return bool_canny

@torch.no_grad()
def make_horizontal_macro_label(gt_velocity, k=8, iters=15,
                                min_area_ratio=0.02, merge_tol=0.06):


    B, _, H, W = gt_velocity.shape
    device, dtype = gt_velocity.device, gt_velocity.dtype
    x = gt_velocity.reshape(B, -1); N = H * W

    mn = x.min(dim=1, keepdim=True).values
    mx = x.max(dim=1, keepdim=True).values
    centers = mn + (mx - mn) * torch.linspace(0, 1, k, device=device, dtype=dtype).view(1, k)
    for _ in range(iters):
        labels = (x.unsqueeze(2) - centers.unsqueeze(1)).abs().argmin(dim=2)
        onehot = F.one_hot(labels, k).to(dtype)
        counts = onehot.sum(dim=1)
        sums = torch.bmm(x.unsqueeze(1), onehot).squeeze(1)
        centers = torch.where(counts > 0, sums / counts.clamp(min=1.0), centers)

    tol = (mx - mn) * merge_tol                                   # (B, 1)
    order_v = centers.argsort(dim=1)
    c_sorted = torch.gather(centers, 1, order_v)
    cnt_sorted = torch.gather(counts, 1, order_v)

    for j in range(1, k):
        close = (c_sorted[:, j] - c_sorted[:, j-1]).abs() < tol.squeeze(1)
        w1, w2 = cnt_sorted[:, j-1], cnt_sorted[:, j]
        merged_c = (c_sorted[:, j-1]*w1 + c_sorted[:, j]*w2) / (w1 + w2).clamp(min=1.0)
        c_sorted[:, j-1] = torch.where(close, merged_c, c_sorted[:, j-1])
        cnt_sorted[:, j-1] = torch.where(close, w1 + w2, w1)
        cnt_sorted[:, j] = torch.where(close, torch.zeros_like(w2), w2)
        c_sorted[:, j] = torch.where(close, c_sorted[:, j-1], c_sorted[:, j])
    centers, counts = c_sorted, cnt_sorted


    labels = (x.unsqueeze(2) - centers.unsqueeze(1)).abs().argmin(dim=2)
    onehot = F.one_hot(labels, k).to(dtype)
    counts = onehot.sum(dim=1)

    y = torch.arange(H, device=device, dtype=dtype).view(1, H, 1) \
             .expand(1, H, W).reshape(1, 1, N).expand(B, 1, N)
    mean_depth = torch.bmm(y, onehot).squeeze(1) / counts.clamp(min=1.0)

    valid = counts > (N * min_area_ratio)
    valid = valid | (counts == counts.max(dim=1, keepdim=True).values)

    sort_key = torch.where(valid, mean_depth, torch.full_like(mean_depth, 1e9))
    order = sort_key.argsort(dim=1)
    sorted_v   = torch.gather(centers, 1, order)
    sorted_cnt = torch.gather(counts * valid.to(dtype), 1, order)

    bounds = torch.cumsum(sorted_cnt / W, dim=1)
    rows = torch.arange(H, device=device, dtype=dtype).view(1, H).expand(B, H) + 0.5
    idx = torch.searchsorted(bounds.contiguous(), rows.contiguous())
    last_valid = (valid.sum(dim=1, keepdim=True) - 1).clamp(min=0)
    idx = torch.minimum(idx, last_valid.expand_as(idx))
    profile = torch.gather(sorted_v, 1, idx)
    return profile.view(B, 1, H, 1).expand(B, 1, H, W).contiguous()


def compute_vt_field(edge_image):
    '''
    Calculate the Vector Transform (VT) field from a binary edge map.
    :param edge_image: 2D binary numpy array (1 for edge, 0 for background)
    :return: 3D numpy array of shape (2, H, W) representing (Vx, Vy)
    '''

    bg = 1.0 - edge_image
    

    distance = distance_transform_edt(bg)
    

    dy, dx = np.gradient(distance)
    vx = -dx
    vy = -dy
    

    magnitude = np.sqrt(vx**2 + vy**2)
    

    magnitude[magnitude == 0] = 1e-8
    
    vx = vx / magnitude
    vy = vy / magnitude
    

    vx[edge_image == 1] = 0.0
    vy[edge_image == 1] = 0.0
    

    vt_field = np.stack([vx, vy], axis=0)
    return vt_field


def SaveTrainValidResults(train_loss, loss_pixel, loss_edge, val_loss, SavePath, ModelName, font2, font3):
    fig, ax = plt.subplots()
    plt.plot(train_loss[1:], label='Training')
    plt.plot(val_loss[1:], label='Validation')
    ax.set_xlabel('Num. of epochs', font2)
    ax.set_ylabel('Loss', font2)
    ax.set_title('Training and validation Loss', font3)
    ax.set_xlim([1, 10])
    ax.set_xticks([i for i in range(0, Epochs+1, 20)])
    ax.set_xticklabels((str(i) for i in range(0, Epochs+1, 20)))
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontsize(12)
    ax.grid(linestyle='dashed', linewidth=0.5)

    plt.savefig(SavePath + ModelName + 'TrainLoss.png', transparent=True)
    data = {'train_loss': train_loss, 'loss_pixel': loss_pixel, 'loss_edge': loss_edge, 'val_loss': val_loss}
    scipy.io.savemat(SavePath + ModelName + 'TrainValidLoss.mat', data)
    plt.show()
    plt.close()


def SaveTrainResults(train_loss, val_loss, SavePath, ModelName, font2, font3):
    fig, ax = plt.subplots()
    plt.plot(train_loss[1:], label='Training')
    plt.plot(val_loss[1:], label='Validation')
    ax.set_xlabel('Num. of epochs', font2)
    ax.set_ylabel('Loss', font2)
    ax.set_title('Training and validation Loss', font3)
    ax.set_xlim([1, 10])
    ax.set_xticks([i for i in range(0, Epochs+1, 20)])
    ax.set_xticklabels((str(i) for i in range(0, Epochs+1, 20)))
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontsize(12)
    ax.grid(linestyle='dashed', linewidth=0.5)

    plt.savefig(SavePath + ModelName + 'TrainLoss.png', transparent=True)
    data = {'train_loss': train_loss, 'val_loss': val_loss}
    scipy.io.savemat(SavePath + ModelName + 'TrainValidLoss.mat', data)
    plt.show()
    plt.close()


def SaveLearningRate(learning_rates, SavePath, ModelName):

    plt.figure(figsize=(10, 5))
    # plt.plot(range(0, Epochs), learning_rates, label='Learning Rate')
    plt.plot(range(len(learning_rates)), learning_rates, label='Learning Rate')
    plt.xlabel('Epoch', font2)
    plt.ylabel('Learning Rate', font2)
    plt.grid(True)
    plt.legend(prop=font1)
    plt.savefig(SavePath + ModelName + 'learning_rate_plot.png', transparent=True)  # 保存图像到指定目录
    learning_rates_dict = {'learning_rates': learning_rates}
    scipy.io.savemat(SavePath + ModelName + 'learning_rate.mat', learning_rates_dict)
    plt.show()


def SaveTrainValidGANResults(train_loss_g, train_loss_d, val_loss, SavePath, ModelName, font2, font3):
    fig, ax = plt.subplots()
    plt.plot(train_loss_g[1:], label='Training_g')
    plt.plot(train_loss_d[1:], label='Training_d')
    plt.plot(val_loss[1:], label='Validation')
    plt.legend()
    ax.set_xlabel('Num. of epochs', font2)
    ax.set_ylabel('Loss', font2)
    ax.set_title('Training and validation Loss', font3)
    ax.set_xlim([1, 10])
    ax.set_xticks([i for i in range(0, Epochs + 1, 20)])
    ax.set_xticklabels((str(i) for i in range(0, Epochs + 1, 20)))
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontsize(12)
    ax.grid(linestyle='dashed', linewidth=0.5)

    plt.savefig(SavePath + ModelName + 'TrainLoss.png', transparent=True)
    data = {}
    data['train_loss_d'] = train_loss_g
    data['train_loss_d'] = train_loss_d
    data['val_loss'] = val_loss
    scipy.io.savemat(SavePath + ModelName + 'TrainValidLoss.mat', data)
    plt.show()
    plt.close()


def SaveTestResultsEdge(TotPSNR, TotSSIM, ToMSE, ToMAE, ToUQI, ToLPIPS, Local_MSE, Local_MAE, Prediction, GT, SavePath):
    data = {}
    data['TotPSNR'] = TotPSNR
    data['TotSSIM'] = TotSSIM
    data['ToMSE'] = ToMSE
    data['ToMAE'] = ToMAE
    data['ToUQI'] = ToUQI
    data['ToLPIPS'] = ToLPIPS
    data['Local_MSE'] = Local_MSE
    data['Local_MAE'] = Local_MAE
    data['GT'] = GT
    data['Prediction'] = Prediction
    print('TotPSNR: {}, TotSSIM: {},ToMSE: {}, ToMAE: {},ToUQI: {}, ToLPIPS: {},Local_MSE: {}, Local_MAE: {}'.format(
        np.mean(TotPSNR), np.mean(TotSSIM), np.mean(ToMSE), np.mean(ToMAE), np.mean(ToUQI), np.mean(ToLPIPS),
        np.mean(Local_MSE), np.mean(Local_MAE)))

    file_path = SavePath + 'test_result2.xlsx'
    df = pd.read_excel(file_path)

    Test_data = {
        'ModelName': TestModelName,
        'TotPSNR': np.mean(TotPSNR),
        'TotSSIM': np.mean(TotSSIM),
        'ToMSE': np.mean(ToMSE),
        'ToMAE': np.mean(ToMAE),
        'ToUQI': np.mean(ToUQI),
        'ToLPIPS': np.mean(ToLPIPS),
        'Local_MSE': np.mean(Local_MSE),
        'Local_MAE': np.mean(Local_MAE),
    }

    # df = df._append(Test_data, ignore_index=True)
    df = pd.concat([df, pd.DataFrame([Test_data])], ignore_index=True)
    df.to_excel(file_path, index=False)

    scipy.io.savemat(SavePath + TestModelName + '_TestResults2.mat', data)
