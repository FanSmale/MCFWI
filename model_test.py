import time
import os
import cv2
import torch
import numpy as np
import pandas as pd

from data.read_data import *
from data.data_show import *
from skimage.metrics import structural_similarity

from model.DDNet70 import *
from model.InversionNet import *
from model.MCFWI import *
from model.DCNet import *


os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

################################################
########         LOAD    NETWORK        ########
################################################

cuda_available = torch.cuda.is_available()
device = torch.device('cuda' if cuda_available else 'cpu')
# #CVA->CFA Transfer
# PreModelname="H:\\MCFWI-main\\train_result\\CurveVelA\\DCNet_TrainSize24000_Epoch100_BatchSize20_LR0.001_epoch100.pkl"
model_file = os.path.join(train_result_dir, PreModelname)

if NetworkName == "MCFWI":
    net = MCFWI()
elif NetworkName == "DCNet":
    net = DCModel()
elif NetworkName == "InversionNet":
    net = InversionNet(n_classes=OutChannel, in_channels=InChannel, is_deconv=True, is_batchnorm=True)
elif NetworkName == "DD_Net70":
    net = DDNet70Model(n_classes=OutChannel, in_channels=InChannel, is_deconv=True, is_batchnorm=True)


# 加载模型权重
state_dict = torch.load(
    model_file,
    map_location=device,
    weights_only=True
)

# 兼容普通模型和带 module. 前缀保存的权重
state_dict = {
    key[7:] if key.startswith("module.") else key: value
    for key, value in state_dict.items()
}

net.load_state_dict(state_dict, strict=True)

net.to(device)
net.eval()


################################################
########    LOADING TESTING DATA       ########
################################################

print('***************** Loading dataset *****************')

dataset_dir = Data_path
testSet = Dataset_test_edge(dataset_dir, TestSize, 1, "seismic", "test")
test_loader = DataLoader(testSet, batch_size=TestBatchSize, shuffle=False)

################################################
########            TESTING             ########
################################################

print('\n*******************************************')
print('                  Testing...               ')
print('*******************************************\n')

# Initialization
since = time.time()

Total_PSNR = np.zeros((1, TestSize), dtype=float)
Total_SSIM = np.zeros((1, TestSize), dtype=float)
Total_MSE = np.zeros((1, TestSize), dtype=float)
Total_MAE = np.zeros((1, TestSize), dtype=float)
Total_UQI = np.zeros((1, TestSize), dtype=float)
Total_LPIPS = np.zeros((1, TestSize), dtype=float)
Local_MSE = np.zeros((1, TestSize), dtype=float)
Local_MAE = np.zeros((1, TestSize), dtype=float)

Prediction = np.zeros((TestSize, ModelDim[0], ModelDim[1]), dtype=float)
GT = np.zeros((TestSize, ModelDim[0], ModelDim[1]), dtype=float)

total = 0
with torch.no_grad():
    for i, batch_data in enumerate(test_loader):
        seismic_datas = batch_data[0][0].to(device)
        vmodels = batch_data[1][0].to(device)
        edges = batch_data[2][0].to(device)
        vmodel_max_min = batch_data[3][0].to(device)

        # Forward prediction
        raw_outputs = net(seismic_datas)


        if isinstance(raw_outputs, (tuple, list)):
            vel_out = raw_outputs[0]
        else:
            vel_out = raw_outputs

        outputs = vel_out.data.cpu().numpy()

        outputs = np.where(outputs > 0.0, outputs, 0.0)

        gts = vmodels.data.cpu().numpy()
        vmodel_max_min = vmodel_max_min.data.cpu().numpy()

        current_batch_size = outputs.shape[0]


        for k in range(current_batch_size):
            pred = outputs[k, :, :, :].reshape(ModelDim[0], ModelDim[1])
            gt = gts[k, :, :, :].reshape(ModelDim[0], ModelDim[1])
            vmax = vmodel_max_min[k, 0]
            vmin = vmodel_max_min[k, 1]

            contour_mask = extract_contours(gt)
            kernel = np.ones((3, 3), np.uint8)
            dilate = cv2.dilate(contour_mask, kernel, iterations=1)

            gt_vmodel_of_k = dilate * gt
            pd_vmodel_of_k = dilate * pred

            psnr = PSNR(gt, pred)

            ssim = structural_similarity(
                gt, pred, channel_axis=None, data_range=1.0, win_size=7)
            mse = MSE(pred, gt)
            mae = MAE(pred, gt)
            uqi = UQI(pred, gt)
            lpips = LPIPS(pred, gt)
            mse2 = MSE(pd_vmodel_of_k, gt_vmodel_of_k)
            mae2 = MAE(pd_vmodel_of_k, gt_vmodel_of_k)

            Total_PSNR[0, total] = psnr
            Total_SSIM[0, total] = ssim
            Total_MSE[0, total] = mse
            Total_MAE[0, total] = mae
            Total_UQI[0, total] = uqi
            Total_LPIPS[0, total] = lpips
            Local_MSE[0, total] = mse2
            Local_MAE[0, total] = mae2

            pd_N = pred * (vmax - vmin) + vmin
            gt_N = gt * (vmax - vmin) + vmin

            Prediction[total, :, :] = pd_N
            GT[total, :, :] = gt_N

            total = total + 1

            print('The %d testing psnr: %.2f, SSIM: %.4f, MSE: %.4f, MAE: %.4f, UQI: %.4f, LPIPS: %.4f, '
                  'Local_MSE: %.4f, Local_MAE: %.4f' % (total, psnr, ssim, mse, mae, uqi, lpips, mse2, mae2))


if not os.path.exists(test_result_dir):
    os.makedirs(test_result_dir)

excel_file_path = os.path.join(test_result_dir, 'test_result2.xlsx')
if not os.path.exists(excel_file_path):
    print(f"Creating missing excel file at: {excel_file_path}")
    pd.DataFrame().to_excel(excel_file_path, index=False)

SaveTestResultsEdge(Total_PSNR, Total_SSIM, Total_MSE, Total_MAE, Total_UQI, Total_LPIPS, Local_MSE, Local_MAE,
                    Prediction, GT, test_result_dir)
