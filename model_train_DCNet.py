import time
import os
import torch
import numpy as np
from torch.utils.data import DataLoader
from path_config import *


from data.read_data import *
from data.utils import *
from model.DCNet import DCModel
from data.loss import FocalFrequencyLoss

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


################################################
########             NETWORK            ########
################################################

# Here indicating the GPU you want to use. if you don't have GPU, just leave it.
cuda_available = torch.cuda.is_available()
device = torch.device("cuda" if cuda_available else "cpu")

net = DCModel()
net = net.to(device)

# Optimizer we want to use
optimizer = torch.optim.Adam(net.parameters(), lr=LearnRate)

# If ReUse, it will load saved model from premodel_filepath and continue to train
if ReUse:
    print('***************** Loading pre-training model *****************')
    print('')
    premodel_file = train_result_dir + PreModelname
    net.load_state_dict(torch.load(premodel_file))
    net = net.to(device)
    print('Finish downloading:', str(premodel_file))


################################################
########        LOSS DEFINITION         ########
################################################

class LossDCNet:
    def __init__(self, weights=[1, 1]):
        self.criterion1 = torch.nn.MSELoss()
        self.focalLoss = FocalFrequencyLoss()
        self.weights = weights

    def __call__(self, outputs1, targets1, verbose=False):
        mse = self.criterion1(outputs1, targets1)
        loss = self.focalLoss(outputs1, targets1)

        if verbose:
            print('MSELoss:{:.12f}'.format(mse.item()), end='\t')
            print('FocalLoss:{:.12f}'.format(loss.item()))

        criterion = (self.weights[0] * mse + self.weights[1] * loss)
        return criterion


################################################
########    LOADING TRAINING DATA       ########
################################################
print('***************** Loading training dataset *****************')


trainSet = Dataset_train_edge(Data_path, TrainSize, 1, "seismic", "train")
train_loader = DataLoader(trainSet, batch_size=BatchSize, shuffle=True)
valSet = Dataset_test_edge(Data_path, ValSize, 1, "seismic", "test")
val_loader = DataLoader(valSet, batch_size=BatchSize, shuffle=True)


################################################
########            TRAINING            ########
################################################

print()
print('*******************************************')
print('*******************************************')
print('                Training ...               ')
print('*******************************************')
print('*******************************************')
print()

print('原始地震数据尺寸:%s' % str(DataDim))
print('原始速度模型尺寸:%s' % str(ModelDim))
print('培训规模:%d' % int(TrainSize))
print('培训批次大小:%d' % int(BatchSize))
print('迭代轮数:%d' % int(Epochs))
print('学习率:%.5f' % float(LearnRate))

# Initialization
step = int(TrainSize / BatchSize)
start = time.time()


def train():
    net.train()
    total_loss = 0

    for i, (images, labels, contours_labels) in enumerate(train_loader):

        images = images[0].to(device)
        labels = labels[0].to(device).to(torch.float32)
        contours_labels = contours_labels[0].to(device).to(torch.float32)

        # Zero the gradient buffer
        optimizer.zero_grad()
        # Forward pass
        outputs = net(images, ModelDim)

        criterion_dc = LossDCNet(weights=loss_weight)


        # verbose = (i < 10)
        loss = criterion_dc(outputs, labels, verbose=False)

        if np.isnan(float(loss.item())):
            raise ValueError('loss is nan while training')

        total_loss += loss.item()

        # Loss backward propagation
        loss = loss.to(torch.float32)
        loss.backward()

        # Optimize
        optimizer.step()

    avg_loss = total_loss / len(train_loader) if len(train_loader) > 0 else 0
    return avg_loss


def validate():
    total_loss = 0
    net.eval()
    with torch.no_grad():

        for i, (images, labels, contours_labels, vmodel_max_min) in enumerate(val_loader):

            images = images[0].to(device)
            labels = labels[0].to(device).to(torch.float32)

            outputs = net(images, ModelDim)

            criterion_dc = LossDCNet(weights=loss_weight)
            loss = criterion_dc(outputs, labels, verbose=False)

            total_loss += loss.item()

        avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0
        return avg_loss

train_loss_list = np.array([])
val_loss_list = np.array([])

for epoch in range(Epochs):
    epoch_loss = 0.0
    since = time.time()

    train_loss = train()
    val_loss = validate()

    # Show train and val loss every 1 epoch
    if (epoch % 1) == 0:
        print(f"Epoch: {epoch + 1}, Train loss: {train_loss:.4f}, Val loss: {val_loss:.4f}")
        time_elapsed = time.time() - since
        print('Epoch consuming time: {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))

    # Save net parameters every `SaveEpoch` epochs
    if (epoch + 1) % SaveEpoch == 0:
        if not os.path.exists(train_result_dir):
            os.makedirs(train_result_dir)
        torch.save(net.state_dict(), train_result_dir + ModelName + '_epoch' + str(epoch + 1) + '.pkl')
        print('Trained model saved: %d percent completed' % int((epoch + 1) * 100 / Epochs))

    train_loss_list = np.append(train_loss_list, train_loss)
    val_loss_list = np.append(val_loss_list, val_loss)

# Record the consuming time
time_elapsed = time.time() - start
print('Training complete in {:.0f}m  {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))


SaveTrainResults(train_loss=train_loss_list,
                     val_loss=val_loss_list,
                     SavePath=train_result_dir,
                     ModelName=ModelName,
                     font2=font2,
                     font3=font3)