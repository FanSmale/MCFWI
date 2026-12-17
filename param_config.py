####################################################
####             MAIN PARAMETERS                ####
####################################################

# choose the dataset
SEGSimulateData = False # True
SEGSaltData = False
OpenFWI = True
Marmousi = False
DataSet = "CurveFaultA/"  # CurveVelA/B  FlatFaultA  FlatVelA   CurveFaultA/B  SEGSaltData  SEGSimulation  marmousi_70_70/

# choose the network
NetworkName = 'DCNet'  # DD_Net DD_Net70 FCNVMB InversionNet AMFMS AMFMS_SEG ABA-FWI ABA-FWI+ VelocityGAN TU-Net TU-Net-SEG HiSpec MCFWI DCNet

# whether to use and train the model
ReUse = False # If False always re-train a network. True False

if OpenFWI or Marmousi:
    DataDim = [1000, 70]  # Dimension of original one-shot seismic data
    ModelDim = [70, 70]  # Dimension of one velocity model
    InChannel = 5  # Source numbers
    OutChannel = 1  # Number of channels in the output velocity model

elif SEGSaltData or SEGSimulateData:
    DataDim = [400, 301]  # Dimension of original one-shot seismic data
    ModelDim = [201, 301]  # Dimension of one velocity model
    InChannel = 29  # Source numbers
    OutChannel = 1  # Number of channels in the output velocity model

dh = 10  # Space interval

####################################################
####             NETWORK PARAMETERS             ####
####################################################

if NetworkName == "InversionNet":
    LearnRate = 1e-4

else:
    LearnRate = 1e-3


if DataSet == "FlatVelA/" or DataSet == "CurveVelA/" or DataSet == "CurveVelB/":
    Epochs = 100
    TrainSize = 24000  # 24000 5000
    ValSize = 0 # 1000
    TestSize = 6000
    TestBatchSize = 10
    BatchSize = 20  # Number of batch size  20
    SaveEpoch = 10
    loss_weight = [1, 0.01]
elif DataSet == "FlatFaultA/" or DataSet == "CurveFaultA/" or DataSet == "CurveFaultB/":
    Epochs = 100
    TrainSize = 48000  # 24000
    ValSize = 0 # 1000
    TestSize = 6000
    TestBatchSize = 10
    BatchSize = 20  # Number of batch size
    SaveEpoch = 10
    loss_weight = [1, 0.01]
elif DataSet == "SEGSaltData/":
    Epochs = 60
    TrainSize = 130
    ValSize = 2
    TestSize = 10
    TestBatchSize = 1
    BatchSize = 10  # Number of batch size
    SaveEpoch = 10
    loss_weight = [1, 1e6]
elif DataSet == "SEGSimulation/":
    Epochs = 110
    TrainSize = 1600  # 1600
    ValSize = 10
    TestSize = 100
    TestBatchSize = 2
    BatchSize = 20  # Number of batch size 10
    SaveEpoch = 10
    loss_weight = [1, 1e6]
elif DataSet == "marmousi_70_70/":
    Epochs = 100
    TrainSize = 30926  # 30926
    ValSize = 0 # 500
    TestSize = 328
    TestBatchSize = 1
    BatchSize = 20  # Number of batch size
    SaveEpoch = 10
    loss_weight = [1, 0.01]
