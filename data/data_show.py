import matplotlib.pylab as plt
import matplotlib as mpl
from mpl_toolkits.axes_grid1 import make_axes_locatable

mpl.use('TkAgg')
import numpy as np
import matplotlib.ticker as ticker
import cv2


font21 = {
    'family': 'Times New Roman',
    'weight': 'normal',
    'size': 21,
}


font18 = {
    'family': 'Times New Roman',
    'weight': 'normal',
    'size': 18,
}


def pain_seg_seismic_data(para_seismic_data, output_filename):
    """
    Plotting seismic data images of SEG salt datasets
    :param para_seismic_data:  Seismic data (400 x 301) (numpy)
    :param is_colorbar: Whether to add a color bar (1 means add, 0 is the default, means don't add)
    """
    fig, ax = plt.subplots(figsize=(6.2, 8.1), dpi = 120)
    im = ax.imshow(para_seismic_data, extent=[0, 300, 400, 0], cmap=plt.cm.seismic, vmin=-0.4, vmax=0.44)

    ax.set_xlabel('Position (km)', font21)
    ax.set_ylabel('Time (s)', font21)
    ax.set_xticks(np.linspace(0, 300, 5))
    ax.set_yticks(np.linspace(0, 400, 5))
    ax.set_xticklabels(labels = [0,0.75,1.5,2.25,3.0], size=16)
    ax.set_yticklabels(labels = [0.0,0.50,1.00,1.50,2.00], size=16)

    plt.rcParams['font.size'] = 14      # Set colorbar font size
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("top", size="3%", pad=0.3)
    plt.colorbar(im, ax=ax, cax=cax, orientation='horizontal')
    plt.subplots_adjust(bottom=0.08, top=0.98, left=0.11, right=0.99)
    plt.savefig(output_filename)
    plt.show()


def pain_openfwi_seismic_data(para_seismic_data, output_filename):
    """
    Plotting seismic data images of openfwi dataset
    :param para_seismic_data:   Seismic data (1000 x 70) (numpy)
    """

    data = cv2.resize(para_seismic_data, dsize=(400, 301), interpolation=cv2.INTER_CUBIC)
    fig, ax = plt.subplots(figsize=(6.2, 8.1), dpi = 120)
    im = ax.imshow(data, extent=[0, 0.7, 1.0, 0], cmap=plt.cm.seismic, vmin=-18, vmax=19)

    ax.set_xlabel('Position (km)', font21)
    ax.set_ylabel('Time (s)', font21)
    ax.set_xticks(np.linspace(0, 0.7, 5))
    ax.set_yticks(np.linspace(0, 1.0, 5))
    ax.set_xticklabels(labels=[0, 0.17, 0.35, 0.52, 0.7], size=16)
    ax.set_yticklabels(labels=[0, 0.25, 0.5, 0.75, 1.0], size=16)

    plt.rcParams['font.size'] = 14      # Set colorbar font size
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("top", size="3%", pad=0.3)
    plt.colorbar(im, ax=ax, cax=cax, orientation='horizontal')
    plt.subplots_adjust(bottom=0.08, top=0.98, left=0.11, right=0.99)
    plt.savefig(output_filename)  # 保存图像
    plt.show()
    plt.close()


def plot_ground_truth(num, target, test_result_dir, vmin, vmax):
    fig, ax = plt.subplots(figsize=(5.8, 6), dpi=150)
    im = ax.imshow(target, extent=[0, 0.7, 0.7, 0], vmin=vmin, vmax=vmax)
    ax.set_xlabel('Position (km)', font18)
    ax.set_ylabel('Depth (km)', font18)
    ax.set_xticks(np.linspace(0, 0.7, 8))
    ax.set_yticks(np.linspace(0, 0.7, 8))
    ax.set_xticklabels(labels=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], size=18)
    ax.set_yticklabels(labels=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], size=18)
    plt.rcParams['font.size'] = 14      # Set colorbar font size
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("top", size="3%", pad=0.4)
    cb1 = plt.colorbar(im, ax=ax, cax=cax, orientation='horizontal', format=mpl.ticker.StrMethodFormatter('{x:.0f}'))
    tick_locator = ticker.MaxNLocator(nbins=9)
    cb1.locator = tick_locator
    cb1.set_ticks([np.min(vmin), 0.2*(vmax-vmin)+vmin, 0.4*(vmax-vmin)+vmin,
                   0.6*(vmax-vmin)+vmin, 0.8*(vmax-vmin)+vmin, np.max(vmax)])
    plt.subplots_adjust(bottom=0.11, top=0.97, left=0.12, right=0.97)
    plt.savefig(test_result_dir + 'GT' + str(num) + '.png')
    plt.close(fig)


def plot_seg_prediction_velocity(num, output, test_result_dir, vmin, vmax):
    fig, ax = plt.subplots(figsize=(7.1, 5.2), dpi=150)
    im = ax.matshow(output, cmap='viridis', vmin=vmin, vmax=vmax)
    ax.set_xticks(range(0, 301, 50))
    ax.set_yticks(range(0, 201, 25))
    ax.set_xticklabels(labels=[0.0,0.5,1.0,1.5,2.0,2.5,3.0], size=16)
    ax.set_yticklabels(labels=[0.00,0.25,0.50,0.75,1.00,1.25,1.50,1.75,2.00], size=16)
    ax.set_xlabel('Position (km)', size=16)
    ax.set_ylabel('Depth (km)', size=16)
    plt.rcParams['font.size'] = 14
    ax.tick_params(axis='x', bottom=True, top=False, labelbottom=True, labeltop=False)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("top", size="3%", pad=0.4)
    cb1 = plt.colorbar(im, ax=ax, cax=cax, orientation='horizontal', format=mpl.ticker.StrMethodFormatter('{x:.0f}'))
    tick_locator = ticker.MaxNLocator(nbins=9)
    cb1.locator = tick_locator
    cb1.set_ticks([np.min(vmin), 0.2*(vmax-vmin)+vmin, 0.4*(vmax-vmin)+vmin,
                   0.6*(vmax-vmin)+vmin, 0.8*(vmax-vmin)+vmin, np.max(vmax)])
    plt.subplots_adjust(bottom=0.11, top=0.97, left=0.12, right=0.97)
    plt.savefig(test_result_dir + 'PD' + str(num))
    plt.close('all')


def plot_seg_truth_velocity(num, output, test_result_dir, vmin, vmax):
    fig, ax = plt.subplots(figsize=(7.1, 5.2), dpi=150)
    im = ax.matshow(output, cmap='viridis', vmin=vmin, vmax=vmax)
    ax.set_xticks(range(0, 301, 50))
    ax.set_yticks(range(0, 201, 25))
    ax.set_xticklabels(labels=[0.0,0.5,1.0,1.5,2.0,2.5,3.0], size=16)
    ax.set_yticklabels(labels=[0.00,0.25,0.50,0.75,1.00,1.25,1.50,1.75,2.00], size=16)
    ax.set_xlabel('Position (km)', size=16)
    ax.set_ylabel('Depth (km)', size=16)
    plt.rcParams['font.size'] = 14
    ax.tick_params(axis='x', bottom=True, top=False, labelbottom=True, labeltop=False)
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("top", size="3%", pad=0.4)
    cb1 = plt.colorbar(im, ax=ax, cax=cax, orientation='horizontal', format=mpl.ticker.StrMethodFormatter('{x:.0f}'))
    tick_locator = ticker.MaxNLocator(nbins=9)
    cb1.locator = tick_locator
    cb1.set_ticks([np.min(vmin), 0.2*(vmax-vmin)+vmin, 0.4*(vmax-vmin)+vmin,
                   0.6*(vmax-vmin)+vmin, 0.8*(vmax-vmin)+vmin, np.max(vmax)])
    plt.subplots_adjust(bottom=0.11, top=0.97, left=0.12, right=0.97)
    plt.savefig(test_result_dir + 'GT' + str(num))
    plt.close('all')


def plot_prediction(num, output, test_result_dir, vmin, vmax):
    fig, ax = plt.subplots(figsize=(5.8, 6), dpi=150)
    im = ax.imshow(output, extent=[0, 0.7, 0.7, 0], vmin=vmin, vmax=vmax)
    ax.set_xlabel('Position (km)', font18)
    ax.set_ylabel('Depth (km)', font18)
    ax.set_xticks(np.linspace(0, 0.7, 8))
    ax.set_yticks(np.linspace(0, 0.7, 8))
    ax.set_xticklabels(labels=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], size=18)
    ax.set_yticklabels(labels=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], size=18)
    plt.rcParams['font.size'] = 14      # Set colorbar font size
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("top", size="3%", pad=0.4)
    cb1 = plt.colorbar(im, ax=ax, cax=cax, orientation='horizontal', format=mpl.ticker.StrMethodFormatter('{x:.0f}'))
    tick_locator = ticker.MaxNLocator(nbins=9)
    cb1.locator = tick_locator
    cb1.set_ticks([np.min(vmin), 0.2*(vmax-vmin)+vmin, 0.4*(vmax-vmin)+vmin,
                   0.6*(vmax-vmin)+vmin, 0.8*(vmax-vmin)+vmin, np.max(vmax)])
    plt.subplots_adjust(bottom=0.11, top=0.97, left=0.12, right=0.97)
    plt.savefig(test_result_dir + 'PD' + str(num) + '.png')
    plt.close(fig)


def pain_openfwi_velocity_model(para_velocity_model):
    """
    Plotting seismic data images of openfwi dataset
    :param para_velocity_model: Velocity model (70 x 70) (numpy)
    :return:
    """
    fig, ax = plt.subplots(figsize=(5.8, 6), dpi=150)
    im = ax.imshow(para_velocity_model, extent=[0, 0.7, 0.7, 0])

    ax.set_xlabel('Position (km)', font18)
    ax.set_ylabel('Depth (km)', font18)

    ax.set_xticks(np.linspace(0, 0.7, 8))
    ax.set_yticks(np.linspace(0, 0.7, 8))
    ax.set_xticklabels(labels=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], size=18)
    ax.set_yticklabels(labels=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], size=18)

    plt.rcParams['font.size'] = 14      # Set colorbar font size
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("top", size="3%", pad=0.35)
    plt.colorbar(im, ax=ax, cax=cax, orientation='horizontal', format = mpl.ticker.StrMethodFormatter('{x:.0f}'))
    plt.savefig('curveVelB.png')
    plt.subplots_adjust(bottom=0.10, top=0.95, left=0.13, right=0.95)
    plt.show()

def plot_velocity_image(num, output1, output2, output3, output4, target, test_result_dir, vmin, vmax):
    fig = plt.figure(figsize=(12, 6))
    column_index = 35
    pixel_values1, pixel_values2, pixel_values3, pixel_values4, pixel_values7 = [], [], [], [], []
    for y in range(output1.shape[0]):
        pixel_value1 = output1[y, column_index]
        pixel_value2 = output2[y, column_index]
        pixel_value3 = output3[y, column_index]
        pixel_value4 = output4[y, column_index]

        pixel_value7 = target[y, column_index]
        pixel_values1.append(pixel_value1)
        pixel_values2.append(pixel_value2)
        pixel_values3.append(pixel_value3)
        pixel_values4.append(pixel_value4)

        pixel_values7.append(pixel_value7)
    plt.plot(pixel_values7, color='orange', linewidth=2, label='Ground Truth')
    plt.plot(pixel_values4, color='purple', linewidth=2, label='DCNet')
    plt.plot(pixel_values3, color='green', linewidth=2, label='DD-Net70')
    plt.plot(pixel_values2, color='blue', linewidth=2, label='InversionNet')
    plt.plot(pixel_values1, color='red', linewidth=2, label='MCFWI')

    plt.legend(fontsize=21)
    plt.rcParams['font.size'] = 14
    plt.xticks(range(0, 80, 10), fontsize=18)
    ticks = [np.min(vmin), 0.2*(vmax-vmin)+vmin, 0.4*(vmax-vmin)+vmin,
                0.6*(vmax-vmin)+vmin, 0.8*(vmax-vmin)+vmin, np.max(vmax)]
    tick_labels = [int(tick) for tick in ticks]
    plt.yticks(ticks, tick_labels, fontsize=18)

    plt.xlabel('Depth (m)', font21)
    plt.ylabel('Velocity (m/s)', font21)
    plt.subplots_adjust(bottom=0.13, top=0.97, left=0.13, right=0.97)
    plt.savefig(test_result_dir + 'PDD' + str(num) + '.png', dpi=600)
    plt.close(fig)


if __name__ == '__main__':

    seismic_curvevelB = np.load("D:/Data/OpenFWI/CurveVelB/test_data/seismic/seismic1.npy")

    vmodel_curveVelB = np.load("D:/Data/OpenFWI/CurveVelB/test_data/vmodel/model1.npy")


    pain_openfwi_seismic_data(seismic_curvevelB[71, 2, :, :], output_filename='noise.png')


