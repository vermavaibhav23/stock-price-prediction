from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def save_confusion_matrix(cm, labels, outpath):
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure()
    plt.imshow(cm, interpolation='nearest')
    plt.title('Confusion Matrix')
    plt.xticks(np.arange(len(labels)), labels, rotation=45)
    plt.yticks(np.arange(len(labels)), labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'), ha="center", va="center")
    plt.tight_layout()
    plt.xlabel('Predicted')
    plt.ylabel('True')
    fig.savefig(outpath, bbox_inches='tight')
    plt.close(fig)

def save_line_plot(y_true, y_pred, title, outpath):
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure()
    plt.plot(y_true, label='Actual')
    plt.plot(y_pred, label='Predicted')
    plt.title(title)
    plt.legend()
    fig.savefig(outpath, bbox_inches='tight')
    plt.close(fig)

def save_bar(values, labels, title, outpath):
    Path(outpath).parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure()
    plt.bar(labels, values)
    plt.title(title)
    fig.savefig(outpath, bbox_inches='tight')
    plt.close(fig)
