import torch.optim
from dataset_facemask import FaceMark_Dataset
from model_cnn import SimpleCNN
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor, Compose, Resize, RandomAffine, ColorJitter
import torch.nn as nn
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from argparse import ArgumentParser
from tqdm.autonotebook import tqdm
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import matplotlib.pyplot as plt
import shutil
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
#cd "D:\HocPython\deep learning\Computer Vision\Face Mask Detection Project"
def plot_confusion_matrix(writer, cm, class_names, epoch):
    figure = plt.figure(figsize=(20, 20))

    # vẽ heatmap confusion matrix
    plt.imshow(cm, interpolation='nearest', cmap="ocean")
    plt.title("Confusion matrix")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    # chuẩn hoá theo từng dòng
    cm = np.around(cm.astype('float') / cm.sum(axis=1)[:, np.newaxis], decimals=2)

    # hiển thị số trong từng ô
    threshold = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            plt.text(j, i, cm[i, j], horizontalalignment="center", color=color)

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    # ghi vào TensorBoard
    writer.add_figure('confusion_matrix', figure, epoch)

def get_args():
    parse = ArgumentParser(description="CNN trainning")
    parse.add_argument("--root", "-r", type=str, default="./data", help="Root of the datasets")
    parse.add_argument("--epochs", "-e", type=int, default=20, help="Number of epochs")
    parse.add_argument("--batch-size", "-b", type=int, default=32, help="Batch size")
    parse.add_argument("--image-size", "-i", type=int, default=224, help="Image size")
    parse.add_argument("--logging", "-l", type=str, default="tensorboard")
    parse.add_argument("--trained-models", "-t", type=str, default="trained-models")
    parse.add_argument("--checkpoint", "-c", type=str, default=None)
    args = parse.parse_args()
    return args

if __name__ == '__main__':
    args = get_args()

    train_transform = Compose([
        RandomAffine(
            degrees=(-5, 5),
            translate=(0.15, 0.15),
            scale=(0.85, 1.15),
            shear=10
        ),
        ColorJitter(
            brightness=0.5,
            contrast=0.5,
            saturation=0.25,
            hue=0.05
        ),
        Resize((args.image_size, args.image_size)),
        ToTensor(),
    ])
    test_transform = Compose([
        Resize((args.image_size, args.image_size)),
        ToTensor(),
    ])

    train_dataset = FaceMark_Dataset(root=args.root, train=True, transform=train_transform)
    train_dataloader = DataLoader(
        dataset=train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True
    )

    test_dataset = FaceMark_Dataset(root=args.root, train=False, transform=test_transform)
    test_dataloader = DataLoader(
        dataset=test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        drop_last=False
    )

    # reset thư mục tensorboard nếu đã tồn tại
    if os.path.isdir(args.logging):
        shutil.rmtree(args.logging)

    # tạo thư mục lưu model
    if not os.path.isdir(args.trained_models):
        os.mkdir(args.trained_models)

    writer = SummaryWriter(args.logging)

    # số batch trong mỗi epoch
    num_inter = len(train_dataloader)

    # dùng GPU nếu có
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # tạo model CNN
    model = SimpleCNN(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    # ---------------------------------------------------------
    # Nếu có checkpoint thì load lại model
    # ---------------------------------------------------------
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint)
        start_epoch = checkpoint["epoch"]
        best_accuracy = checkpoint["best_accuracy"]
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
    else:
        start_epoch = 0
        best_accuracy = -1.0

    if torch.cuda.is_available():
        model.train()

    # ---------------------------------------------------------
    # Vòng lặp train qua từng epoch
    # ---------------------------------------------------------
    for epoch in range(start_epoch, args.epochs):
        model.train()
        progress_bar = tqdm(train_dataloader, colour="cyan")

        for iter, (images, labels) in enumerate(progress_bar):
            images = images.to(device)
            labels = labels.to(device)

            # forward
            outputs = model(images)
            loss_value = criterion(outputs, labels)

            # cập nhật thanh progress
            progress_bar.set_description(
                "Epoch {}/{}. Iteration {}/{}. Loss {:.3f}".format(
                    epoch + 1, args.epochs, iter + 1, num_inter, loss_value))

            writer.add_scalar("Train/Loss", loss_value, epoch * num_inter + iter)

            # backward
            optimizer.zero_grad()
            loss_value.backward()
            optimizer.step()

        # ---------------------------------------------------------
        # Đánh giá sau mỗi epoch
        # ---------------------------------------------------------
        model.eval()
        all_labels = []
        all_predictions = []

        for iter, (images, labels) in enumerate(test_dataloader):
            all_labels.extend(labels)

            images = images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                prediction = model(images)
                indices = torch.argmax(prediction.cpu(), dim=1)
                all_predictions.extend(indices)
                loss_value = criterion(prediction, labels)

        # convert labels → int
        all_label = [label.item() for label in all_labels]
        all_predictions = [prediction.item() for prediction in all_predictions]

        # vẽ confusion matrix
        plot_confusion_matrix(
            writer,
            confusion_matrix(all_label, all_predictions),
            class_names=test_dataset.categories,
            epoch=epoch
        )

        # tính accuracy
        accuracy = accuracy_score(all_label, all_predictions)
        print("Epoch {}: Accuracy: {}".format(epoch + 1, accuracy))
        writer.add_scalar("Val/Accuracy", accuracy, epoch)

        # lưu checkpoint last
        checkpoint = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict()
        }
        torch.save(checkpoint, "{}/last_cnn.pt".format(args.trained_models))

        # lưu best model
        if accuracy > best_accuracy:
            checkpoint = {
                "epoch": epoch + 1,
                "best_accuracy": best_accuracy,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict()
            }
            torch.save(checkpoint, "{}/best_cnn.pt".format(args.trained_models))
            best_accuracy = accuracy
