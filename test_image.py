from argparse import ArgumentParser
import numpy as np
import torch
import torch.nn as nn
from torchvision.transforms import ToTensor, Compose, Resize
from model_cnn import SimpleCNN
import cv2


def get_args():
    parse = ArgumentParser(description="CNN inference")
    parse.add_argument("--image-path", "-p", type=str, default=None)
    parse.add_argument("--image-size", "-i", type=int, default=224, help="Image size")
    parse.add_argument("--checkpoint", "-c", type=str, default="trained-models/best_cnn.pt")
    args = parse.parse_args()
    return args


if __name__ == '__main__':
    args = get_args()
    categories = ["with_mask","without_mask"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleCNN(num_classes=10).to(device)

    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint)
        model.load_state_dict(checkpoint["model"])
    else:
        print("No checkpoint found!")
        exit(0)
    model.eval()

    ori_image = cv2.imread(args.image_path)
    image = cv2.cvtColor(ori_image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (args.image_size, args.image_size))
    image = np.transpose(image, (2, 0, 1)) / 255.0
    image = image[None, :, :, :]
    image = torch.from_numpy(image).to(device).float()
    softmax = nn.Softmax()
    with torch.no_grad():
        output = model(image)
        probs = softmax(output)

    max_idx = torch.argmax(probs)
    predicted_class = categories[max_idx]
    print("The test image is about:{} with confident score of {}".format(predicted_class, probs[0, max_idx]))
    cv2.imshow("{}:{:.2f}%".format(predicted_class, probs[0, max_idx]*100), ori_image)
    cv2.waitKey(0)