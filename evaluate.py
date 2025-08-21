import sys
import torch
import torch.nn as nn
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
import os
from PIL import Image
import pandas as pd
from train import ResNet,ResidualBlock


def generate_masks(heatmap_gradcam, heatmap_guided_backprop, method="median", percentile=50):

    target_dim = heatmap_guided_backprop.shape 
    gradcam_tensor = torch.tensor(heatmap_gradcam, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    gradcam_tensor = torch.nn.functional.interpolate(gradcam_tensor, size=target_dim, mode='bilinear', align_corners=False)
    upscaled_gradcam = gradcam_tensor.squeeze().numpy()

    fused_mask = upscaled_gradcam * heatmap_guided_backprop

    if method == "mean":
        threshold = np.mean(fused_mask)
    elif method == "median":
        threshold = np.median(fused_mask)
    elif method == "percentile":
        threshold = np.percentile(fused_mask, percentile)
    
    binary_mask = (fused_mask > threshold).astype(np.int32)
    
    return binary_mask


def guided_backprop(model, input_image):
    model.eval()
    def relu_backward_hook(module, grad_input, grad_out):
        modified_gradients = []
        for gradient in grad_input:
            positive_gradient = torch.clamp(gradient, min=0.0)
            modified_gradients.append(positive_gradient)
        
        return tuple(modified_gradients)
    hooks = []
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            hook_handle = module.register_full_backward_hook(relu_backward_hook)
            hooks.append(hook_handle)

    input_image.requires_grad = True
    output = model(input_image)
    target_class = output.argmax(dim=1).item()
    
    model.zero_grad()
    one_hot_output = torch.zeros_like(output)
    one_hot_output[0][target_class] = 1
    output.backward(gradient=one_hot_output)
    guided_grads = input_image.grad.data.cpu().numpy()[0]

    for hook in hooks:
        hook.remove()

    heatmap = np.sum(np.abs(guided_grads), axis=0)

    minimum=heatmap.min()
    _range=heatmap.max()-heatmap.min()
    heatmap = (heatmap - minimum) / (_range + 1e-9)

    return heatmap


def compute_gradcam(model, input_tensor):
    model.eval()
    storage = {'activations': None,'gradients': None}

    def forward_hook(module, input, output):
        storage['activations'] = output 

    def backward_hook(module, grad_input, grad_output):
        storage['gradients'] = grad_output[0] 

    target_layer = model.layer3[-1].conv2

    forward_hook = target_layer.register_forward_hook(forward_hook)
    backward_hook = target_layer.register_full_backward_hook(backward_hook)
    
    output = model(input_tensor)
    
    target_class = output.argmax(dim=1).item()
    
    model.zero_grad()
    one_hot = torch.zeros_like(output)
    one_hot[0][target_class]=1
    output.backward(gradient=one_hot, retain_graph=True)
    
    forward_hook.remove()
    backward_hook.remove()
    
    pooled_gradients = torch.mean(storage['gradients'], dim=[2, 3], keepdim=True)
    weighted_activations = storage['activations'] * pooled_gradients

    heatmap = torch.sum(weighted_activations, dim=1, keepdim=True)
    heatmap = torch.nn.functional.relu(heatmap) 
    
    minimum=heatmap.min()
    _range=heatmap.max()-heatmap.min()
    heatmap = (heatmap - minimum) / (_range + 1e-9)

    heatmap = heatmap.squeeze()
    heatmap = heatmap.cpu().detach().numpy()
    
    return heatmap




def preprocess_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
    ])
    image = Image.open(image_path).convert("RGB")
    image= transform(image).unsqueeze(0)
    return image

    
def load_model(model_path,device):
    n = 2  
    r = 100  
    layers = [n, n, n]
    channels = [32, 64, 128]
    model = ResNet(ResidualBlock, layers, channels, image_channels=3, num_classes=r).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def evaluate(model, test_images, output_csv="predictions.csv", masks_folder="seg_maps"):
    os.makedirs(masks_folder, exist_ok=True)  
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images=[]
    for file in os.listdir(test_images):
        images.append(file)
    """
    ############################ code for name_dict generation ##################################
    # image_files = [f for f in os.listdir(test_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    # input_root = "/kaggle/input/butterfly/Butterfly/train"
    # names=[]
    # for class_name in os.listdir(input_root):
    #     names.append(class_name)
    # names.sort()
    # final_pred={}
    # for i,name in enumerate(names):
    #     final_pred[i]=name
    # print(final_pred)"
    """
    name_dict={
        0: 'ADONIS', 1: 'AFRICAN GIANT SWALLOWTAIL', 2: 'AMERICAN SNOOT', 3: 'AN 88',
         4: 'APPOLLO', 5: 'ARCIGERA FLOWER MOTH', 6: 'ATALA', 7: 'ATLAS MOTH', 
         8: 'BANDED ORANGE HELICONIAN', 9: 'BANDED PEACOCK', 10: 'BANDED TIGER MOTH',
         11: 'BECKERS WHITE', 12: 'BIRD CHERRY ERMINE MOTH', 13: 'BLACK HAIRSTREAK', 
         14: 'BLUE MORPHO', 15: 'BLUE SPOTTED CROW', 16: 'BROOKES BIRDWING', 17: 'BROWN ARGUS',
         18: 'BROWN SIPROETA', 19: 'CABBAGE WHITE', 20: 'CAIRNS BIRDWING', 21: 'CHALK HILL BLUE',
         22: 'CHECQUERED SKIPPER', 23: 'CHESTNUT', 24: 'CINNABAR MOTH', 25: 'CLEARWING MOTH', 26: 
         'CLEOPATRA', 27: 'CLODIUS PARNASSIAN', 28: 'CLOUDED SULPHUR', 29: 'COMET MOTH',
         30: 'COMMON BANDED AWL', 31: 'COMMON WOOD-NYMPH', 32: 'COPPER TAIL', 33: 'CRECENT',
         34: 'CRIMSON PATCH', 35: 'DANAID EGGFLY', 36: 'EASTERN COMA', 37: 'EASTERN DAPPLE WHITE',
         38: 'EASTERN PINE ELFIN', 39: 'ELBOWED PIERROT', 40: 'EMPEROR GUM MOTH', 41: 'GARDEN TIGER MOTH', 
         42: 'GIANT LEOPARD MOTH', 43: 'GLITTERING SAPPHIRE', 44: 'GOLD BANDED', 45: 'GREAT EGGFLY', 
         46: 'GREAT JAY', 47: 'GREEN CELLED CATTLEHEART', 48: 'GREEN HAIRSTREAK', 49: 'GREY HAIRSTREAK',
         50: 'HERCULES MOTH', 51: 'HUMMING BIRD HAWK MOTH', 52: 'INDRA SWALLOW', 53: 'IO MOTH', 
         54: 'Iphiclus sister', 55: 'JULIA', 56: 'LARGE MARBLE', 57: 'LUNA MOTH', 58: 'MADAGASCAN SUNSET MOTH',
         59: 'MALACHITE', 60: 'MANGROVE SKIPPER', 61: 'MESTRA', 62: 'METALMARK', 63: 'MILBERTS TORTOISESHELL', 
         64: 'MONARCH', 65: 'MOURNING CLOAK', 66: 'OLEANDER HAWK MOTH', 67: 'ORANGE OAKLEAF', 68: 'ORANGE TIP',
         69: 'ORCHARD SWALLOW', 70: 'PAINTED LADY', 71: 'PAPER KITE', 72: 'PEACOCK', 73: 'PINE WHITE', 
         74: 'PIPEVINE SWALLOW', 75: 'POLYPHEMUS MOTH', 76: 'POPINJAY', 77: 'PURPLE HAIRSTREAK',
         78: 'PURPLISH COPPER', 79: 'QUESTION MARK', 80: 'RED ADMIRAL', 81: 'RED CRACKER', 
         82: 'RED POSTMAN', 83: 'RED SPOTTED PURPLE', 84: 'ROSY MAPLE MOTH', 85: 'SCARCE SWALLOW', 
         86: 'SILVER SPOT SKIPPER', 87: 'SIXSPOT BURNET MOTH', 88: 'SLEEPY ORANGE', 89: 'SOOTYWING',
         90: 'SOUTHERN DOGFACE', 91: 'STRAITED QUEEN', 92: 'TROPICAL LEAFWING', 93: 'TWO BARRED FLASHER', 
         94: 'ULYSES', 95: 'VICEROY', 96: 'WHITE LINED SPHINX MOTH', 97: 'WOOD SATYR', 
         98: 'YELLOW SWALLOW TAIL', 99: 'ZEBRA LONG WING'
    }
    predictions = []
    method="median"
    percentile=50
    for image_name in images:
        image_path = os.path.join(test_images, image_name)
        image = preprocess_image(image_path).to(device)
        
        with torch.no_grad():
            output = model(image)
            prediction = torch.argmax(output, dim=1)  
            final_pred=name_dict[prediction.item()]
        
        masks_path = os.path.join(masks_folder, image_name)
        gradcam=compute_gradcam(model,image)
        g_backprop=guided_backprop(model,image)
        mask=generate_masks(gradcam,g_backprop,method,percentile)
        mask = Image.fromarray((mask * 255).astype("uint8"))
        mask.save(masks_path)
        
        predictions.append({"image_name": image_name, "label": final_pred})
    
    df = pd.DataFrame(predictions)
    df.to_csv(output_csv, index=False)

if __name__ == "__main__":
    model_path=sys.argv[1]
    test_images=sys.argv[2]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=load_model(model_path,device)
    model.to(device)
    model.eval()
    evaluate(model, test_images)

    