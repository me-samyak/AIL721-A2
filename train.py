import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import time
import sys
import os

class ResidualBlock(nn.Module):
    def __init__(self, input_channels,output_channels,identity_downsample=None, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels,output_channels,kernel_size=3,stride=stride,padding=1,bias=False,)
        self.bn1 = nn.BatchNorm2d(output_channels)
        self.conv2 = nn.Conv2d(output_channels,output_channels,kernel_size=3,stride=1,padding=1,bias=False,)
        self.bn2 = nn.BatchNorm2d(output_channels)
        self.relu = nn.ReLU()
        self.identity_downsample = identity_downsample

    def forward(self, x):
        identity = x.clone()
        # print('x shape start',x.shape)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)

        if self.identity_downsample is not None:
            identity = self.identity_downsample(identity)
        # print('x shape',x.shape)
        # print('identity shape',identity.shape)
        x = x + identity
        x = self.relu(x)
        return x


class ResNet(nn.Module):
    def __init__(self,ResidualBlock, layers_list, channels_list, image_channels, num_classes):
        super(ResNet, self).__init__()
        self.res_block=ResidualBlock
        self.layer_list=layers_list
        self.channels_list=channels_list
        self.image_channels=image_channels
        self.num_classes=num_classes

        self.conv1 = nn.Conv2d(self.image_channels, self.channels_list[0], kernel_size=3, stride=1, padding=1,bias=False)######### do i need to keep bias? 
        self.batchnorm_1 = nn.BatchNorm2d(self.channels_list[0])
        self.relu = nn.ReLU()

        self.layer1 = self.hidden_layer(self.res_block, self.layer_list[0], self.channels_list[0], self.channels_list[0], downsample_required=False, stride=1)
        self.layer2 = self.hidden_layer(self.res_block, self.layer_list[1], self.channels_list[0], self.channels_list[1], downsample_required=True, stride=2)
        self.layer3 = self.hidden_layer(self.res_block, self.layer_list[2], self.channels_list[1], self.channels_list[2], downsample_required=True, stride=2)

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fully_connected = nn.Linear(channels_list[2], num_classes)

        # print(self.layer3[-1].conv2)

    def forward(self, x):
        x = self.conv1(x)
        x = self.batchnorm_1(x)
        x = self.relu(x)
        # print(x.shape)
        # x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        # x = self.layer4(x)
        # print(x.shape)
        x = self.avg_pool(x)
        # print(x.shape)
        x = x.reshape(x.shape[0], -1)
        # print(x.shape)
        x = self.fully_connected(x)
        # print(x.shape)
        return x

    def hidden_layer(self,res_block, num_residual_blocks,num_input_channels,num_output_channels, downsample_required, stride):
        identity_downsample = None
        layers = []
        if downsample_required == True:
            identity_downsample = nn.Sequential(
                nn.Conv2d(num_input_channels,num_output_channels,kernel_size=1,stride=stride,bias=False),
                nn.BatchNorm2d(num_output_channels),
            )

        layers.append(res_block(num_input_channels, num_output_channels, identity_downsample, stride))
        for i in range(num_residual_blocks - 1):
            layers.append(res_block(num_output_channels, num_output_channels))

        return nn.Sequential(*layers)


if __name__ == "__main__":
    train_images=sys.argv[1]
    model_path=sys.argv[2]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = {
        'train': train_images,
        # 'valid': './Butterfly/valid'
    }
    
    data_transforms = {
    'train': transforms.Compose([
        transforms.Pad(4),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
    ]),
    # 'valid': transforms.Compose([
    #     transforms.Resize((224, 224)),
    #     transforms.ToTensor()
    #     # transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
    # ])  
    }

    datasets_dict={}
    folder_list=['train',]########################################
    for x in folder_list:
        datasets_dict[x]=datasets.ImageFolder(root=data_dir[x],transform=data_transforms[x])

    
    dataloaders = {}
    for x in folder_list:
        dataloaders[x] = DataLoader(datasets_dict[x],batch_size=64,num_workers=4,shuffle=(x == 'train'))

    for x in folder_list:
        print(f"{x} dataset size: {len(datasets_dict[x])}")

    n=2
    r=100
    layers=[n,n,n]
    channels=[32,64,128]
    model = ResNet(ResidualBlock,layers,channels,image_channels=3, num_classes=r).to(device)
    loss_function=nn.CrossEntropyLoss()
    optimizer=torch.optim.SGD(model.parameters(), lr=0.1, weight_decay=1e-4, momentum=0.9)
    n_epochs=50
    start_time=time.time()
    for epoch in range(n_epochs):
        print(f"epoch {epoch}")
        train_loss = 0
        correct_pred = 0
        total_samples = 0
        model.train()

        train_preds = []
        train_true = []
        
        for idx, batch in enumerate(dataloaders['train']):
            # print(idx, len(batch[0]))
            optimizer.zero_grad()
            images, labels = batch
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = loss_function(outputs, labels)
            train_loss+=loss.item()
            loss.backward()
            optimizer.step()

            _, preds = outputs.max(1)
            correct_pred += torch.eq(preds, labels).sum().item()
            total_samples += labels.size(0)

            train_preds.append(preds.cpu().numpy())
            train_true.append(labels.cpu().numpy())

        train_preds = np.concatenate(train_preds)
        train_true = np.concatenate(train_true)
        train_f1 = f1_score(train_true, train_preds, average='macro')
        print(f"epoch: {epoch}/{n_epochs} || train loss: {train_loss/total_samples:.4f} || accuracy: {correct_pred}/{total_samples} || f1 score: {train_f1:.4f}")

        ######################### Code for Val ################################

        # model.eval()
        # correct_pred = 0
        # total_samples = 0
        # val_loss = 0
        # val_preds = []
        # val_true = []
        
        # # feature_list = []
        # for idx, batch in enumerate(dataloaders['valid']):
            
        #     images, labels = batch
        #     images = images.to(device)
        #     labels = labels.to(device)

        #     outputs = model(images)

        #     loss = loss_function(outputs, labels)        
        #     val_loss+=loss.item()

        #     _, preds = outputs.max(1)
        #     correct_pred += torch.eq(preds, labels).sum().item()
        #     total_samples += labels.size(0)

        #     val_preds.append(preds.cpu().numpy())
        #     val_true.append(labels.cpu().numpy())
            
        # val_preds = np.concatenate(val_preds)
        # val_true = np.concatenate(val_true)
        # val_f1 = f1_score(val_true, val_preds, average='macro')
        # print(f"epoch {epoch}/{n_epochs} || val loss: {val_loss/total_samples:.4f} || accuracy: {correct_pred}/{total_samples} || f1 score: {val_f1:.4f}")

    end_time=time.time()
    print(f"training time: {end_time-start_time}")
    print('_sd_lr_0.1_mom_0.9_batch_size=64_weightdecay_1e-4_transform_50epochs.pth')
    model_path = os.path.join(model_path, 'resnet_model.pth')
    torch.save(model.state_dict(), model_path)
    print("model saved to:", model_path)

    
    



