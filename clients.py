
import torch
import torch.nn as nn
import numpy as np
from collections import Counter
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score

class RegularDataset(torch.utils.data.Dataset):
    def __init__(self, data, label):
        self.data = data
        self.label = label

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        label = self.label[idx]
        data = torch.from_numpy(self.data[idx]).float()
            
        return data, label
    
class Client():
    def __init__(self, client_config:dict):
        # client config as dict to make configuration dynamic
        # you can call with:
        # Client(client_config={
        #    "id": client id,
        #    "device": device used to train
        #    "train_data": Tensordataset consisting of feature and label
        #    "batch_size": the batch size    
        #})
        self.id = client_config["id"]
        
        self.raw_data = client_config["train_features"]
        self.raw_label = client_config["train_labels"]
        self.client_config = client_config

        self.train_dataset = RegularDataset(client_config["train_features"], client_config["train_labels"])
        self.train_loader = torch.utils.data.DataLoader(self.train_dataset, batch_size=client_config["batch_size"], shuffle=True, drop_last=client_config['drop_last'])
        
        self.test_dataset = RegularDataset(client_config["test_features"], client_config["test_labels"])
        self.test_loader = torch.utils.data.DataLoader(self.test_dataset, batch_size=client_config["batch_size"], shuffle=True)
        
        # get the number of data in each classes
        self.class_num_list = np.array([0] * self.client_config["n_class"])
        for cls_idx in range(len(self.class_num_list)):
            self.class_num_list[cls_idx] = np.count_nonzero(self.raw_label == cls_idx)
               
        self.device = client_config["device"]
        self.embed_model= client_config["embed_model"]
        self.classifier = client_config["classifier"]
            
        self.label_size = Counter(self.raw_label)
        
    def __len__(self):
        """Return a total size of the client's local data."""
        return len(self.train_loader.sampler)
    
    def create_optimizer(self, parameters, lr, weight_decay=0.0, momentum=0.9):
        if self.client_config["optimizer"] == 'sgd':
            opt = torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay, momentum=momentum)
        elif self.client_config["optimizer"] == 'adam':
            opt = torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
        return opt
    
    def fedprox_train(self,
                      local_epoch, lr,
                      global_embed_model,
                      global_classifier,
                      mu=0.1,
                      train_dataloader=None,
                      embed_model=None,
                      classifier=None):
        
        """Train the local model on the local dataset."""
        if train_dataloader is None:
            train_dataloader = self.train_loader
        if embed_model is None:
            embed_model = self.embed_model
            classifier = self.classifier
        
        criterion = nn.CrossEntropyLoss()
        opt = self.create_optimizer(list(embed_model.parameters()) + list(classifier.parameters()), lr=lr)
        
        embed_model.to(self.device)
        classifier.to(self.device)
        embed_model.train()
        classifier.train()
        
        global_embed_model.to(self.device)
        global_classifier.to(self.device)
        
        global_weight_collector = list(global_embed_model.parameters())
        global_classifier_collector = list(global_classifier.parameters())
        
        overall_loss = 0.0
        for epoch in range(local_epoch):
            train_loss =0.0
            
            for data,target in train_dataloader:
                
                ## move data to device
                data, target = data.float().to(self.device), target.long().to(self.device)
                
                opt.zero_grad()
                embeddings = embed_model(data)
                prediction = classifier(embeddings)
                loss = criterion(prediction, target)
                
                reg = 0.0
                for param_index, param in enumerate(embed_model.parameters()):
                    reg += ( (mu/2.0) * torch.norm(
                        (param-global_weight_collector[param_index])) **2 )
                for param_index, param in enumerate(classifier.parameters()):
                    reg += ( (mu/2.0) * torch.norm(
                        (param-global_classifier_collector[param_index])) **2 )
                loss += reg
                
                loss.backward()
                nn.utils.clip_grad_norm_( list(embed_model.parameters())+list(classifier.parameters()), 8 )
                opt.step()
                
                train_loss += loss.item()*data.size(0)
                    
            train_loss = train_loss/len(self.train_loader.sampler)
            overall_loss += train_loss
            
        overall_loss = overall_loss / local_epoch
        embed_model.to("cpu")
        classifier.to("cpu")
        
        return overall_loss
    
    def solo_train(self, 
                   local_epoch, lr, 
                   embed_model=None, classifier=None, 
                   train_dataloader=None):
        
        """Train the local model on the local dataset."""
        if train_dataloader is None:
            train_dataloader = self.train_loader
        if embed_model is None:
            embed_model = self.embed_model
            classifier = self.classifier
        
        criterion = nn.CrossEntropyLoss()
        opt = self.create_optimizer(list(embed_model.parameters()) + list(classifier.parameters()), lr=lr)
        
        embed_model.to(self.device)
        classifier.to(self.device)
        embed_model.train()
        classifier.train()
        
        overall_loss = 0.0
        for epoch in range(local_epoch):
            train_loss = 0.0
            for data,target in train_dataloader:
                ## move data to device
                data, target = data.float().to(self.device), target.long().to(self.device)
                
                opt.zero_grad()
                embeddings = embed_model(data)
                prediction = classifier(embeddings)

                loss = criterion(prediction, target)
                loss.backward()
                
                nn.utils.clip_grad_norm_( list(embed_model.parameters())+list(classifier.parameters()), 8 )
                opt.step()
                train_loss += loss.item()*data.size(0)
                    
            train_loss = train_loss/len(self.train_loader.sampler)
            overall_loss += train_loss
            
        overall_loss = overall_loss / local_epoch
        embed_model.to("cpu")
        classifier.to("cpu")
        
        return overall_loss

def test(global_embed_model, global_classifier, testloader,
         num_class=None, get_confusion_matrix=False, device='cpu'):
    
    """Validate the network on the entire test set."""
    criterion = nn.CrossEntropyLoss()
    loss = 0.0
    
    global_embed_model.to(device)
    global_embed_model.eval()
    global_classifier.to(device)
    global_classifier.eval()
    
    y_true = []
    y_pred = []
    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(testloader):
            data, labels = x.float().to(device), y.long().to(device)
            
            embeddings = global_embed_model(data)
            prediction = global_classifier(embeddings)

            loss += criterion(prediction, labels).item()
            softmax_out = torch.softmax(prediction, dim=1)
            _, predicted = torch.max(softmax_out, 1)
            # appending
            y_pred.extend(predicted.cpu().detach().numpy())
            y_true.extend(labels.cpu().detach().numpy())
    
    loss = loss / len(testloader)
    global_embed_model.to("cpu")  # move model back to CPU
    global_classifier.to("cpu")
    
    # convert tensors to numpy arrays
    y_true = np.array(y_true,dtype=np.int64)
    y_pred = np.array(y_pred,dtype=np.int64)

    # calculate accuracy
    acc = accuracy_score(y_true, y_pred)
    # calculate precision
    precision = precision_score(y_true, y_pred, average='macro')
    # calculate recall
    recall = recall_score(y_true, y_pred, average='macro')
    # calculate F1-score
    f1 = f1_score(y_true, y_pred, average='macro')

    results = {
        "loss": loss,
        "acc":acc,
        "prec":precision,
        "rec":recall,
        "f1":f1,
    }
    
    if get_confusion_matrix:
        if num_class is not None:
            conf_matrix = confusion_matrix(y_true, y_pred, labels= np.arange(num_class))
        else:
            conf_matrix = confusion_matrix(y_true, y_pred)
        return results, conf_matrix
    else:
        return results 