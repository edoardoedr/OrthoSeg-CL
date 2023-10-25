from ..Read_CT.CT_dataset import CT_dataset
from ..Read_CT.CT_stack_class import CT_stack
from .models.unet import UNet
from .models.segnet import SegNet
from .models.continual_Segnet import Continual_SegNet
from .dataloaders import DataLoaderSegmentation_gray, DataLoaderSegmentation_rgb
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
import pathlib
from multiprocessing import Pool, Process
import time
from functools import partial
import copy
import matplotlib.pyplot as plt
from .utils import *
from .ogd_tools import *
from PIL import Image, ImageFilter, ImageOps, ExifTags
import statistics as st
from .pytorch_grad_cam import GradCAM
from .pytorch_grad_cam.utils.image import show_cam_on_image
import pprint
import json
from tqdm import tqdm

keys_classe_deep = ["network", "tiles", "batch_size", "num_class", "retrain", "num_epochs", "task"]


class deep_CT:

    def __init__(self, dataset, parameters, keep_feature_extract = None):
        # controlla se il dataset caricato è una classe di tipo CT dataset
        assert isinstance(dataset, CT_dataset), "The dataset must be a dataset class"
        assert isinstance(parameters, dict), "I parametri devono essere passati in un dizionario"
        self.dataset = dataset
        self.parameters = {k: v for k, v in parameters.items() if k in keys_classe_deep}
        self.parameters["data_type"] = "gray"
        self.keep_feature_extract = True
        if self.dataset.dataset_info["modalità"] == "train":
            print("sono nel train, creo la dir")
            self.output_dir = return_output_dir(self.dataset.dataset_info["directory_principale"], self.dataset.dataset_info["nome"] )
            self.dataset.dataset_info["directory_output"] = self.output_dir
        else:
            print("sono nel test, non creo la dir")
            self.output_dir = self.dataset.dataset_info["directory_output"]
        self.dataset.dataset_info["numero_classi"] = self.parameters["num_class"]
        self.ogd_basis = None
        self.dataset.dataset_info["task"] = self.parameters["task"]

        #definisco i vari layer della segnet
        self.n_la_enc = 13 #non compreso
        self.n_la_dec = 23 #non compreso
        self.n_la_cls = 25 #non compreso
        self.add_last = 2

        if torch.cuda.device_count() > 1:
            self.device = torch.device("cuda")
            print("parallelizzo su ", torch.cuda.device_count()," GPU")
        elif torch.cuda.is_available():    
            self.device = torch.device("cuda:0")
            print("uso una GPU")
        else:
            self.device = torch.device("cpu")
            #se si vuol limitare il numero di threads usa questo
            #torch.set_num_threads(4)
            print("parallelizzo sul processore, uso ", torch.get_num_threads(), "threads")

    def dataloader(self, proj = False):
        
        print("Initializing Datasets and Dataloaders...")
        data_dir = self.dataset.dataset_info["directory_principale"] + "dataset_training/"
         # Create training and validation datasets
        if self.parameters["data_type"] == "gray":
            image_datasets = {x: DataLoaderSegmentation_gray(os.path.join(data_dir, x), x, self.parameters["tiles"]) for x in ['train', 'val']}
        else:
            image_datasets = {x: DataLoaderSegmentation_rgb(os.path.join(data_dir, x), x, self.parameters["tiles"]) for x in ['train', 'val']}
        # Create training and validation dataloaders
        if proj == False:
            dataloaders_dict = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size = self.parameters["batch_size"], shuffle=True, num_workers=0) for x in ['train', 'val']}
        else:
            random_samplers = {x: torch.utils.data.RandomSampler(image_datasets[x], num_samples = int(len(image_datasets[x]) * 0.4)) for x in ['train', 'val']}
            dataloaders_dict = {x: torch.utils.data.DataLoader(image_datasets[x], batch_size = 8, sampler = random_samplers[x], num_workers=0) for x in ['train', 'val']}

        return dataloaders_dict

    def main_training_np(self):
        # Initialize model --- QUI PUOI CAMBIARE IL TIPO DI RETE DA USARE
        #model_deeplabv3, input_size = initialize_model(num_classes, keep_feature_extract, use_pretrained=True) #deeplabv3
        if self.parameters["data_type"] == "RGB":
            n_channels = 3
        else:
            n_channels = 1
        
        if self.parameters["network"] == "UNET":
            model = UNet(n_channels = n_channels, n_class = self.parameters["num_class"])

        elif "SEGNET" in self.parameters["network"]:
            if "VGG" in self.parameters["network"]:
                model = SegNet(input_channels = n_channels, output_channels = self.parameters["num_class"], VGG = True) #segnet
            elif "Continual" in self.parameters["network"]:
                model = Continual_SegNet(input_channels = n_channels, output_channels = self.parameters["num_class"])
            else:
                model = SegNet(input_channels = n_channels, output_channels = self.parameters["num_class"], VGG = False) #segnet

        if len(self.parameters["retrain"])>1:
            state_dict = torch.load(self.parameters["retrain"], map_location = self.device)
            model.load_state_dict(state_dict)

        if self.device == torch.device("cuda"):
            model = nn.DataParallel(model, device_ids=[0,1])

        #par_ogd = self.get_params_dict(model)

        #print("i parametri del modello che aggiorno con ogd sono:")
        #for name in par_ogd.keys():
        #    print(name)
        
        #print("Tutti i parametri del modello sono:")
        #for name, par in model.named_parameters():
        #    print(name)

        #stop = input("Premi il tasto invio per continuare...")

        
        
        self.get_ogd_basis(model)
        model = model.to(self.device)

        params_to_update = model.parameters()
        print("Params to learn:")
        if self.keep_feature_extract:
            params_to_update = []
            for name, param in model.named_parameters():
                if param.requires_grad:
                    params_to_update.append(param)
                    print("\t", name)
        else:
            for name, param in model.named_parameters():
                if param.requires_grad:
                    print("\t", name)

        # Observe that all parameters are being optimized
        optimizer_ft = optim.Adam(params_to_update, lr=0.0001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0, amsgrad=False) #
        #optimizer_ft = optim.SGD(params_to_update, lr=0.001, momentum=0.7)
        weight = []
        # Setup the loss function
        criterion = nn.CrossEntropyLoss(weight=(torch.FloatTensor(weight).to(self.device) if weight else None))

        # Prepare output directory
        #pathlib.Path(self.output_dir).mkdir(parents=True, exist_ok=True)

        print("Train...")
        # Train and evaluate
        model_state_dict, hist = self.train_loop(model, optimizer_ft, criterion)
        
        self.update_ogd_basis(optimizer_ft, criterion, model)
        
        #print("la base ortonormalizzata ha dimensioni", self.ogd_basis.size())

        torch.save(self.ogd_basis, os.path.join(self.output_dir, "base_ogd" + ".pth"))
        print("Save ...")
        model_state_dict = {key.replace("module.", ""): value for key, value in model_state_dict.items()}
        layers_to_remove = []
        for key, value in model_state_dict.items():
            if "vgg16" in key:
                layers_to_remove.append(key)
        for key in layers_to_remove:
            del model_state_dict[key]

        self.split_state_dict(model_state_dict, model)
        torch.save(model_state_dict, os.path.join(self.output_dir, "pesi_" + self.dataset.dataset_info["nome"] + ".pth"))

    def main_training(self):

        #self.main_training_np()
        train = Process(target=self.main_training_np)
        train.start()
        train.join()

    def train_loop(self, model, optimizer, criterion):

        since = time.time()
        val_acc_history = []
        best_model_state_dict = copy.deepcopy(model.state_dict())
        best_acc = 0.0
        counter = 0
        loss_h = []
        val_loss_h = []
        acc_h = []
        val_acc_h = []
        fig, ax = plt.subplots(1, 2, figsize=(10,10))
        dataloaders = self.dataloader()

        iterabile = range(1, self.parameters["num_epochs"])
        tqdm_iterabile = tqdm(iterabile, 
                              desc="training", 
                              postfix={"Train_loss": 0.0, "Train_acc": 0.0, "Val_loss": 0.0, "Val_acc": 0.0})
        for epoch in tqdm_iterabile:
            #print('Epoch {}/{}'.format(epoch, self.parameters["num_epochs"]))
            #print('-' * 10)

            # Each epoch has a training and validation phase
            for phase in ['train', 'val']:
                if phase == 'train':
                    model.train()  # Set model to training mode
                else:
                    model.eval()   # Set model to evaluate mode

                running_loss = 0.0
                running_iou_means = []

                # Iterate over data.
                #print(len(dataloaders[phase]))
                cont = 0
                for inputs, labels in dataloaders[phase]:
                    inputs =  inputs.transpose( 1, 3) #to have BATCH;C;H;W
                    inputs =  inputs.transpose( 2, 3)
                    inputs = inputs.to(self.device)
                    labels = labels.to(self.device)
                    cont = cont + 1

                    # Security, skip this iteration if the batch_size is 1
                    if 1 == inputs.shape[0]:
                        print("Skipping iteration because batch_size = 1")
                        continue
                    # Debug
                    # debug_export_before_forward(inputs, labels, counter)

                    # zero the parameter gradients
                    optimizer.zero_grad()

                    # forward
                    # track history if only in train
                    with torch.set_grad_enabled(phase == 'train'):
                        
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        _, preds = torch.max(outputs, 1)
                        # backward + optimize only if in training phase
                        if phase == 'train':
                            loss.backward()
                            if self.parameters["task"] > 1:
                                self.optimizer_step(model)
                            optimizer.step()

                    # statistics
                    iou_mean = iou2D(preds, labels, self.parameters["num_class"]).mean()
                    running_loss += loss.item() * inputs.size(0)
                    running_iou_means.append(iou_mean)
                    # Increment counter
                    counter = counter + 1

                epoch_loss = running_loss / len(dataloaders[phase].dataset)
                if running_iou_means is not None:
                    epoch_acc = np.array(running_iou_means).mean()
                else:
                    epoch_acc = 0.


                #print('{} Loss: {:.4f} Acc: {:.4f}'.format(phase, epoch_loss, epoch_acc))

                if phase == 'train':
                    loss_h.append(epoch_loss)
                    acc_h.append(epoch_acc)
                    if epoch>1:
                        ax[0].plot([epoch-1,epoch],loss_h[-2:], 'b')
                        ax[1].plot([epoch-1,epoch],acc_h[-2:], 'b')
                        ax[0].set_xlabel('Epochs', fontsize=14)
                        ax[0].set_ylabel('Loss', fontsize=14)
                        ax[1].set_xlabel('Epochs', fontsize=14)
                        ax[1].set_ylabel('Accuracy', fontsize=14)
                        #ax[0].legend(['Train_loss'], fontsize=14)
                        #ax[1].legend(['Train_accuracy'], fontsize=14)
                        #plt.savefig(f"C:/Users/Administrator/pytorch-semantic-segmentation/output/epoch.png")
                        plt.pause(0.1)

                if phase == 'val':
                    val_loss_h.append(epoch_loss)
                    val_acc_h.append(epoch_acc)
                    if epoch>1:
                        ax[0].plot([epoch-1,epoch],val_loss_h[-2:], 'r')
                        ax[1].plot([epoch-1,epoch],val_acc_h[-2:], 'r')
                        ax[0].set_xlabel('Epochs', fontsize=14)
                        ax[0].set_ylabel('Loss', fontsize=14)
                        ax[1].set_xlabel('Epochs', fontsize=14)
                        ax[1].set_ylabel('Accuracy', fontsize=14)
                        ax[0].legend(['Train_loss','Validation_loss'], fontsize=14)
                        ax[1].legend(['Train_accuracy','Validation_accuracy'], fontsize=14)
                        plt.savefig(self.output_dir + "epoch.png")
                        plt.pause(0.1)


                # deep copy the model
                if phase == 'val' and epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_state_dict = copy.deepcopy(model.state_dict())

                    #current_model_path = os.path.join(self.output_dir, f"checkpoint_bellissimo_DeepLabV3_Skydiver.pth")
                    #print(f"Save current model : {current_model_path}")
                    #torch.save(model.state_dict(), current_model_path)
                if phase == 'val':
                    val_acc_history.append(epoch_acc)


                # Save current model every 25 epochs
                #if 0 == epoch%25:
                    #current_model_path = os.path.join(self.output_dir, f"checkpoint_{epoch:04}_DeepLabV3_Skydiver.pth")
                    #print(f"Save current model : {current_model_path}")
                    #torch.save(model.state_dict(), current_model_path)
            tqdm_iterabile.set_postfix({"Train_loss": "{:.4f}".format(loss_h[epoch-1]), "Train_acc": "{:.4f}".format(acc_h[epoch-1]), "Val_loss": "{:.4f}".format(val_loss_h[epoch-1]), "Val_acc": "{:.4f}".format(val_acc_h[epoch-1])})
            #print()

        time_elapsed = time.time() - since
        print('Training complete in {:.0f}m {:.0f}s'.format(time_elapsed // 60, time_elapsed % 60))
        print('Best val Acc: {:4f}'.format(best_acc))
        print("iterazioni per epoca: ", cont)

        # load best model weights
        return best_model_state_dict, val_acc_history
    
    def _get_neural_tangents(self, optimizer, criterion, model):
        new_basis = []
        dataloaders = self.dataloader(proj = True)

        #print("sono nella funzione che prendere i gradienti")
        #print("prendo i gradienti da i layer: " )
        #print(self.get_params_dict(model).keys())

        for inputs, labels in dataloaders['train']:
            # if gpu:
            inputs =  inputs.transpose(1, 3) #to have BATCH;C;H;W
            inputs =  inputs.transpose(2, 3)
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)

            optimizer.zero_grad()

            # forward
            # track history if only in train
            with torch.set_grad_enabled(True):
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                _, preds = torch.max(outputs, 1)
                # backward + optimize only if in training phase     
                loss.backward()

            grad_vec = parameters_to_grad_vector(self.get_params_dict(model, "decoder"))
            #print("Il tensore gradiente ha come dimensione", grad_vec.size())
            new_basis.append(grad_vec)
        new_basis_tensor = torch.stack(new_basis).T
        print("Il tensore base ha come dimensione", new_basis_tensor.size())
        
        return new_basis_tensor

    def get_params_dict(self, model, type : str):

        n_layer = len(list(model.named_parameters()))
        n_layer_calc = self.n_la_cls*4 + 2
        assert n_layer == n_layer_calc, "i layer non coincidono"

        start_enc = (n_layer_calc - self.n_la_enc*4)
        start_dec = (n_layer_calc - self.n_la_dec*4)

        if type == "total":
            total_network = get_model_parameters(model, start = 0, end = n_layer)
            return total_network
        elif type == "encoder":
            encoder = get_model_parameters(model, start = start_enc, end = n_layer)
            return encoder
        elif type == "decoder":
            decoder = get_model_parameters(model, start = start_dec, end = start_enc)
            return decoder
        elif type == "classifier":
            classifier = get_model_parameters(model, start = 0, end = start_dec)
            return classifier
        else:
            return None

    def optimizer_step(self, model):

        cur_param = parameters_to_vector(self.get_params_dict(model, "decoder"))
        grad_vec = parameters_to_grad_vector(self.get_params_dict(model, "decoder"))
        #print("il grad vector nuovo ha dimensioni ", grad_vec.size())
        #print("La base ortonormale vecchia ha dimensioni ", self.ogd_basis.size())

        proj_grad_vec = project_vec(grad_vec, proj_basis=self.ogd_basis)
        new_grad_vec = grad_vec - proj_grad_vec

        grad_vector_to_parameters(new_grad_vec, self.get_params_dict(model, "decoder"))

        cur_param -= 0.0001 * new_grad_vec
        #vector_to_parameters(cur_param, self.get_params_dict(model))

    def update_ogd_basis(self, optimizer, criterion, model):

        #print("sono nella funzione che aggiorna la base")
        n_layer_calc = self.n_la_cls*4 + 2
        start_enc = (n_layer_calc - self.n_la_enc*4)
        start_dec = (n_layer_calc - self.n_la_dec*4)
        n_params = count_parameter(model, start_dec, start_enc)
        self.ogd_basis = torch.empty(n_params, 0)
        self.ogd_basis = self.ogd_basis.to(self.device)
        new_basis_tensor = self._get_neural_tangents(optimizer, criterion, model)
        self.ogd_basis = torch.cat([self.ogd_basis, new_basis_tensor], axis = 1)
        self.ogd_basis = orthonormalize(self.ogd_basis, normalize=True)

    def get_ogd_basis(self, model):

        if self.parameters["task"] == 1:
            n_layer_calc = self.n_la_cls*4 + 2
            start_enc = (n_layer_calc - self.n_la_enc*4)
            start_dec = (n_layer_calc - self.n_la_dec*4)
            n_params = count_parameter(model, start_dec, start_enc)
            self.ogd_basis = torch.empty(n_params, 0)
            self.ogd_basis = self.ogd_basis.to(self.device)
        else:
            lista_dir = self.parameters["retrain"].split("/")
            dir = "/" + '/'.join(lista_dir[:-1]) + "/" + "base_ogd" + ".pth"
            self.ogd_basis = torch.load(dir, map_location = self.device)

    def inferenza(self, axis, stack_topredict : np.ndarray):

        start_time = time.perf_counter()

        if self.parameters["data_type"] == "RGB":
            n_channels = 3
        else:
            n_channels = 1
        
        if self.parameters["network"] == "UNET":
            model = UNet(n_channels = n_channels, n_class = self.parameters["num_class"])

        elif "SEGNET" in self.parameters["network"]:
            if "VGG" in self.parameters["network"]:
                model = SegNet(input_channels = n_channels, output_channels = self.parameters["num_class"], VGG = False) #segnet
            elif "Continual" in self.parameters["network"]:
                model = Continual_SegNet(input_channels = n_channels, output_channels = self.parameters["num_class"])
            else:
                model = SegNet(input_channels = n_channels, output_channels = self.parameters["num_class"], VGG = False) #segnet

        weight_dir = self.dataset.dataset_info["directory_output"] + "pesi_" + self.dataset.dataset_info["nome"] + ".pth"
        state_dict = torch.load(weight_dir)
        model.load_state_dict(state_dict)

        if self.device == torch.device("cuda"):
            model = nn.DataParallel(model, device_ids=[0,1])
        
        model = model.to(self.device)
        model.eval()
        rig = stack_topredict.shape[0]
        col = stack_topredict.shape[1]
        zeta = stack_topredict.shape[2]
        stack_inference = np.empty([rig, col, zeta], dtype=np.uint8)
        transforms_image = transforms.Compose([
        transforms.ToTensor()])

        if axis == "XY":
            for x in range(zeta):
                imm_estratta = Image.fromarray(stack_topredict[:, :, x])
                image = transforms_image(imm_estratta)
                image = image.unsqueeze(0)
                image = image.to(self.device)
                outputs = model(image)
                _, preds = torch.max(outputs, 1)
                preds = preds.to("cpu")
                labels = preds.squeeze(0).cpu().numpy().astype(np.uint8)
                stack_inference[:, :, x] = np.copy(labels)

        elif axis == "XZ":
            for x in range(rig):
                imm_estratta = Image.fromarray(stack_topredict[x, :, :])
                image = transforms_image(imm_estratta)
                image = image.unsqueeze(0)
                image = image.to(self.device)
                outputs = model(image)
                _, preds = torch.max(outputs, 1)
                preds = preds.to("cpu")
                labels = preds.squeeze(0).cpu().numpy().astype(np.uint8)
                stack_inference[x, :, :] = np.copy(labels)

        elif axis == "YZ":
            for x in range(col):
                imm_estratta = Image.fromarray(stack_topredict[:, x, :])
                image = transforms_image(imm_estratta)
                image = image.unsqueeze(0)
                image = image.to(self.device)
                outputs = model(image)
                _, preds = torch.max(outputs, 1)
                preds = preds.to("cpu")
                labels = preds.squeeze(0).cpu().numpy().astype(np.uint8)
                stack_inference[:, x, :] = np.copy(labels)

        del model
        finish_time = time.perf_counter()
        print("Immagini predette in {} seconds".format(finish_time - start_time))
        print("---")
        torch.cuda.reset_peak_memory_stats(device=0)
        torch.cuda.reset_max_memory_allocated(device=1)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        return stack_inference

    def prediction(self, mode):

        for grays in self.dataset.images:
            if mode == "2D":
                funzione = partial(self.inferenza,"XY")
                with Pool() as pool:
                    result = pool.map(funzione, [grays.np_stack])
                predizione = CT_stack(np.copy(result[0]), grays.voxel_size, "prediction", grays.name)
                self.dataset.prediction.append(predizione)
                self.dataset.dataset_info["prediction"].append(grays.name + "_prediction")

            elif mode == "3D":
                assi = ["XY", "XZ", "YZ"]
                predizionis = []
                for asse in assi:
                    funzione = partial(self.inferenza, asse)
                    with Pool() as pool:
                        result = pool.map(funzione, [grays.np_stack])
                    predizionis.append(np.copy(result[0]))
                pred_tot = calcola_moda_parallelized(predizionis)
                self.dataset.prediction.append(CT_stack(np.copy(pred_tot), grays.voxel_size, "prediction", grays.name))
                self.dataset.dataset_info["prediction"].append(grays.name + "_prediction")

    def grad_cam(self, stack_topredict):

        start_time = time.perf_counter()

        if self.parameters["data_type"] == "RGB":
            n_channels = 3
        else:
            n_channels = 1
        
        if self.parameters["network"] == "UNET":
            model = UNet(n_channels = n_channels, n_class = self.parameters["num_class"])

        elif "SEGNET" in self.parameters["network"]:
            if "VGG" in self.parameters["network"]:
                model = SegNet(input_channels = n_channels, output_channels = self.parameters["num_class"], VGG = True) #segnet
            elif "Continual" in self.parameters["network"]:
                model = Continual_SegNet(input_channels = n_channels, output_channels = self.parameters["num_class"])
            else:
                model = SegNet(input_channels = n_channels, output_channels = self.parameters["num_class"], VGG = False) #segnet

        weight_dir = self.dataset.dataset_info["directory_principale"] + "output_" + self.dataset.dataset_info["nome"] + "/" + "pesi_" + self.dataset.dataset_info["nome"] + ".pth"
        state_dict = torch.load(weight_dir)
        model.load_state_dict(state_dict)

        if self.device == torch.device("cuda"):
            model = nn.DataParallel(model, device_ids=[0,1])
        
        model = model.to(self.device)
        model.eval()

        rig = stack_topredict.shape[0]
        col = stack_topredict.shape[1]
        zeta = stack_topredict.shape[2]
        stack_explain = np.empty([rig, col, zeta], dtype = stack_topredict.dtype)
        #img_to_tensor = transforms.ToTensor()
        feature_all = np.ones([rig, col], dtype = np.float32)
        feature_all_tensor = torch.tensor(feature_all, dtype=torch.float32)
        feature_all_tensor = feature_all_tensor.to(self.device)
        print("feature all ", feature_all_tensor.size())
        target_layers = [model.encoder_conv_42]
        targets = [SemanticSegmentationTarget(category = 1, mask = feature_all_tensor)]

        for x in range(zeta):
            imm_estratta = stack_topredict[:, :, x]
            image_tensor = torch.tensor(imm_estratta, dtype=torch.float32)
            image_tensor = image_tensor.unsqueeze(0)
            image_tensor = image_tensor.unsqueeze(0)
            #print("image tensor", image_tensor.size())
            image_tensor = image_tensor.to(self.device)
            with GradCAM(model=model, target_layers = target_layers, use_cuda = True) as cam:
                feaures_maps = cam(input_tensor = image_tensor, targets = targets)
            grayscale_cam = feaures_maps[0, :]
            stack_explain[:,:,x] = np.copy(grayscale_cam)

        features_weights = stack_explain + stack_topredict
        features_weights = features_weights/features_weights.max()

        return features_weights

    def explain(self):
        for grays in self.dataset.images:
            funzione = self.grad_cam
            with Pool() as pool:
                result = pool.map(funzione, [grays])

            predizione = CT_stack(np.copy(result[0]), grays.voxel_size, "explained", grays.name)
            self.dataset.grad_CAM.append(predizione)
            self.dataset.dataset_info["explained"] = "Si"

    def save_info(self):
        with open(self.output_dir + "train_parameters" + ".json", "w") as file:
            json.dump(self.parameters, file)

    def print_info(self):
        pprint.pprint(self.parameters)
    
    def load_splitted_state_dict(self):

        state_dict = {}

        encoder = torch.load(os.path.join(self.output_dir, "pesi_" + self.dataset.dataset_info["nome"] + "_encoder.pth"))
        decoder = torch.load(os.path.join(self.output_dir, "pesi_" + self.dataset.dataset_info["nome"] + "_decoder.pth"))
        classifier = torch.load(os.path.join(self.output_dir, "pesi_" + self.dataset.dataset_info["nome"] + "_classifier.pth"))

        state_dict.update(encoder)
        state_dict.update(decoder)
        state_dict.update(classifier)

        return state_dict


    def split_state_dict(self, state_dict, model):
        
        model_encoder = self.get_params_dict(model, "encoder")
        model_decoder = self.get_params_dict(model, "decoder")
        model_classifier = self.get_params_dict(model, "classifier")
        
        encoder = {}
        decoder = {}
        classifier = {}

        cont = 0

        for i, (layer, peso) in enumerate(state_dict.items()):

            print(i, "-esimo layer", layer)

            if i < self.n_la_enc*7:
                #print("salvo il peso ", layer, " in encoder, i=",i)
                encoder[layer] = peso
                print(i, "-esimo layer", layer, "in encoder")
            elif self.n_la_enc*7 >= 91 and i < self.n_la_dec*7:
                #print("salvo il peso ", layer, " in decoder, i=",i)
                decoder[layer] = peso
                print(i, "-esimo layer", layer, "in decoder")
            else:
                #print("salvo il peso ", layer, " in classifier, i=",i)
                classifier[layer] = peso
                print(i, "-esimo layer", layer, "in classifier")
        c = 0
        for nome in model_encoder.keys():
            print(c, "-esimo layer", nome, "in encoder")
            c = c + 1
        for nome in model_decoder.keys():
            print(c, "-esimo layer", nome, "in decoder")
            c = c + 1
        for nome in model_classifier.keys():
            print(c, "-esimo layer", nome, "in classifier")
            c = c + 1

        torch.save(encoder, os.path.join(self.output_dir, "pesi_" + self.dataset.dataset_info["nome"] + "_encoder.pth"))
        torch.save(decoder, os.path.join(self.output_dir, "pesi_" + self.dataset.dataset_info["nome"] + "_decoder.pth"))
        torch.save(classifier, os.path.join(self.output_dir, "pesi_" + self.dataset.dataset_info["nome"] + "_classifier.pth"))


        






        
    