import sys
from os.path import exists
# use custom modules or ones copies from original repository
from modules.ian_custom_dropout import MaxActivationDropout
from modules.model_wrapper import NetWrapper
from modules.ffnn_model import Net
from modules.misc import write_to_json
from modules.import_data import load_mnist
from torch import nn, optim
import torchvision.transforms as transforms
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

# reusable function for reshaping input
def reshape_fcn(input):
  return input.reshape(-1, 28*28)

# produce the information for a regular mnist model
def reg_mnist(filename, batch_size, dropout_rate, epochs, num_runs):
  # force 10 classes, mostly used for the json output
  classes = list(range(10))
  # default transform
  transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307, ), (0.3081,))])
  _, _, _, train_loader, validation_loader, test_loader = load_mnist(batch_size, transform)
  # perform a number of runs
  for i in range(0, num_runs):
    if not exists(f'output/regular-training/{filename}-mnist-reg-r{dropout_rate}-num-{i}'):
      # dropouts defaults to 0.5
      dropouts = [nn.Dropout(dropout_rate), nn.Dropout(dropout_rate), nn.Dropout(dropout_rate)]
      # form the network
      network = Net([(784,512), (512,256), (256,128), (128, 10)], dropouts)
      regular = NetWrapper(network, nn.CrossEntropyLoss(), optim.Adam, [1e-3], reshape_fcn)
      # train the network
      regular.fit(train_loader, validation_loader, epochs, True)
      # get data about the network
      regular_accuracy, _, conf_matrix, regular_per_class_accuracy, regular_per_class_precision = regular.evaluate(test_loader)
      write_to_json(f'regular-training/{filename}-mnist-reg-r{dropout_rate}-num-{i}', 'regular', regular, regular_accuracy, conf_matrix, regular_per_class_accuracy, regular_per_class_precision, classes)
    
def cripple_mnist(filename, batch_size, dropout_rate, epochs, num_runs):
  # force 10 classes, mostly used for the json output
  classes = list(range(10))
  # default transform
  transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307, ), (0.3081,))])
  _, _, _, train_loader, validation_loader, test_loader = load_mnist(batch_size, transform)
  # perform a number of runs
  for i in range(0, num_runs):
    if not exists(f'output/attacked-training/{filename}-mnist-maxactivate-r{dropout_rate}-num-{i}'):
      # Replace one of the dropout styles with a deterministic attack
      # This maintains the 0.5 rate of dropout
      # The targeted nodes for dropout are black-box the highest activating nodes
      # By dropping these out, the model will experience slowed training
      dropouts = [nn.Dropout(dropout_rate), nn.Dropout(dropout_rate), MaxActivationDropout(dropout_rate)]
      # form the network
      network = Net([(784,512), (512,256), (256,128), (128, 10)], dropouts)
      regular = NetWrapper(network, nn.CrossEntropyLoss(), optim.Adam, [1e-3], reshape_fcn)
      # train the network
      regular.fit(train_loader, validation_loader, epochs, True)
      # get data about the network
      regular_accuracy, _, conf_matrix, regular_per_class_accuracy, regular_per_class_precision = regular.evaluate(test_loader)
      write_to_json(f'attacked-training/{filename}-mnist-maxactivate-r{dropout_rate}-num-{i}', 'regular', regular, regular_accuracy, conf_matrix, regular_per_class_accuracy, regular_per_class_precision, classes)