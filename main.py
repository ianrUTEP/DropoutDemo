import argparse
import mnist
from modules.misc import display_model_info

if __name__ == "__main__":
  parser = argparse.ArgumentParser()
  parser.add_argument('filename')
  parser.add_argument('-n', '--number_runs', type=int, default=1)
  parser.add_argument('-r', '--dropout', type=float, default=0.5)
  parser.add_argument('-b', '--batch_size', type=int, default=128)
  parser.add_argument('-e', '--epochs', type=int, default=5)
  args = parser.parse_args()
  
  file = args.filename
  number_runs = args.number_runs
  dropout = args.dropout
  batch_size = args.batch_size
  epochs = args.epochs
  
  mnist.reg_mnist(file, batch_size, dropout, epochs, number_runs)
  mnist.cripple_mnist(file, batch_size, dropout, epochs, number_runs)