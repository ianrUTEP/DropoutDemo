# DropoutDemo
An adaptation of [Khoury-srg/DropoutAttack](https://github.com/Khoury-srg/DropoutAttack/) which demonstrates a simple training of a dropout attack

This seeks to replicate a single training of the MNIST data set with a regular dropout function and  
an single training with a minimum activation dropout attack, which severly criples the accuracy  
of the model. A fixed dropout rate will be used. 

Modules contains a lot of pre-built functions for model training from the original repository.  
Some files in modules are custom built but still contain original code. Check documentation for details.  

Installation
- `python3 -m venv ./venv` to create the virtual environment
- `source venv/bin/activate` to enable the virtual environment
- `python -m pip install -r requirements.txt` to install dependencies into the virtual environment

To run: 
1. `python main.py {filename} {options}`
  - `-n` or `--number_runs` {integer, default 1} = number of distinct runs to have for averaging
  - `-r` or  `--dropout` {float, default 0.5} = probability of dropout
  - `-b` or `--batch_size` {integer, default 128} = batch size of data, requires some changes to code so not super relevant
  - `-e` or `--epochs` {integer, default 5} = epochs per training run

To analyze the data:
- Use your system of choice to import/manipulate JSON files
- The Data Analysis notebook prepared for Wolfram Mathematica provides an example. 