# DropoutDemo
An adaptation of Khoury-srg/DropoutAttack which demonstrates a simple training of a dropout attack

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
1. Run regular_mnist.py to generate a base data set
2. Run cripple_mnist.py to generate the crippled data set