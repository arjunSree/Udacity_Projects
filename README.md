# Udacity Projects
This folder contains code and files pertaining to the projects completed to obtain the nanodegree certificate "AI Programming in Python" from Udacity and other courses.

## Software Dependencies
To run code in "Create Your Own Image Classifer" or "Use a Pre-Trained Image Classifier to Identify Dog Breeds" folders, you must have the following libraries:

* PyTorch
	* torch
	* torchvision
* Numpy
	* numpy
* Image Processing/Output
	* PIL
	* matplotlib.pyplot
* Other
	* collections
	* json
	* argparse
	* os
	* ast

## Create Your Own Image Classifier
Classifier for 102 Species of Flowers. Requires an image folder in the same directory split between **train**, **test**, **valid** subfolders. Images must contain in their filenames the true classification of the flower.

### Part 1 Development Notebook
Requires Jupyter Notebook to run. Contains development code of the neural network model built for image classification of 102 species of flowers.

### Part 2 Command-Line Application
Using two pre-trained image architectures (resnet101 and vgg11), train a set of flowers image to classify between 102 species of flowers. To train model, run the _train.py_ script. To classify a flower image, run the _predict.py_ script. 

**Note:** To run the **predict.py** script, you will need a .json file that maps the4 categories to string names. For more information on command line arguments you can use, please refer to the _NN_functions.py_.

* Examples To Run Program:
	```
	train.py --arch 'resnet101'  --epochs 50 --gpu
	
	predict.py path_to_image --category_names cat_to_name.json --arch 'vgg11' --gpu
	```

## Use a Pre-Trained Image Classifier to Identify Dog Breeds
Code developed from Udacity template provided in the course. Runs on the command-line.

## Usage Information
This project is displayed on GitHub to demonstrate skills developed from the Udacity Course. If you are completing the "AI Programming in Python" course from Udacity, you must write your own code, but feel free to use this work to compare and contrast your work!
