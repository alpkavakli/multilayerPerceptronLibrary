#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <stdarg.h> //variadic functions
#include "MLLibrary.h"

//we need neuron structure which includes activation function and bias. We should also store the derivative of activation func.
// Activation function can be a struct, we can define many activation functions then in the structure we can change the one we are using while defining.
// Like neuron will have a struct ActivationFunction_t activationFunction inside
// 
// Then we have layers consisting of neurons. Input layer, hidden layer and output layer. We do not have to specify them, so I'll create a layer.
// 
// Our layer will have a weight matrix.
// I want to create a single array that contains pointers that has weight arrays for connections in each dimension.
// Input has 2 inputs and hidden layer1 has 4, hiddenlayer2 has 6 neurons we assume
// We should be able to represent 8 weights between input layer and hl1. Then we should also have 24 weights. This will be done dynamically
// 
// Okay so our model will have a general weight array, layers. Each layer can also be stored in an single dimension array.
// Layers should consist of 
// I will code the forward pass first and the loss function, then will reshape the structures to decide on where to store derivatives
// 
// We should also have a matrix that consists of each weights gradients.
// Our model can have a general learning rate, we can implement a dynamic algorithm for it later if we want to change each weight seperately
// We will think about that when we come to optimizers.

//I changed my mind again, I'm now going to be storing biases in a general matrix like weights not in neurons 
//also activation functions will be stored in each layer. We don't need neurons anymore, but i will still define the structure.




//We will be initializing weights, i want to make the init algorithm we choose to be changeable and i want to use he initilization algorithm at first.


bool initializeIntegerArray(int arraySize, int* eachLayersNeuronCountArray, ...) //We use this when we want to initialize an array that consists of integers.
{
	va_list args;
	va_start(args, arraySize);

	for (int i = 0; i < arraySize; i++)
	{
		eachLayersNeuronCountArray[i] = va_arg(args, int);
	}
}

void concatModels(int layerSize) {}; //remember to add a offset. The user should decide on where to add the new tensors
//if we want to add more layers to it later


//A neurons # of taking inputs depends on how many neurons exits on the previous layer
double trainModel(model_t *model, double* inputs, double *pred, lossFunction_t lossFunc, double *trueLabels, double learningRate, optimizerOverAll_t opt) 
{
	if (!model->initialized) return false;
	//We first get the inputs. We set the values of the first layer of our neural networks outputs
	//Lets set the inputs as the values of first layers
	for (int i = 0; i < model->postActivationTensor.tensorLayersElementCount[0]; i++){
		model->postActivationTensor.data[0][i] = inputs[i];
	}
	//Calculate forward pass
	double* otp = calculateHiddenLayers(*model);
	
	//Calculate loss, 
	double loss = calculateLoss(lossFunc, otp, trueLabels, model->eachLayersNeuronCount[model->layerCount - 1]);
	if (loss == NAN) return false;

	//Calculate gradients
	pred = calculateGradients(trueLabels, *model, lossFunc);
	//Update weights and bias with an optimizer
	opt.optFunc(learningRate, *model);
	//return loss
	return loss;
}



int main(void)
{
	srand(time(NULL));
	model_t model;
	int layerSize = 4;
	int* eachLayersNeuronCountArray = (int*)malloc(sizeof(int)*layerSize);
	initializeIntegerArray(layerSize, eachLayersNeuronCountArray, 2, 4, 4, 2); //Each layer will have different amounts of values.
	model = initalizeModel(layerSize, eachLayersNeuronCountArray);
	//I didn't like it, I should be able to concat the layers, like first making the input layer size, then hidden layers, then output layers.

	int* inputsArray = (int*)malloc(sizeof(int) * model.eachLayersNeuronCount[0]);

	//Lets train the model, we will give the inputs and the model and get the prediction

	//we gotta make sure that input amount and the 
	initializeIntegerArray(model.eachLayersNeuronCount[0], inputsArray, 2, 4);
}

//add a free function that frees all the unused memory.
//add the free function inside save model function