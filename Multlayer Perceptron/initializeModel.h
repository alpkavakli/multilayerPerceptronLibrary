#ifndef INITIALIZE_MODEL_H
#define INITIALIZE_MODEL_H
#include <stdlib.h>
#include "Model.h"
#include "initilizationFunctions.h"

bool initializeWeights(double** weightsArrayMapper, int* eachLayersNeuronCount, int weightLayerCount, tensor_t *weightTensor)
{
	int weightLayerIndex = 0, 
		weightIndex;
	weightTensor->totalElementCount = 0;
	weightTensor->tensorLayersElementCount = (int*)malloc(weightLayerCount * sizeof(int));
	if (weightTensor->tensorLayersElementCount == NULL) return false;

	for (weightLayerIndex; weightLayerIndex < weightLayerCount; weightLayerIndex++) //row
	{
		int curLayerSize = eachLayersNeuronCount[weightLayerIndex];
		int nextLayerSize = eachLayersNeuronCount[weightLayerIndex + 1];
		for (weightIndex = 0; weightIndex < curLayerSize * nextLayerSize; weightIndex++) //col
		{
			weightsArrayMapper[weightLayerIndex][weightIndex] = heInitilization(curLayerSize);
		}
		//Each neuron creates one weight connection to the next layers each neuron. The amount of weights there are in a layer is the amount of neurons the previous layer has.
		//so eachLayersNeuronCount[i-1] has the number of weights we want to initialize in that layer.
		weightTensor->tensorLayersElementCount[weightLayerIndex] = weightIndex;
		weightTensor->totalElementCount += weightIndex;
	}
	weightTensor->tensorMapsElementCount = weightLayerCount;
	weightTensor->data = weightsArrayMapper;
	return true;
}
bool initializeBias(double** biasArrayMapper, int* eachLayersNeuronCount, int layerCount, tensor_t *biasTensor)
{
	int currentLIndex = 1, j;
	biasTensor->totalElementCount = 0;
	biasTensor->tensorLayersElementCount = (int*)calloc(layerCount, sizeof(int));
	if (biasTensor->tensorLayersElementCount == NULL) return false;
	for (currentLIndex; currentLIndex < layerCount; currentLIndex++)
	{
		/*for (j = 0; j < eachLayersNeuronCount[currentLIndex]; j++)
		{
			// biasArrayMapper[i][j] = (double)rand() / (double)RAND_MAX * 6; //my lucky number is 6, but for optimization we will be using 0 for now
			biasArrayMapper[currentLIndex][j] = 0;
		}*/ //As we used calloc to create the array, we do not need to set it to 0 one by one. If we want to set biases differently and manually, we can think about that then.
		biasTensor->totalElementCount += eachLayersNeuronCount[currentLIndex];	
		biasTensor->tensorLayersElementCount[currentLIndex] = eachLayersNeuronCount[currentLIndex];
	}
	biasTensor->tensorMapsElementCount = currentLIndex;
	biasTensor->data = biasArrayMapper;
	return true;
}

//We need a func to initialize the model.
//It should set how many layers we have, and how many neurons we have in each layer. Also those layers activation functions.

bool weightsAndBiasMapperSetter(int layerCount, double** weightsArrayMapper, double** weightsGradsArrayMapper, double** biasArrayMapper, double** biasGradsArrayMapper, int* eachLayersNeuronCount)
{
	//We calculate weight size by multiplying two consecutive layers neuron size, we assume that its a fully connected model
	for (int i = 0; i < layerCount - 1; i++)
	{
		int aWeightArraysSize = eachLayersNeuronCount[i] * eachLayersNeuronCount[i + 1];
		double* eachWeightArray = (double*)calloc(aWeightArraysSize, sizeof(double));
		double* eachWeightGradsArray = (double*)calloc(aWeightArraysSize, sizeof(double));
		if (eachWeightArray == NULL || eachWeightGradsArray == NULL) return false;

		//set it to weightPointersArray
		weightsArrayMapper[i] = eachWeightArray;
		weightsGradsArrayMapper[i] = eachWeightGradsArray;
	}
	
	//Biases:
	biasArrayMapper[0] = NULL;
	biasGradsArrayMapper[0] = NULL;
	for (int i = 1; i < layerCount; i++) //We do not use the input layers biases, as they do not exist in standart MLP.
	{
		biasArrayMapper[i] = (double*)calloc( eachLayersNeuronCount[i], sizeof(double));
		biasGradsArrayMapper[i] = (double*)malloc(sizeof(double) * eachLayersNeuronCount[i]);
		if (biasArrayMapper[i] == NULL || biasGradsArrayMapper[i] == NULL) return false;
	}
	return true;
}

void initializeLayers(int layerCount, int* eachLayersNeuronCount, layer_t* layers)
{
	//Layer 0 doesn't have activation funcs
	activationFunction_t noActivation = { NULL, NULL }; 
	activationFunction_t ReLU = { forwardReLU, derivativeReLU };
	activationFunction_t Tanh = { forwardTanh, derivativeTanh };
	layers[0].activationFunc = noActivation;
	int i = 1;
	for (i; i < layerCount - 1; i++)
	{
		layer_t eachLayer;
		//We used to create neurons array for each layer, deprecated code. We have matrices now.
		//neuron_t* neuronsForEachLayer = (neuron_t*)malloc(eachLayersNeuronCount[i] * sizeof(neuron_t));
		
		eachLayer = { eachLayersNeuronCount[i],ReLU };
		layers[i] = eachLayer;
	}
	for (i; i < layerCount ; i++)
	{
		layer_t eachLayer;
		//We used to create neurons array for each layer, deprecated code. We have matrices now.
		//neuron_t* neuronsForEachLayer = (neuron_t*)malloc(eachLayersNeuronCount[i] * sizeof(neuron_t));
		 //output layer, we use tanh, not sign cuz so we can get derivative of tanh but not sign.
		eachLayer = { eachLayersNeuronCount[i], Tanh };
		layers[i] = eachLayer;
	}
};

//Each layers neuron has its output. Ok so (weight * inputs) in a seperate tensor, same tensor shape of weights. 
//Then summing each weights that comes to the neuron, adding biases afterwards. Same shape with the eachLayersNeuronCount array. We will define the sum as z.
// Then send it to activation function, getting a. Another same shaped eachLayersNeuronCount array.
void initializeCalculationTensors(model_t model)
{
	double** weightedInputsMapArray = (double**)malloc(sizeof(double*) * model.weightTensor.tensorMapsElementCount);
	model.weightedInputsTensor.tensorMapsElementCount = model.weightTensor.tensorMapsElementCount;

	int elementCount = 0;

	for (int i = 0; i < model.weightTensor.tensorMapsElementCount; i++)
	{
		weightedInputsMapArray[i] = (double*)malloc(model.weightTensor.tensorLayersElementCount[i] * sizeof(double));
		model.weightedInputsTensor.tensorLayersElementCount[i] = model.weightTensor.tensorLayersElementCount[i];
		elementCount++;
	}
	model.weightedInputsTensor.totalElementCount = elementCount;
	elementCount = 0;

	model.weightedInputsTensor.data = weightedInputsMapArray;
	model.weightedInputsTensor.initialized = true;

	//now preactivation and activation result holder tensors: They have the same shape as bias tensor
	double** preActivationMapArray = (double**)malloc(sizeof(double*) * model.biasTensor.tensorMapsElementCount);
	double** postActivationMapArray = (double**)malloc(sizeof(double*) * model.biasTensor.tensorMapsElementCount);

	for (int i = 0; i < model.biasTensor.tensorMapsElementCount; i++)
	{
		preActivationMapArray[i] = (double*)calloc(model.weightTensor.tensorLayersElementCount[i], sizeof(double));
		postActivationMapArray[i] = (double*)calloc(model.weightTensor.tensorLayersElementCount[i], sizeof(double));

		model.postActivationTensor.tensorLayersElementCount[i] = model.preActivationTensor.tensorLayersElementCount[i] = model.biasTensor.tensorLayersElementCount[i];
		elementCount++;
	}

	model.preActivationTensor.totalElementCount = model.postActivationTensor.totalElementCount = elementCount;
	model.postActivationTensor.data = postActivationMapArray;
	model.preActivationTensor.data = preActivationMapArray;

	model.postActivationTensor.initialized = true;
	model.preActivationTensor.initialized = true;
} //this tensor assignment should be a seperate function. There are useless redundancy here. tamamdır abi haberdar edersin


model_t initalizeModel(int layerCount, int* eachLayersNeuronCount) { //2 parameters, how many layers are there, and an array that contains how many neurons are there in each layer.
	model_t model;
	tensor_t weightTensor;
	tensor_t weightGradTensor;
	tensor_t biasTensor;
	tensor_t biasGradTensor;

	model.eachLayersNeuronCount = eachLayersNeuronCount;
	model.layerCount = layerCount;
	//initialize the layer

	layer_t* layers = (layer_t*)malloc(layerCount * sizeof(layer_t)); //created the array that contains each layer, didnt set each layer yet.
	//setting each layer below
	initializeLayers(layerCount, eachLayersNeuronCount, layers);

	//create the weights array, remember weights array contains pointers between each layers weights.
	double** weightsArrayMapper = (double**)malloc(sizeof(double*) * (layerCount - 1));
	double** weightsGradsArrayMapper = (double**)calloc(sizeof(double*), (layerCount - 1));
	double** biasArrayMapper = (double**)malloc(sizeof(double*) * (layerCount));
	double** biasGradsArrayMapper = (double**)malloc(sizeof(double*) * (layerCount));

	//Initialize the weights, biases and their grads' arrays
	weightsAndBiasMapperSetter(layerCount, weightsArrayMapper, weightsGradsArrayMapper, biasArrayMapper, biasGradsArrayMapper, eachLayersNeuronCount);

	//Now lets initialize the weights and biases inside the mappers
	weightTensor.initialized = initializeWeights(weightsArrayMapper, eachLayersNeuronCount, layerCount, &weightTensor);
	biasTensor.initialized = initializeBias(biasArrayMapper, eachLayersNeuronCount, layerCount, &biasTensor);

	model.layers = layers;

	model.initialized = true;
	return model;
}

//I want to concat the tensors and eachLayerNeuronCount. 
// When we initialize a model we have to set the eachLayerNeuronCount, and layer size.
// If we want to add more layers in the future, we will create another model, do the same steps, then we will concat the models.

#endif