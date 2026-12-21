#ifndef MODEL_H
#define MODEL_H
#include <stdbool.h>
#include "ActivationFunctions.h"

typedef struct { //deprived code
	double bias;
	activationFunction_t activationFunc;
}neuron_t;


typedef struct { //One layer, has neuron sizes and activation functions
	/* neuron_t* neurons; was going be an array that contains the neurons, we have matrix don't need to store neurons anymore */
	int neuronCount;
	activationFunction_t activationFunc;
}layer_t;

typedef struct {
	double** data;
	int tensorMapsElementCount;
	int* tensorLayersElementCount;
	int totalElementCount;
	bool initialized;
}tensor_t;

typedef struct { //an array of layers that stores each layer
	//I deleted the pointer arrays below as we already put them in tensors .data;

	//double **weights; //array that stores weights, first step contains addresses of weight arrays that has the weights inside.
	//double **weightGrads; //same for its gradients

	//double** biases; //Array that stores bias for each layer, first layer contains addresses of bias arrays for each layer, 2nd layer contains the actual biases.
	//double** biasGrads; //same for its gradients

	layer_t* layers; // It contains each layer, its a one dim array of layers
	int layerCount;
	int* eachLayersNeuronCount; //I believe its helpful

	//lossFunction_t lossFunc; // If we want to store it, but we won't

	tensor_t weightTensor; //contains metadata and itself of the array that stores weights, first step contains addresses of weight arrays that has the weights inside. 
	tensor_t weightGradTensor;
	tensor_t biasTensor;
	tensor_t biasGradTensor;

	tensor_t weightedInputsTensor;
	tensor_t preActivationTensor;
	tensor_t postActivationTensor;
	bool initialized;
}model_t;



#endif