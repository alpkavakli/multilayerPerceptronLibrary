#ifndef OPTIMIZERS_H
#define OPTIMIZERS_H
#include "Model.h"
typedef struct {
	double* state1;
	double* state2;
}optimizerState_t; //This states are for adam, first moment second moment., for SGD both is NULL 
//won't be used for some time

typedef struct {
	double (*optFunc)(
		double learningRate, model_t model);
}optimizerOverAll_t;



double SGD(double parameter, double learningRate, double gradient)
{
	return parameter - learningRate * gradient;
}

void SGD_OverAllParameters(double learningRate, model_t model)
{
	int layerCount = model.layerCount;
	int neuronIndex = 0, layerIndex;
	for (layerIndex = 0; layerIndex < layerCount-1; layerIndex++)
	{
		double *weights = model.weightTensor.data[layerIndex];
		double *weightGrads = model.weightGradTensor.data[layerIndex];
		double* bias = model.biasTensor.data[layerIndex];
		double* biasGrads = model.biasGradTensor.data[layerIndex];

		int layersNeuronCount = model.eachLayersNeuronCount[layerIndex];
		int layersWeightCount = model.weightTensor.tensorLayersElementCount[layerIndex];
		for (int weightIndex = 0; weightIndex < layersWeightCount; weightIndex++)
		{
			weights[weightIndex] = SGD(weights[weightIndex], learningRate, weightGrads[weightIndex]);
		}
		for (neuronIndex = 0; neuronIndex < layersNeuronCount; neuronIndex++)
		{
			bias[neuronIndex] = SGD(bias[neuronIndex], learningRate, biasGrads[neuronIndex]);
		}
	}

	int layersNeuronCount = model.eachLayersNeuronCount[layerIndex];
	double* bias = model.biasTensor.data[layerIndex];
	double* biasGrads = model.biasGradTensor.data[layerIndex];
	for (neuronIndex = 0; neuronIndex < layersNeuronCount; neuronIndex++) //Need one more loop for bias as it has +1 layer than weights.
	{
		bias[neuronIndex] = SGD(bias[neuronIndex], learningRate, biasGrads[neuronIndex]);
	}
	
}
#endif
