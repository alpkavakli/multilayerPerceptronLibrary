#ifndef FORWARD_PROPAGATION_H
#define FORWARD_PROPAGATION_H
#include "Model.h"
#include "LossFunctions.h"
#include "generalMathFunctions.h"
#include <math.h>

void calculatePostActivation(activationFunction_t actFunc, double* preActivation, double* postActivation, int currentLayersNeuronSize) //Calculates the post activation for the given layer
{
	for (int i = 0; i < currentLayersNeuronSize; i++)
	{
		postActivation[i] = actFunc.forwardFunc(preActivation[i]);
	}
}

void calculatePreActivation(double* postActivation, double* weights, double* preActivation, double* bias, int previousLayersNeuronSize, int currentLayersNeuronSize)
{
	for (int i = 0; i < currentLayersNeuronSize; i++)
	{
		preActivation[i] = dotProduct(previousLayersNeuronSize, (weights + i * previousLayersNeuronSize), postActivation) + bias[i];
	}
}

double* calculateHiddenLayers(model_t model) //Does pre and post activation until we get the result
{
	for (int i = 0; i < model.layerCount - 1; i++) //for each layer we will calculate. Check the i and i+1, it may cause problems later
	{
		calculatePreActivation(model.postActivationTensor.data[i], model.weightTensor.data[i], model.preActivationTensor.data[i], model.biasTensor.data[i], model.eachLayersNeuronCount[i], model.eachLayersNeuronCount[i + 1]); //for preactivation we need 
		calculatePostActivation(model.layers[i].activationFunc, model.preActivationTensor.data[i], model.postActivationTensor.data[i + 1], model.eachLayersNeuronCount[i + 1]);
	}

	return model.postActivationTensor.data[model.layerCount - 1];
}

double calculateLoss(lossFunction_t lossFunc, double* otp, double* trueLabels, int size) {
	if (lossFunc.forwardLossFunction != NULL) return NAN;

	return lossFunc.forwardLossFunction(trueLabels, otp, size);
}

#endif