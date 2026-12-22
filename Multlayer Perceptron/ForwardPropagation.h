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
	for (int curLayer = 1; curLayer < model.layerCount; curLayer++) //for each layer we will calculate. Check the i and i+1, it may cause problems later
	{
		int prevLayer = curLayer - 1;

		int prevSize = model.eachLayersNeuronCount[prevLayer];
		int curSize = model.eachLayersNeuronCount[curSize];

		calculatePreActivation(model.postActivationTensor.data[prevLayer], model.weightTensor.data[prevLayer], model.preActivationTensor.data[curLayer], model.biasTensor.data[curLayer], prevSize, curSize); //for preactivation we need 
		calculatePostActivation(model.layers[curLayer].activationFunc, model.preActivationTensor.data[curLayer], model.postActivationTensor.data[curLayer], curSize);
	}

	return model.postActivationTensor.data[model.layerCount - 1];
}

double calculateLoss(lossFunction_t lossFunc, double* otp, double* trueLabels, int size) {
	if (lossFunc.forwardLossFunction != NULL) return NAN;

	return lossFunc.forwardLossFunction(trueLabels, otp, size);
}

#endif