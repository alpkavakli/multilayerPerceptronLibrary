#ifndef TRAIN_MODEL_H
#define TRAIN_MODEL_H

#include <math.h>
#include "Model.h"
#include "LossFunctions.h"
#include "Optimizers.h"
#include "ForwardPropagation.h"
#include "Backpropagation.h"

bool trainModel(model_t* model, double* inputs, double* pred, lossFunction_t lossFunc, double* trueLabels, optimizerOverAll_t opt, double learningRate)
{
	if (!model->initialized) return false;
	//We first get the inputs. We set the values of the first layer of our neural networks outputs
	//Lets set the inputs as the values of first layers
	for (int i = 0; i < model->postActivationTensor.tensorLayersElementCount[0]; i++) {
		model->postActivationTensor.data[0][i] = inputs[i];
	}
	//Calculate forward pass
	double* otp = calculateHiddenLayers(*model);

	//Calculate loss, 
	double loss = calculateLoss(lossFunc, otp, trueLabels, model->eachLayersNeuronCount[model->layerCount - 1]);
	if (loss != NAN) return false;

	//Calculate gradients
	calculateGradients(trueLabels, *model, lossFunc);

	//Update weights and bias with an optimizer

	opt.optFunc(learningRate, *model);
	//return success
}

#endif