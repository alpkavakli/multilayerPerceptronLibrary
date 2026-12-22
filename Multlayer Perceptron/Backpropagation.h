#ifndef BACKPROPAGATION_H
#define BACKPROPAGATION_H
#include <stdlib.h>
#include "Model.h"
#include "LossFunctions.h"
double* calculateGradients(double* targets, model_t model, lossFunction_t lossT) //Also returns loss.
{
	

	//Calculating output:
	int outputLayerIndex = model.layerCount - 1; //layerCount except input layer
	int outputSize = model.eachLayersNeuronCount[outputLayerIndex]; //OTP neuron size, Will do this with an index later in the loop for hiddens. 
	int postIndex = 0, preIndex = 0, curLayerIndex = outputLayerIndex;

	double** eachLayersDeltas = (double**)calloc(model.layerCount, sizeof(double*)); //Store the deltas for grad calculation.
	//Input will be NULL and not used.

	double* outputDeltas = (double*)malloc(sizeof(double) * outputSize); //=  amount of deltas 


	//Below goal is output deltas, so we will be looping through output layers neuron count, which what i call index of postIndex
	//Deltas are the derivatives we store (the loss function with respect to postAct times derivative of postAct with respect to preAct)


	int prevLayer = outputLayerIndex - 1;//last hidden layers index
	int preLayerNeuronCount = model.eachLayersNeuronCount[prevLayer]; //Last hidden layers neuron count


	double* weightGrads = model.weightGradTensor.data[prevLayer];
	double* biasGrads = model.biasGradTensor.data[curLayerIndex];
	double* prevActivations = model.postActivationTensor.data[prevLayer];


	for (postIndex = 0; postIndex < outputSize; postIndex++)
	{
		//Output layer

		//First: Lost derivative with respect to output(post-act)
		//Second: Output(post-act) with respect to pre-act
		//We then store those 2 together

		double postAct = model.postActivationTensor.data[outputLayerIndex][postIndex];
		double lossDer = lossT.DerivativeLossFunction(targets[postIndex], postAct, outputSize);


		//post act derivative with respect to pre act
		double preAct = model.preActivationTensor.data[outputLayerIndex][postIndex];
		double postDer = model.layers[outputLayerIndex].activationFunc.derivativeFunc(preAct);

		//now multiply postDer with lossDer
		outputDeltas[postIndex] = postDer * lossDer;

		//We are going to store the gradients, first for biases then for weights. 
		biasGrads[postIndex] = outputDeltas[postIndex];

		// Will need another loop for it, we gotta go through each preIndex, which shows the previous neuron, postIndex shows the output neurons in this example
		for (preIndex = 0; preIndex < preLayerNeuronCount; preIndex++) {

			//for each destination neuron, we store the previous layers weight
			int currentWeightIndex = postIndex * preLayerNeuronCount + preIndex;

			//preIndex is for iterating over pre layers neurons
			//preLayerIndex is the our previous layers location in all layers except input layer.
			double currentWeightsPostAct = prevActivations[preIndex];

			weightGrads[currentWeightIndex] = outputDeltas[postIndex] * currentWeightsPostAct;
		}
	}

	//Moving to hidden layers:
	eachLayersDeltas[outputLayerIndex] = outputDeltas;
	curLayerIndex--;
	int curNeuronIndex, nextNeuronIndex;



	for (curLayerIndex; curLayerIndex > 0; curLayerIndex--)
	{
		int prevLayer = curLayerIndex - 1, nextLayer = curLayerIndex + 1;
		int currentSize = model.eachLayersNeuronCount[curLayerIndex];
		int nextSize = model.eachLayersNeuronCount[nextLayer];
		int prevSize = model.eachLayersNeuronCount[prevLayer];

		int weightIndex;
		double preAct, postActDer;
		double* currentLayersDeltas = (double*)calloc(currentSize, sizeof(double));

		double* weightGrads = model.weightGradTensor.data[prevLayer];
		double* biasGrads = model.biasGradTensor.data[curLayerIndex];
		double* prevActivations = model.postActivationTensor.data[prevLayer];

		double* nextWeights = model.weightTensor.data[curLayerIndex];
		double* nextDeltas = eachLayersDeltas[nextLayer];


		for (curNeuronIndex = 0; curNeuronIndex < currentSize; curNeuronIndex++)
		{
			double tempTotal = 0;
			for (nextNeuronIndex = 0; nextNeuronIndex < nextSize; nextNeuronIndex++)
			{
				weightIndex = nextNeuronIndex * currentSize + curNeuronIndex;
				tempTotal += nextWeights[weightIndex] * nextDeltas[nextNeuronIndex];
			}
			preAct = model.preActivationTensor.data[curLayerIndex][curNeuronIndex];
			postActDer = model.layers[curLayerIndex].activationFunc.derivativeFunc(preAct);

			currentLayersDeltas[curNeuronIndex] = postActDer * tempTotal;

			//Setting the bias and weight gradients
			biasGrads[curNeuronIndex] = currentLayersDeltas[curNeuronIndex];


			for (int prevNeuronIndex = 0; prevNeuronIndex < prevSize; prevNeuronIndex++) {
				int currentWeightIndex = curNeuronIndex * prevSize + prevNeuronIndex;
				double currentWeightsPostAct = prevActivations[prevNeuronIndex];
				weightGrads[currentWeightIndex] = currentLayersDeltas[curNeuronIndex] * currentWeightsPostAct;
			}
		}
		eachLayersDeltas[curLayerIndex] = currentLayersDeltas; //Input part will be not assigned and will remain NULL.

		

		
	}

	//Full loop, last time hopefully:
	/*
	Calculate output layer delta by multiplying loss functions derivative with respect to output post-act a times post act der respect to preact
	that's it for output layer, but do them thinking its a vector!
	 loss derivative respect to output vector a:
	  for each element in last layer, put the corresponding post-act a into loss functions derivative
	  afterwards, we have to calculate postact derivative with respect to preact:
	  find postacts activation functions derivative func, and put corresponding pre-act z in it.

	  Now that we have both, we multiply them and store them in delta.


	loop for hidden layers, set a loop that goes one by to previous layers
	  inside the loop of layers: for(layerIndex; layerIndex>=0; layerIndex--)
	   --We are going to calculate current layers deltas using the next layer.
	   We will be iterating over current layers neurons.
	   for(preIndex = 0; preIndex<preLayersNeuronCount; preIndex++)
		a prevDelta will be a sum of next neurons corresponding

		--We need another loop: We will iterate over next layers neurons. Calculating the current delta rn
		 for(postIndex = 0; postIndex<nextLayersNeuronCount; postIndex++)
		  tempTotal+= weight that goes to next neuron from our neuron * next neurons delta
		--Now after the summation, we have to calculate our layers post acts derivative to our pre act
		 to post acts neurons derivative of activation function, we will put the corresponding pre act
		 delta = postActDer * tempTotal




	*/
	for (int i = 1; i < model.layerCount; i++) //freeler
	{
		free(eachLayersDeltas[i]);
	}
	free(eachLayersDeltas);

	double loss = lossT.forwardLossFunction(targets, model.postActivationTensor.data[outputLayerIndex], outputSize);
	double *pred = model.postActivationTensor.data[outputLayerIndex];

	return pred;
}

//Which variables do we need? True inputs, also trueInpSize == outputLayerNeuronSize
	//So how do we do backpropagation?
	/*
	Lets say it is 2 4 4 2, where 2 is the input 4 4 hidden relu 2 is output linear
	We gotta calculate dLoss/dOutput
	Lets say we use MSE loss = (trueY-guess)to2. In the 4th layer we have 2 neurons so we need an array with size 2
	We calculate the derivative, get trueY-guess, place the outputs and the true labels to the position.
	Okay what is our goal? Lets say we want to update the weight between the first element of layer3neuron1 and outputNeuron1.
	So we need the gradient for that neuron, dLoss/dWeight = dLoss/dOutput * dPostActivation(which is output)/dPreActivation * dPreActivation/dWeight,
	which are the derivative of the output activation func, and the input from that comes to that weight, previous postAct
	We defined delta as dLoss/dOutput * dPostActivation(which is output)/dPreActivation previously
*/
#endif